use super::{Device, Engine, Hello, Output, Phase, Task};
use anyhow::{Context, Result, bail, ensure};
use llama_cpp_2::llama_backend::LlamaBackend;
use praecise_diffusion as d;
use praecise_runtime::{
    decide::{DecideConfig, DecideRequest, decide},
    embed::{self, EmbedOptions},
    kv_migration::ModelFingerprint,
    llama_backend::{LlamaCppBackend, weight_files},
    model_backend::{BackendBudget, ModelBackend, ModelSpec, SampleParams},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};
pub(crate) mod manifest;
mod media;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    signing_key: Option<PathBuf>,
    manifest: Option<PathBuf>,
    model: String,
    engine: Engine,
    device: Device,
    path: PathBuf,
    revision: String,
    budget_mib: u64,
    #[serde(default = "context")]
    context: u32,
    #[serde(default = "threads")]
    threads: u32,
    #[serde(default)]
    precision: d::Precision,
    #[serde(default)]
    distilled: bool,
    #[serde(default)]
    upsample: bool,
}
fn context() -> u32 {
    2048
}
fn threads() -> u32 {
    4
}

impl Profile {
    fn serve(
        &self,
        hello: &Hello,
        handle: impl FnMut(Phase, Task, Vec<u8>, &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<Output>,
    ) -> Result<()> {
        let key = self
            .signing_key
            .as_deref()
            .map(super::receipt::load_key)
            .transpose()?;
        super::wire::serve_keyed(
            io::stdin().lock(),
            io::stdout().lock(),
            hello,
            key.as_ref(),
            handle,
        )
    }

    fn hello(&self, resident_bytes: u64) -> Result<Hello> {
        ensure!(
            resident_bytes <= self.budget_mib << 20,
            "profile budget exceeded"
        );
        Ok(Hello {
            model: self.model.clone(),
            revision: self.revision.clone(),
            engine: self.engine,
            device: self.device,
            resident_bytes,
            context: self.context,
            available_bytes: super::wire::memory(),
            public_key: None,
        })
    }

    fn verify_device(&self, name: &str) -> Result<()> {
        let ok = match self.device {
            Device::Cpu => name == "CPU",
            Device::Metal => {
                cfg!(feature = "metal") && (name.starts_with("MTL") || name.starts_with("Metal"))
            }
            Device::Cuda => cfg!(feature = "cuda") && name.starts_with("CUDA"),
            Device::Router => false,
        };
        ensure!(ok, "unexpected weight placement on {name}");
        Ok(())
    }
}

pub(super) fn worker(path: &Path) -> Result<()> {
    let p: Profile = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        (32..=1_048_576).contains(&p.context)
            && (1..=512).contains(&p.threads)
            && (1..=1 << 30).contains(&p.budget_mib),
        "invalid profile limits"
    );
    ensure!(
        p.path.is_absolute()
            && p.revision.len() == 64
            && p.revision.bytes().all(|b| b.is_ascii_hexdigit()),
        "expected absolute model path and revision"
    );
    let available = super::wire::memory();
    ensure!(
        available == 0 || p.budget_mib << 20 <= available.saturating_mul(85) / 100,
        "insufficient available host memory"
    );
    match p.engine {
        Engine::Gguf => text(&p),
        Engine::Experts => experts(&p),
        _ => {
            manifest::check(&p)?;
            media::serve_media(&p)
        }
    }
}

// Single-file GGUF uses the publisher's ordinary SHA-256. A numbered set
// uses the SHA-256 of the concatenation of the raw per-file SHA-256 digests.
fn fingerprint(path: &Path) -> Result<ModelFingerprint> {
    let files = weight_files(path)?;
    if files.len() == 1 {
        return Ok(ModelFingerprint::of_file(path)?);
    }
    let mut sha = Sha256::new();
    for file in files {
        sha.update(ModelFingerprint::of_file(file)?.0);
    }
    Ok(ModelFingerprint(sha.finalize().into()))
}

fn text(p: &Profile) -> Result<()> {
    let mut spec = ModelSpec::new(&p.path);
    spec.accelerated = p.device != Device::Cpu;
    spec.context_size = p.context;
    spec.threads = p.threads;
    spec.max_sequences = 2;
    let needs = LlamaCppBackend::needs(&spec)?;
    ensure!(
        needs.floor_bytes() <= p.budget_mib << 20,
        "insufficient model budget"
    );
    let id = fingerprint(&p.path)?;
    ensure!(id.to_hex() == p.revision, "GGUF digest mismatch");
    let backend = Arc::new(LlamaBackend::init()?);
    let mut be = LlamaCppBackend::load_with(
        Arc::clone(&backend),
        &spec,
        &BackendBudget {
            resident_bytes: p.budget_mib << 20,
            ..Default::default()
        },
    )?
    .with_prefix_support(id, 1);
    let mut observed = 0;
    for block in 0..be.model().n_layer() {
        let name = [
            "attn_q",
            "attn_qkv",
            "attn_q_a",
            "ssm_in",
            "ffn_down",
            "ffn_down_exps",
            "attn_norm",
        ]
        .iter()
        .find_map(|k| be.model().tensor_device(&format!("blk.{block}.{k}.weight")));
        if let Some(name) = name {
            p.verify_device(&name)?;
            observed += 1;
        }
    }
    ensure!(observed > 0, "could not verify weight placement");
    let hello = p.hello(needs.resident_bytes)?;
    let handle = |phase: Phase,
                  task: Task,
                  body: Vec<u8>,
                  emit: &mut dyn FnMut(&[u8]) -> Result<()>|
     -> Result<Output> {
        let value = match task {
            Task::Text {
                prompt,
                tokens,
                chat,
            } => {
                // Use the same model-specific template and answer parser as
                // the batched runtime. ChatML alone can yield immediate EOS.
                let format = if chat {
                    use llama_cpp_2::model::AddBos;
                    use praecise_runtime::{ChatFormat, ChatMessage, ChatTemplateSource, ChatTurn};
                    let model = be.model();
                    ensure!(
                        model.str_to_token_with(&prompt, AddBos::Never, false)?
                            == model.str_to_token(&prompt, AddBos::Never)?,
                        "unexpected control token in chat"
                    );
                    let source = ChatTemplateSource::from_model(model)?;
                    let messages = [ChatMessage::new("user", &prompt)];
                    let turn = ChatTurn {
                        enable_thinking: false,
                        ..ChatTurn::new(&messages)
                    };
                    Some(ChatFormat::render(&source, &turn)?)
                } else {
                    None
                };
                let ids = if let Some(f) = &format {
                    be.model()
                        .str_to_token(f.prompt(), llama_cpp_2::model::AddBos::Always)?
                        .into_iter()
                        .map(|t| t.0)
                        .collect()
                } else {
                    be.tokenize_plain(&prompt)?.context("no tokenizer")?
                };
                ensure!(
                    !ids.is_empty() && ids.len() + tokens as usize <= p.context as usize,
                    "context exceeded"
                );
                let split = ids.len() - 1;
                let cancel = AtomicBool::new(false);
                let start = Instant::now();
                match phase {
                    Phase::Whole => {
                        be.prefill(0, &ids, &cancel)?;
                    }
                    Phase::Prefill => {
                        ensure!(split > 0, "a KV handoff needs at least two input tokens");
                        be.prefill(0, &ids[..split], &cancel)?;
                        let bytes = be.save_prefix(0, &ids[..split])?;
                        return Ok(Output {
                            value: json!({"prefix_tokens":split}),
                            bytes,
                        });
                    }
                    Phase::Decode => {
                        ensure!(
                            split > 0 && be.restore_prefix(0, &body)? == ids[..split],
                            "prefix tokens differ"
                        );
                        be.prefill_suffix(0, &ids[split..], &cancel)?;
                    }
                    _ => bail!("unexpected GGUF phase"),
                }
                let prefill_us = start.elapsed().as_micros();
                let mut output = Vec::new();
                let mut generated = Vec::new();
                let mut rng = 1;
                let params = SampleParams {
                    temperature: 0.,
                    top_p: 1.,
                    min_p: 0.,
                };
                for step in 0..tokens {
                    let t = be.sample(0, &params, &mut rng);
                    if be.is_stop(t) {
                        break;
                    }
                    let part = be.token_bytes(t);
                    emit(&part)?;
                    output.extend(part);
                    generated.push(t);
                    if step + 1 < tokens {
                        be.decode(&[(0, t)])?;
                    }
                }
                let text = String::from_utf8_lossy(&output);
                let mut value = json!({
                    "text":text,
                    "tokens":generated,
                    "input_tokens":ids.len(),
                    "prefill_us":prefill_us,
                    "sampled_blocks":observed
                });
                if let Some(f) = format {
                    let reply = f.parse(&text)?;
                    ensure!(reply.tool_calls.is_empty(), "unexpected tool call");
                    value["answer"] = json!(reply.content);
                }
                value
            }
            Task::Embed {
                instruction,
                inputs,
            } => {
                let inputs = inputs.iter().map(String::as_str).collect::<Vec<_>>();
                let rows = embed::embed(
                    &backend,
                    be.model(),
                    &instruction,
                    &inputs,
                    EmbedOptions {
                        n_ctx: p.context,
                        n_threads: p.threads as i32,
                        dimensions: None,
                    },
                )?;
                json!({"embeddings":rows.into_iter().map(|row| row.vector).collect::<Vec<_>>()})
            }
            Task::Decide { request } => {
                let req = DecideRequest::parse(&request.to_string())?;
                serde_json::to_value(decide(&mut be, &req, &DecideConfig::deterministic(), None)?)?
            }
            _ => bail!("unsupported GGUF task"),
        };
        Ok(Output {
            value,
            bytes: Vec::new(),
        })
    };
    p.serve(&hello, handle)
}

// Reuse the production router and its persistent hot expert cache. The
// operator installs the matching sibling binary. No command comes from a job.
fn experts(p: &Profile) -> Result<()> {
    ensure!(p.device == Device::Router, "expected router");
    let manifest = std::fs::read(&p.path)?;
    ensure!(
        hex::encode(Sha256::digest(&manifest)) == p.revision,
        "manifest digest mismatch"
    );
    let spec: Value = serde_json::from_slice(&manifest)?;
    let allow = super::Allow::from_env();
    for worker in spec["workers"].as_array().context("missing workers")? {
        if let Some(alias) = worker["ssh"].as_str() {
            ensure!(allow.permits(alias), "expert destination not approved");
        }
    }
    let bin = std::env::current_exe()?.with_file_name("praecise-route");
    let mut child = Command::new(bin)
        .arg(&p.path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut writer = child.stdin.take().context("missing router input")?;
    let mut reader = io::BufReader::new(child.stdout.take().context("missing router output")?);
    let result = p.serve(&p.hello(0)?, |_, task, _, _| {
        let Task::Experts { layer, hidden } = task else {
            bail!("expected expert inputs")
        };
        let len = hidden.len();
        writeln!(writer, "{}", json!({"layer":layer,"hidden":hidden}))?;
        writer.flush()?;
        let mut line = Vec::new();
        reader
            .by_ref()
            .take(super::wire::MAX_HEADER as u64)
            .read_until(b'\n', &mut line)?;
        ensure!(line.last() == Some(&b'\n'), "missing expert reply");
        let y: Vec<f32> = serde_json::from_slice(&line)?;
        ensure!(
            y.len() == len && y.iter().all(|v| v.is_finite()),
            "invalid expert result"
        );
        Ok(Output {
            value: json!({"hidden":y}),
            bytes: Vec::new(),
        })
    });
    drop(writer);
    let _ = child.wait();
    result
}
