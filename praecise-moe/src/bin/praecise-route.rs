//! Run a checkpoint's routed layers over explicitly assigned machines.
//! The operator supplies a trusted local manifest and existing SSH aliases.
use praecise_moe::{ExpertId, GatingNetwork, shard::ExpertPool};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead, Write},
    path::PathBuf,
    process::Command,
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Worker {
    ssh: Option<String>,
    remote_bin: Option<String>,
    device_cache_bytes: Option<u64>,
    device: String,
    budget: u64,
}

impl Worker {
    fn command(&self) -> Result<Command, String> {
        if self.budget == 0 || !matches!(self.device.as_str(), "cpu" | "wgpu" | "cuda") {
            return Err("invalid device or budget".into());
        }
        let mut cmd = if let Some(alias) = &self.ssh {
            if alias.is_empty()
                || alias.starts_with('-')
                || !alias
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
            {
                return Err("expected an SSH config alias".into());
            }
            let mut ssh = Command::new("ssh");
            ssh.args([
                "-T",
                "-oBatchMode=yes",
                "-oStrictHostKeyChecking=yes",
                "-oConnectTimeout=10",
                "-oForwardAgent=no",
                "-oClearAllForwardings=yes",
                alias,
            ]);
            if let Some(bytes) = self.device_cache_bytes {
                ssh.arg("env")
                    .arg(format!("PRAECISE_MOE_DEVICE_CACHE_BYTES={bytes}"));
            }
            // SSH passes its command to a remote shell. Accept only literal
            // executable paths, never shell syntax or whitespace.
            if let Some(bin) = &self.remote_bin {
                if !bin.starts_with('/')
                    || !bin
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"/._-".contains(&c))
                {
                    return Err("expected an absolute remote worker path".into());
                }
                ssh.arg(bin);
            } else {
                ssh.arg("praecise-experts");
            }
            ssh
        } else {
            if self.remote_bin.is_some() {
                return Err("remote_bin requires ssh".into());
            }
            let mut local = Command::new(
                std::env::current_exe()
                    .map_err(|e| e.to_string())?
                    .with_file_name(format!("praecise-experts{}", std::env::consts::EXE_SUFFIX)),
            );
            if let Some(bytes) = self.device_cache_bytes {
                local.env("PRAECISE_MOE_DEVICE_CACHE_BYTES", bytes.to_string());
            }
            local
        };
        cmd.arg(&self.device).arg(self.budget.to_string());
        Ok(cmd)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    layer: u32,
    gate: PathBuf,
    top_k: usize,
    // By expert index, including any fused shared expert at the end.
    experts: Vec<(usize, PathBuf)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    workers: Vec<Worker>,
    layers: Vec<Layer>,
}

#[derive(Deserialize)]
struct Input {
    layer: u32,
    hidden: Vec<f32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("usage: praecise-route MANIFEST.json")?,
    );
    let root = path.parent().ok_or("missing manifest path")?;
    let manifest: Manifest = serde_json::from_slice(&fs::read(&path)?)?;
    let mut commands = manifest
        .workers
        .iter()
        .map(Worker::command)
        .collect::<Result<Vec<_>, _>>()?;
    if manifest.layers.is_empty() {
        return Err("at least one layer is required".into());
    }
    let mut gates = BTreeMap::new();
    for spec in &manifest.layers {
        let gate = GatingNetwork::from_safetensors(&fs::read(root.join(&spec.gate))?)?;
        if gate.latent().is_some() {
            return Err("latent projection layers require an application-side adapter".into());
        }
        if gate.d_model() == 0
            || spec.top_k == 0
            || spec.top_k > gate.num_experts()
            || spec.experts.len() != gate.slot_count()
            || spec.experts.iter().any(|(i, _)| *i >= commands.len())
            || gates.insert(spec.layer, (gate, spec.top_k)).is_some()
        {
            return Err("invalid gate, placement, top_k or duplicate layer".into());
        }
    }
    let mut pool = ExpertPool::start(&mut commands, Duration::from_secs(120))?;
    for spec in manifest.layers {
        for (index, (owner, file)) in spec.experts.into_iter().enumerate() {
            pool.place(
                owner,
                ExpertId::new(spec.layer, u32::try_from(index)?),
                fs::read(root.join(file))?,
            )?;
        }
    }
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let input: Input = serde_json::from_str(&line?)?;
        let (gate, k) = gates.get(&input.layer).ok_or("unknown layer")?;
        let d = gate.d_model();
        if input.hidden.is_empty()
            || !input.hidden.len().is_multiple_of(d)
            || !input.hidden.iter().all(|v| v.is_finite())
        {
            return Err("invalid hidden rows".into());
        }
        let x = ndarray::ArrayView2::from_shape((input.hidden.len() / d, d), &input.hidden)?;
        let routes = gate.route_batch(input.layer, x, *k);
        let y = pool.forward(&routes, &input.hidden)?;
        serde_json::to_writer(&mut out, &y)?;
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_literal_ssh_aliases_and_worker_paths() {
        let mut w = Worker {
            ssh: Some("example".into()),
            remote_bin: Some("/opt/engine/praecise-experts".into()),
            device_cache_bytes: Some(4096),
            device: "wgpu".into(),
            budget: 1024,
        };
        let cmd = w.command().unwrap();
        assert!(
            cmd.get_args()
                .any(|a| a == "PRAECISE_MOE_DEVICE_CACHE_BYTES=4096")
        );
        w.ssh = Some("-bad".into());
        assert!(w.command().is_err());
        w.ssh = Some("example".into());
        for path in ["worker", "/a b", "/bin/test;echo", "/tmp/$HOME"] {
            w.remote_bin = Some(path.into());
            assert!(w.command().is_err());
        }
        w.ssh = None;
        assert!(w.command().is_err());
    }
}
