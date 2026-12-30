//! Run newline-delimited jobs against a trusted placement plan.
#[path = "praecise-cluster/advisor.rs"]
mod advisor;
#[path = "praecise-cluster/parallel.rs"]
mod parallel;
use anyhow::{Context, Result, ensure};
use praecise_cluster::{Aborted, Allow, Cluster, Request};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{self, BufRead, Read, Write};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .context("usage: praecise-cluster PLAN [--input RAW] [--out FILE] [--stream] [--quote] [--hash-media] [--advisor] [--parallel N]")?;
    let plan = serde_json::from_slice(&std::fs::read(path)?)?;
    let cluster = Cluster::open(plan, &Allow::from_env())?;
    let mut advisor_mode = false;
    let mut parallel = None;
    let mut quote = false;
    let mut hash_media = false;
    let (mut input, mut out, mut stream) = (None, None, false);
    while let Some(arg) = args.next() {
        if arg == "--advisor" {
            advisor_mode = true;
        } else if arg == "--parallel" {
            ensure!(parallel.is_none(), "duplicate --parallel");
            let n = args
                .next()
                .context("missing parallelism")?
                .to_string_lossy()
                .parse::<usize>()?;
            ensure!((1..=32).contains(&n), "parallelism must be in 1..32");
            parallel = Some(n);
        } else if arg == "--input" {
            input = Some(args.next().context("missing input file")?);
        } else if arg == "--out" {
            out = Some(args.next().context("missing output file")?);
        } else if arg == "--hash-media" {
            hash_media = true;
        } else if arg == "--quote" {
            quote = true;
        } else if arg == "--stream" {
            stream = true;
        } else {
            anyhow::bail!("unexpected option");
        }
    }
    ensure!(!hash_media || out.is_none(), "choose --out or --hash-media");
    if let Some(n) = parallel {
        ensure!(
            !advisor_mode && !quote && !stream && input.is_none() && out.is_none(),
            "parallel mode only accepts independent inline jobs and optional --hash-media"
        );
        return parallel::serve(&cluster, n, hash_media);
    }
    if advisor_mode {
        ensure!(
            !quote && !stream && !hash_media && input.is_none() && out.is_none(),
            "advisor mode is exclusive"
        );
        return advisor::serve(&cluster, io::stdin().lock(), io::stdout().lock());
    }
    serial(
        &cluster,
        input.as_deref(),
        out.as_deref(),
        quote,
        stream,
        hash_media,
    )
}

fn serial(
    cluster: &Cluster,
    input: Option<&std::ffi::OsStr>,
    out: Option<&std::ffi::OsStr>,
    quote: bool,
    stream: bool,
    hash_media: bool,
) -> Result<()> {
    let mut reader = io::stdin().lock();
    let mut writer = io::stdout().lock();
    let mut count = 0;
    let mut failed = false;
    loop {
        let mut line = Vec::new();
        let size = reader
            .by_ref()
            .take(4 * 1024 * 1024 + 1)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            break;
        }
        ensure!(size <= 4 * 1024 * 1024, "job too large");
        count += 1;
        ensure!(
            count == 1 || (input.is_none() && out.is_none()),
            "file mode accepts one job"
        );
        let run = (|| -> Result<_> {
            let req: Request = serde_json::from_slice(&line).context("invalid job")?;
            let size = input
                .as_ref()
                .map(std::fs::metadata)
                .transpose()?
                .map_or(0, |v| v.len());
            ensure!(size <= 64 * 1024 * 1024, "input file too large");
            if quote {
                return Ok(
                    json!({"ok":true,"quote":cluster.quote_with_input_len(&req,usize::try_from(size)?)?,"telemetry":cluster.telemetry()}),
                );
            }
            let body = if let Some(p) = &input {
                let mut data = Vec::new();
                std::fs::File::open(p)?
                    .take(64 * 1024 * 1024 + 1)
                    .read_to_end(&mut data)?;
                ensure!(data.len() <= 64 * 1024 * 1024, "input file too large");
                data
            } else {
                Vec::new()
            };
            let r = cluster.stream(&req, body, |chunk| {
                if stream {
                    writeln!(writer, "{}", json!({"piece":chunk}))?;
                    writer.flush()?;
                }
                Ok(())
            })?;
            completed(&r, out, hash_media)
        })();
        failed |= run.is_err();
        let msg = run.unwrap_or_else(|e| failure(&e));
        writeln!(writer, "{msg}")?;
        writer.flush()?;
    }
    ensure!(!failed, "one or more jobs failed");
    Ok(())
}

fn failure(e: &anyhow::Error) -> serde_json::Value {
    json!({"ok":false,"error":e.to_string(),"aborted":e.downcast_ref::<Aborted>()})
}

fn completed(
    r: &praecise_cluster::Run,
    out: Option<&std::ffi::OsStr>,
    hash_media: bool,
) -> Result<serde_json::Value> {
    let data = &r.output.bytes;
    if !data.is_empty() && !hash_media {
        let file = out.context("binary result requires --out")?;
        std::fs::File::create_new(file)?.write_all(data)?;
    }
    Ok(
        json!({"ok":true,"quote":r.quote,"attempts":r.attempts,"value":r.output.value,"stages":r.stages,"elapsed_us":r.elapsed_us,
        "first_token_us":r.first_token_us,"bytes":data.len(),
        "sha256":(!data.is_empty()).then(||hex::encode(Sha256::digest(data)))}),
    )
}
