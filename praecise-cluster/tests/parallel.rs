//! Exercise the CLI over real stdin and stdout with two independent test peers.
#![cfg(unix)]
use anyhow::Result;
use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

fn job(node: &str, prompt: &str) -> Value {
    json!({"model":"tiny","route":[node],"task":{"kind":"text","prompt":prompt,"tokens":4}})
}

fn cli(args: &[&str], lines: &[Value]) -> Result<(bool, Vec<Value>)> {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "praecise-parallel-{}-{}.json",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let nodes:Vec<_>=["first","second"].into_iter().map(|name| json!({"name":name,"pool":"test",
        "program":"/usr/bin/python3","profile":concat!(env!("CARGO_MANIFEST_DIR"),"/tests/fault_worker.py"),
        "model":"tiny","revision":"a".repeat(64),"engine":"gguf","device":"cpu",
        "peak_mib":200,"ms_per_unit":1,"economics":{"p95_token_ms":200}})).collect();
    let plan =
        json!({"timeout_seconds":5,"max_transfer_mib":1,"pools_mib":{"test":1024},"nodes":nodes});
    std::fs::File::create_new(&path)?.write_all(plan.to_string().as_bytes())?;
    let mut child = Command::new(env!("CARGO_BIN_EXE_praecise-cluster"))
        .arg(&path)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    {
        let mut stdin = child.stdin.take().unwrap();
        for line in lines {
            writeln!(stdin, "{line}")?;
        }
    }
    let output = child.wait_with_output()?;
    std::fs::remove_file(path)?;
    let results = String::from_utf8(output.stdout)?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<Value>>>()?;
    Ok((output.status.success(), results))
}

#[test]
fn slow_job_does_not_hold_a_batch_barrier_or_replay() -> Result<()> {
    let (ok, rows) = cli(
        &["--parallel", "2"],
        &[
            job("first", "stall"),
            job("second", "ok"),
            job("second", "ok"),
        ],
    )?;
    assert!(!ok);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["index"], 1);
    assert_eq!(rows[1]["index"], 2);
    assert_eq!(rows[1]["stages"][0]["cold"], false);
    assert_eq!(rows[2]["index"], 0);
    assert_eq!(rows[2]["aborted"]["reason"], "deadline");
    Ok(())
}

#[test]
fn parallel_correlates_outputs_and_reports_invalid_jobs_independently() -> Result<()> {
    let jobs: Vec<_> = (0..20)
        .map(|i| job(if i % 2 == 0 { "first" } else { "second" }, "ok"))
        .collect();
    let (ok, mut rows) = cli(&["--parallel", "2"], &jobs)?;
    assert!(ok);
    rows.sort_by_key(|r| r["index"].as_u64());
    assert_eq!(jobs.len(), rows.len());
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(r["index"], i);
        assert_eq!(r["quote"]["nodes"], jobs[i]["route"]);
    }
    let (ok, mut rows) = cli(&["--parallel", "2"], &[Value::Null, job("first", "ok")])?;
    assert!(!ok);
    rows.sort_by_key(|r| r["index"].as_u64());
    assert_eq!(rows[0]["ok"], false);
    assert_eq!(rows[1]["ok"], true);
    Ok(())
}

#[test]
fn flags_are_bounded_and_serial_response_is_unchanged() -> Result<()> {
    for flags in [
        &["--parallel", "0"][..],
        &["--parallel", "33"],
        &["--parallel", "2", "--stream"],
        &["--parallel", "1", "--advisor"],
        &["--parallel", "2", "--quote"],
    ] {
        assert!(!cli(flags, &[])?.0);
    }
    let (ok, one) = cli(&[], &[job("first", "ok")])?;
    assert!(ok && one[0].get("index").is_none());
    Ok(())
}
