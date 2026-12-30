//! Exercise real pipes, the watchdog and process lifetime without weights or SSH.
#![cfg(unix)]
use anyhow::Result;
use praecise_cluster::{Aborted, Allow, Cluster, Plan, Request};
use serde_json::json;

fn open(bad: bool) -> Result<Cluster> {
    let mut p: Plan = serde_json::from_value(json!({
        "timeout_seconds":5,"max_transfer_mib":1,"pools_mib":{"one":1024},
        "nodes":[{"name":"first","pool":"one","program":"/usr/bin/python3",
            "profile":concat!(env!("CARGO_MANIFEST_DIR"),"/tests/fault_worker.py"),
            "model":"tiny","revision":"a".repeat(64),"engine":"gguf","device":"cpu",
            "peak_mib":200,"ms_per_unit":1,"economics":{"p95_token_ms":50}}]
    }))?;
    let mut other = p.nodes[0].clone();
    other.name = "second".into();
    other.ms_per_unit = 2.;
    p.nodes.push(other);
    if bad {
        p.nodes[0].program = "/usr/bin/false".into();
    }
    Cluster::open(p, &Allow::default())
}
fn job(prompt: &str) -> Request {
    serde_json::from_value(json!({"model":"tiny","policy":{"retry_once":true},
        "task":{"kind":"text","prompt":prompt,"tokens":4}}))
    .unwrap()
}

#[test]
fn retry_before_output_releases_queue() -> Result<()> {
    let c = open(true)?;
    let result = c.run(&job("ok"), Vec::new())?;
    assert_eq!(result.attempts.len(), 1);
    assert_eq!(result.attempts[0].pieces, 0);
    assert_eq!(result.quote.nodes, ["second"]);
    assert!(c.telemetry().iter().all(|n| n.pending == 0));
    assert!(!c.telemetry()[0].healthy);
    assert!(!c.run(&job("ok"), Vec::new())?.stages[0].cold);
    Ok(())
}

#[test]
fn partial_result_never_replays_even_when_retry_enabled() -> Result<()> {
    let c = open(false)?;
    let mut output = Vec::new();
    let err = c
        .stream(&job("disconnect"), Vec::new(), |v| {
            output.extend_from_slice(v);
            Ok(())
        })
        .unwrap_err();
    assert_eq!(output, b"x");
    assert_eq!(err.downcast_ref::<Aborted>().unwrap().pieces, 1);
    assert_eq!(c.quote(&job("ok"))?.nodes, ["second"]);
    assert!(!c.telemetry()[1].warm);
    Ok(())
}

#[test]
fn stalled_worker_cannot_block_other_slots() -> Result<()> {
    let c = open(false)?;
    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        let c = &c;
        let other = s.spawn(move || {
            c.stream(&job("stall"), Vec::new(), |_| {
                tx.send(())?;
                Ok(())
            })
        });
        rx.recv_timeout(std::time::Duration::from_secs(3))?;
        let mut r = job("ok");
        r.route.push("second".into());
        let reply = c.run(&r, Vec::new())?;
        assert_eq!(reply.output.value["tokens"], json!([1]));
        let err = other.join().unwrap().unwrap_err();
        let a = err.downcast_ref::<Aborted>().unwrap();
        assert_eq!(a.pieces, 1);
        assert_eq!(a.reason, "deadline");
        assert!(a.elapsed_us < 4_000_000);
        Ok(())
    })
}
