//! Compare two simultaneous requests on one versus multiple eligible slots.
//! Supply a raw text job. Every named slot is warmed before measurement.
use anyhow::{Context, Result, ensure};
use praecise_cluster::{Allow, Cluster, Plan, Request, Task};
use serde_json::json;
use std::{collections::BTreeMap, io::Read, sync::Barrier, thread, time::Instant};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .context("usage: paired_prefill PLAN PAIRS < job.json")?;
    let count: usize = args.next().context("missing number of pairs")?.parse()?;
    ensure!((1..=1000).contains(&count), "expected 1 to 1000 pairs");
    let plan: Plan = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut input = Vec::new();
    std::io::stdin()
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut input)?;
    let req: Request = serde_json::from_slice(&input)?;
    ensure!(
        req.route.is_empty() && matches!(req.task, Task::Text { .. }),
        "expected unpinned text request"
    );
    let slots = plan
        .nodes
        .iter()
        .map(|n| n.name.clone())
        .collect::<Vec<_>>();
    let cluster = Cluster::open(plan, &Allow::from_env())?;
    let mut reference = None;
    let mut per_device = BTreeMap::<String, usize>::new();
    let mut prompt = 0;
    for name in slots {
        let mut warm = req.clone();
        warm.route.push(name);
        let run = cluster.run(&warm, vec![])?;
        let ids = run.output.value["tokens"]
            .as_array()
            .context("missing tokens")?;
        ensure!(!ids.is_empty(), "empty warmup");
        prompt = run.output.value["input_tokens"]
            .as_u64()
            .context("missing token count")?;
        ensure!(
            reference.get_or_insert(ids.clone()) == ids,
            "warmup mismatch"
        );
    }
    let ids = reference.context("empty plan")?;
    let mut wall = Vec::new();
    for _ in 0..count {
        let start = Instant::now();
        let barrier = Barrier::new(2);
        let run = || {
            barrier.wait();
            cluster.run(&req, vec![])
        };
        let pair = thread::scope(|s| -> Result<_> {
            let a = s.spawn(run);
            let b = run()?;
            Ok([
                a.join()
                    .map_err(|_| anyhow::anyhow!("worker thread failed"))??,
                b,
            ])
        })?;
        wall.push(start.elapsed().as_secs_f64());
        for r in pair {
            ensure!(
                r.output.value["tokens"].as_array() == Some(&ids)
                    && r.output.value["input_tokens"] == prompt,
                "output mismatch"
            );
            *per_device
                .entry(format!("{:?}", r.stages[0].device))
                .or_default() += 1;
        }
    }
    let seconds = wall.iter().sum::<f64>();
    wall.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({"jobs":count*2,"seconds":seconds,"pairs_p50_s":wall[(count-1)/2],
        "pairs_p95_s":wall[(count*95).div_ceil(100)-1],"input_tokens_per_job":prompt,
        "decoded_per_job":ids.len(),"jobs_s":(count*2) as f64/seconds,"placements":per_device})
    );
    Ok(())
}
