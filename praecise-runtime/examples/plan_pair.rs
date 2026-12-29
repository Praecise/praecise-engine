//! Read a measured two-host profile from stdin. No model or network required.
use praecise_runtime::pipeline::placement::Pair;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pair: Pair = serde_json::from_reader(std::io::stdin().lock())?;
    let plan = pair.plan()?;
    for (i, range) in plan.ranges.iter().enumerate() {
        println!(
            "stage {i}: blocks {}..{}, {} bytes",
            range.begin, range.end, plan.bytes[i]
        );
    }
    println!(
        "estimated µs/token: {} blocks + {} link (excludes head, sampling and framing)",
        plan.compute_micros, plan.link_micros
    );
    Ok(())
}
