//! Private stdio worker. Launch locally or over an authenticated SSH pipe.
use praecise_moe::{Gpus, MoeExpertRuntime, ResidencyConfig, shard};
use std::io;

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [device, budget] = args.as_slice() else {
        return Err(io::Error::other(
            "usage: praecise-experts cpu|cuda|wgpu BYTES",
        ));
    };
    let gpus = match device.as_str() {
        "cpu" => Gpus::default(),
        "cuda" => Gpus {
            nvidia: true,
            other: false,
        },
        "wgpu" => Gpus {
            other: true,
            nvidia: false,
        },
        _ => return Err(io::Error::other("unknown worker backend")),
    };
    let bytes = budget.parse::<u64>().map_err(io::Error::other)?;
    let rt = MoeExpertRuntime::with_config(ResidencyConfig::auto().with_memory_budget(bytes), gpus);
    if bytes == 0
        || rt.backend_kind().is_none()
        || (device != "cpu" && rt.compute_backend() != device)
    {
        return Err(io::Error::other(
            "invalid budget or requested GPU unavailable",
        ));
    }
    eprintln!(
        "expert worker: {} ({bytes} byte weight budget)",
        rt.compute_backend()
    );
    shard::serve(&rt, io::stdin().lock(), io::stdout().lock())
}
