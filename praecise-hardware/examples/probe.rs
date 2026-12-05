//! Print this machine's capability record as JSON.
//!
//! `cargo run -p praecise-hardware --example probe -- [--dir DIR] [--peer HOST:PORT] [--reserve-gib N]`
use praecise_hardware::probe::{ProbeOptions, TcpEcho, probe};

fn main() {
    let mut opts = ProbeOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dir" => opts.storage_dir = args.next().map(Into::into),
            "--peer" => opts.peer = args.next(),
            "--reserve-gib" => {
                opts.reserve_bytes = args.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(2) << 30;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    println!("{}", probe(&opts, &TcpEcho::default()).to_json());
}
