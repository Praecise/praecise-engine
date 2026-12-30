# Distributed mixture-of-experts execution

This crate routes a layer's selected experts to workers that hold their
weights. A worker computes its contribution and returns a weighted partial
sum. The application still owns attention, residuals and the rest of the model.

## Start with one host

Run these commands from the workspace root. The first test uses local CPU
workers. The second compares packed and dequantized calculations on a GPU.

```sh
cargo test --locked --release -p praecise-moe --test shards
cargo test --locked --release -p praecise-moe --features wgpu --lib \
  packed_matmul_matches_dequantized_with_tail_rows -- --ignored --nocapture
cargo build --locked --release -p praecise-moe --bins --features wgpu
```

On Apple silicon the wgpu worker uses Metal. For a CUDA worker, use a
compatible NVIDIA machine and toolkit.

```sh
cargo build --locked --release -p praecise-moe --bin praecise-experts --features cuda
```

## Choose a placement

- If the model fits one machine, benchmark it there. Replicate independent
  jobs across hosts when the goal is aggregate throughput.
- If experts exceed one host's memory, follow the [MiniCPM5 export and
  worker example](../docs/distributed-experts.md#reproduce-a-minicpm5-expert-split).
  Set the host and device cache budgets separately. Use trusted plans and
  existing authenticated SSH access. Compare outputs with the local reference.
- If a supported decoder needs several machines, use [contiguous layer
  ranges](../docs/distributed-experts.md#layer-parallelism). A stage split
  exchanges hidden rows at boundaries. Expert placement can generate
  traffic inside every routed layer.

The [three-worker experiment](../docs/distributed-experts.md#measurement-on-29-december-2026)
measured one MiniCPM5 layer. Median latency was 4.286 ms locally on the GPU
and 19.490 ms across three workers. The distributed case increased available
capacity. Measure the actual link, batch size, routing skew and cache hit
rate before spreading a latency-sensitive workload across it.
