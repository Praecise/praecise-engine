#!/bin/sh
# Model-free checks on real hardware. Run from the repository root.
set -eu
backend=${1:-metal}
case "$backend" in
    metal|cuda) ;;
    *) echo "usage: $0 [metal|cuda] [bench]" >&2; exit 2 ;;
esac
export PRAECISE_DEVICE=auto
cargo run --locked -q -p praecise-hardware --bin praecise-hw -- machine
graph_test() {
    test_name=$1; shift
    cargo test --locked --release -p praecise-diffusion --features "$backend" --lib "$test_name" -- --exact --nocapture "$@"
}
graph_test sparse3d::tests::sparse_convolution_gpu --ignored
graph_test ggml::backend_tests::attention_matches_a_direct_computation_off_the_tile_boundary
if [ "$backend" = metal ] && [ "${CHECK_DS4:-0}" = 1 ]; then
    cargo test --locked --release -p ds4-sys --features metal --test metal -- --ignored --nocapture
fi
if [ "${2:-}" = bench ]; then
    for tokens in 1 32 512; do
        export PRAECISE_BENCH_TOKENS=$tokens
        graph_test ggml::backend_tests::bench_linear --ignored
    done
    graph_test ggml::backend_tests::bench_attention --ignored
    graph_test flux3::time_tests::bench_stream_times --ignored
    if [ "${CHECK_VIDEO:-0}" = 1 ]; then
        graph_test wan_dit::bench::bench_patch_times --ignored
        graph_test wan_dit::bench::bench_wan_dit_step --ignored
    fi
fi
