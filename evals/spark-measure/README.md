# Spark measurement examples

Built with `--features cuda` (set `CC=clang CXX=clang++ CUDAHOSTCXX=g++`, leave `CMAKE_CUDA_ARCHITECTURES` unset; the build script refuses it).

- `prefix_measure`: persistent prefix store, cold vs split-cold vs store miss vs store hit (reopened store), 2000 and 20000 tokens.
- `attest_measure`: records a generation as stage attestations, replay-verifies, tampers, spot-check sampler.
- `fit_measure` (`-p praecise-host`): probe plus `fit()` for the models in `models.json`.
- `decide_eval --gpu --stride 4`: the decide evaluation on the GPU.

Raw results of the 5 Dec 2026 run: `prefix.json`, `attest.json`, `fit.json`. See the measured sections in `docs/prefix-reuse.md`, `docs/attestation.md`, `docs/hardware-probe.md`, `docs/decide.md`.

Second run (5 Dec 2026, Qwen3 4B Instruct 2507 Q4_K_M, plain attention): `prefix-qwen3-4b.json` and `decide-qwen3-4b.json`, same examples (`prefix_measure ... --sizes 2000,20000 --gen 32 --ctx 24576`, `decide_eval --gpu --threads 8 --stride 4`). See `docs/prefix-reuse.md` and `docs/decide.md`.
