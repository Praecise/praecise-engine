# The ds4 backend

ds4 (antirez/ds4, MIT) is a C engine that streams routed experts from an SSD
file through a bounded cache. The engine reaches it through `ds4-sys` and the
`ModelBackend` trait ([model-backend.md](model-backend.md)). The ds4 licence and
copyright notice are kept in the vendored submodule (`ds4-sys/ds4/LICENSE`,
`licenses/`) and shipped in the crate.

## Pieces

- `ds4-sys`: builds the vendored submodule and exposes a small C shim
  (`src/shim.c`). Choose `cuda` with nvcc or `metal` on macOS.
- `praecise_runtime::ds4::native::NativeCore`: the `ModelBackend` for ds4, one
  sequence.
- `Ds4Engine<C: ModelBackend>`: generation (chat template, stop handling,
  prefix reuse) over any backend; ds4 is the first.
- `Ds4Stage` (`native_stage.rs`): a layer range of a loaded model that takes and
  returns hidden states. `StageRunner` is the trait it implements; `FakeStage`
  stands in for tests. See [stages.md](stages.md).

## The stage patch

Layer-range stages need a change inside ds4. `ds4-sys/patches/` holds it
(`0001-ergo-layer-range-stage.patch`). `build.rs` does not modify the
submodule checkout: `build_patch.rs` copies the sources to
`$OUT_DIR/ds4-patched`, applies the patches there, and builds that copy. A patch
that does not apply fails the build. `tests/patch_apply.rs` runs the same
function.

## Budget

ds4's `--gpu-vram` is the whole GPU budget of the process: resident weights, KV
and the expert cache together, not the cache alone. The engine computes it from
`BackendBudget::total_bytes()` of the grant that
`praecise_host::BudgetManager` gives the model ([model-backend.md](model-backend.md)).

## One process at a time

ds4 takes a lock file for the life of the process (`DS4_LOCK_FILE`, default
`/tmp/ds4.lock`), so a second ds4 process on the node fails to start. The engine
therefore holds one ds4 model per node.

## Building

```sh
cargo build --release -p praecise-runtime --features ds4        # CPU build
cargo build --release -p praecise-runtime --features ds4-cuda   # adds CUDA; needs nvcc
```

On macOS, the Metal build compiles the Objective-C backend and embeds the
shader sources in the patched copy. The loader still honors explicit shader
path overrides. Launching from another working directory needs no shader
install. The original CPU and CUDA ABI is preserved. Metal has a separate
`pd4_open_metal` entry point. Use `OpenOptions::use_cpu()` for a CPU control.

```sh
cargo build --locked --release -p praecise-runtime --features ds4-metal
cargo test --locked --release -p ds4-sys --features metal --test metal -- --ignored
```

The test dispatches a vector addition on the GPU. The default 47.5 GiB
minimum grant exceeds a 36 GB Mac's capacity. Full Ergo inference and stage
parity on Metal remain open. See [the Mac guide](macos-acceleration.md).

The CUDA build compiles `ds4_cuda.cu` and the vendored mmq kernels with `nvcc`.
`build.rs` removes inherited `CXXFLAGS`, `HOST_CXXFLAGS` and `TARGET_CXXFLAGS`
before that compile: `cc` appends every matching variable to the nvcc command,
and a forced include (set by some toolchains for other crates) breaks nvcc's
host pass over the CUDA headers.

## Running

```sh
cargo run --release -p praecise-runtime --features ds4-cuda --example ds4_ask -- \
    MODEL.gguf --budget-gib 80 [--ctx 65536] [--max-tokens 64] [--prompt TEXT]
```

`ds4_stage_check` runs a layer range against the full model.

## Measured

On one DGX Spark with the 368 GB Ergo file (cache of 2005 expert pairs), through
the backend, a short prompt prefilled at 4.29 tokens/s and decoded at 1.30
tokens/s. Standalone ds4 on the same file: decode 1.39 tokens/s (0.87 with a cache of 12 pairs). Decode takes
8.3 ms per layer when all experts are resident.

Long prompts (measured on the same machine, 5 Dec 2026): prefill 30-40 tokens/s,
decode about 0.65-1.4 tokens/s. A planted word was retrieved at 32,768 and
65,536 tokens of context; Ergo is served at a context of 65,536. The short-prompt
figure above is dominated by start-up, so use the long-prompt rate for planning. Why decode is about 1 token/s: the Ergo file is 368 GB and the machine has about 128 GB of
memory, so most experts are read from SSD for every token. Decode speed is therefore set by
SSD streaming, not by compute. This is the expected cause, not a measurement that isolates it
(we have not, for example, run the same model with all experts resident). The planned attempt to
raise that ceiling is the engine-owned native expert store ([roadmap.md](roadmap.md)); it is
not built and its gain is not measured.

Ergo support is the
`antirez/ds4` `ergo` branch; ds4's main branch does not mention it.
