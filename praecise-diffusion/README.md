# Image, video, audio and 3D generation

This crate runs generation graphs on the workspace's ggml backend. From the
repository root, initialize the submodules and select a device. Apple silicon
uses `metal`. NVIDIA uses `cuda` with a compatible toolkit.

```sh
git submodule update --init --recursive
CHECK_VIDEO=1 scripts/check-gpu.sh metal bench
cargo build --locked --release --features metal -p flux2 -p flux3-image \
  -p qwen-image -p wan-world -p cosmos3 -p ltx2
```

The check uses synthetic inputs for sparse 3D convolution, masked attention,
matrix products, timestep preparation and a two-layer Wan transformer.
The script selects the automatic device. For an explicit CPU reference on
one test, set the device on the Cargo command directly.

```sh
PRAECISE_DEVICE=cpu cargo test --locked --release -p praecise-diffusion \
  --features metal --lib wan_dit::bench::bench_wan_dit_step -- --ignored --exact --nocapture
```

## Generate with local checkpoints

Each model variable below points to its own compatible checkpoint directory.
Keep the matching encoders, tokenizers and decoders together. The examples
assume Cargo's default target directory. Adjust image size and frame count
to the checkpoint and available memory.

```sh
target/release/flux3-image --model "$KLEIN" --precision q8_0 --width 512 --height 512 \
  --seed 42 --runs 3 --prompt "A red canoe reflected in a mountain lake" --out lake.ppm

target/release/qwen-image --pipeline qwen-image-edit --model "$QWEN_EDIT" \
  --reference lake.ppm --prompt "Change the canoe to blue" --seed 42 --out edited.ppm

target/release/wan-world --model "$WAN" --plain-frames 17 --width 256 --height 256 \
  --steps 8 --precision q8_0 --seed 42 --prompt "The canoe moves slowly" --out strip.ppm

target/release/ltx2 --checkpoint "$LTX25" --distilled --staged --gpu-prompt \
  --precision q8_0 --frames 17 --width 512 --height 320 --seed 42 \
  --prompt "A canoe glides across the lake" --out canoe.mp4
```

| Pipeline | What to check |
|---|---|
| FLUX.2 and FLUX.3 | Match the base or distilled schedule and the correct encoder. Compare warm runs separately from first load. |
| Qwen Image | `qwen-image-edit` requires a binary PPM reference. `qwen-image-2.1` also accepts text alone. |
| Wan2.2 | Use the single-transformer TI2V 5B layout with expanded timesteps. The A14B two-expert layout needs additional support. Plain mode writes a vertical PPM strip. |
| LTX-2.5 | The example expects an embedded Gemma 4 tokenizer. Staging releases the encoder before renderer loading. Omit `--gpu-prompt` for CPU prompt encoding. |
| Cosmos3 and Matrix Game | Use `cosmos3 --help` for clip generation. For action sessions give `wan-world` a separate `--world` checkpoint and a Wan `--model`. |
| Audio and 3D | See the [ACE-Step example](../examples/ace-step/src/main.rs) and [mesh pipeline](src/mesh3d.rs). A sparse convolution pass covers only one part of mesh generation. |

## Check quality and memory

Hold the seed, checkpoint, scheduler, shape, step count and precision fixed.
Compare latent errors and final frames. Record model load, prompt encoding,
denoising, VAE decoding, peak memory and swap separately. Recheck a reference
edit before relying on reduced readback. The [measured results](../docs/frontier-acceleration.md#diffusion-image-editing-and-video)
separate component timings from full generation. See [fixture tests](../docs/ignored-tests.md)
for reference comparisons.
