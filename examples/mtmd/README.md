# Rust mtmd-cli implementation

Partial port of the mtmd-cli.cpp example in the llama-cpp repository.

## Metal on macOS

From the repository root, use a GGUF and its matching projector. The following
test used [Ministral 3 3B Q4_K_M and mmproj-F16](https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF)
and a newspaper clipping bundled with the pinned submodule.

```sh
cargo run --locked --release -p mtmd --features metal --example mtmd -- \
  -m "$GGUF" --mmproj "$MMPROJ" \
  --image llama-cpp-sys-2/llama.cpp/tools/mtmd/tests/test-1-positive.png \
  -p "Transcribe only the headline at the top of this newspaper clipping." -n 40
```

Check the load log for offloaded layers and the mtmd backend. The default
batch size is 512. Lower `--batch-size` if memory is tight. Use
`--no-mmproj-offload` to run just the projector on CPU or `--no-gpu` to
run both parts on CPU. [Measurements and limitations](../../docs/macos-acceleration.md).

## Usage

### Command Line Interface

To run the mtmd example, you first need to download the model gguf file and the multimodal projection file, e.g. for Gemma3 you may use:

```sh
wget https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf \
https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/mmproj-F16.gguf
```

To then run the example on CPU, provide an image file `my_image.jpg` and run:

```sh
cargo run --locked --release -p mtmd --example mtmd -- \
  --model ./gemma-3-4b-it-Q4_K_M.gguf \
  --mmproj ./mmproj-F16.gguf \
  --image my_image.jpg \
  --prompt "What is in the picture?" \
  --no-gpu \
  --no-mmproj-offload \
  --marker "<start_of_image>"
```
