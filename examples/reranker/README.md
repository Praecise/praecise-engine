# Rust Reranker Implementation

A Rust implementation of cross-encoder based reranking using llama-cpp-2. Cross-encoder reranking is a more accurate way to determine similarity between queries and documents compared to traditional embedding-based approaches.

## Overview

This implementation adds a new pooling type `LLAMA_POOLING_TYPE_RANK` which enables cross-encoder based reranking. Unlike traditional embedding approaches that encode query and document separately, this method:

- Processes query and document pairs together in a single pass
- Directly evaluates semantic relationships between the pairs
- Outputs raw similarity scores indicating relevance

## Usage

From the repository root, set `GGUF` to a local reranker. For example, on
Apple silicon use the following command.

```sh
cargo run --locked --release -p reranker --features metal -- \
  --model-path "$GGUF" --query "What is a panda?" \
  --documents "Hello" "A panda is a bear." --pooling rank
```

Use `--disable-gpu` to compare the same Metal build on CPU. For NVIDIA,
build with `--features cuda` on a host with the CUDA toolkit. See the
[hardware guide](../../docs/hardware.md) for backend coverage.

### CLI Arguments

- `--model-path`: Path to the GGUF model file
- `--query`: The search query
- `--documents`: One or more documents to rank against the query
- `--pooling`: Pooling type (options: none, mean, rank)

### Pooling Types

- `rank`: Performs cross-encoder reranking


Note: The raw scores are not normalized through a sigmoid function. If you need scores between 0-1, you'll need to implement sigmoid normalization in your application code.

# Additional notes

- Query and documents are concatenated using the format <bos>query</eos><sep>answer</eos>

## Supported Models

Some tested models:

- [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- [jinaai/jina-reranker-v1-tiny-en](https://huggingface.co/jinaai/jina-reranker-v1-tiny-en)

Not tested others, but anything supported by llama.cpp should work.

## Implementation Details

This is a close Rust implementation of the reranker implementation discussed in [llama.cpp PR #9510](https://github.com/ggerganov/llama.cpp/pull/9510).

## Potential issues

The bos, eos, sep tokens are being hardcoded. We need to ideally get it from the model and build out the prompts based on each specific model.
