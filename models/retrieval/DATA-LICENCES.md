# Data and model licences: retrieval embedding

| What | Source (revision) | Licence | Use |
|---|---|---|---|
| Base: Qwen3-Embedding-0.6B f16 GGUF | huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF (370f27d7) | Apache-2.0 | base, LoRA trained on it |
| Strong baseline: bge-base-en-v1.5 f16 GGUF | huggingface.co/CompendiumLabs/bge-base-en-v1.5-gguf (24914efd), weights BAAI/bge-base-en-v1.5 | MIT | comparison only |
| Corpus | Praecise's own docs: praecise-engine/docs, praecise-console/docs, praecise-cloud-website blog, rivier/docs (product docs; research notes, audits and runbooks left out; passages naming other brands dropped) | Praecise's own | 2,440 passages, documents split 60/40 train/test (seed 1211) |
| Eval queries | `queries-v1.tsv`: 219 queries written for this job, 11 Dec 2026, by the build session (an AI coding assistant working for Praecise), one per sampled test passage; that passage is the judged relevant one; no second annotator | Praecise's own | eval only |
| Training pairs | from train-split documents only: section heading -> passage (1,219) and inverse cloze, one sentence -> rest of passage (803) | Praecise's own | training |
