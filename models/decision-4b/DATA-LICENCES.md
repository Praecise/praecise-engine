# Data and model licences: Decision fine-tune (decision-4b)

| What | Source (revision) | Licence | Use |
|---|---|---|---|
| Base model Qwen3-4B-Instruct-2507, Q4_K_M GGUF | huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF (a06e946b), weights from Qwen/Qwen3-4B-Instruct-2507 (cdbee75f) | Apache-2.0 | base weights, adapter merged into them |
| CLINC150, "plus" train split | huggingface.co/datasets/clinc/clinc_oos (155b9c71) | CC BY 3.0 (attribution: Larson et al., 2019) | 1,500 intent-routing questions (out-of-scope rows dropped) |
| BANKING77, train split | huggingface.co/datasets/PolyAI/banking77 (18469841) | CC BY 4.0 (attribution: Casanueva et al., PolyAI, 2020) | 800 banking-routing questions |
| CommonsenseQA, train split | huggingface.co/datasets/tau/commonsense_qa (94630fe3) | MIT | 1,000 five-option general-knowledge questions |
| Authored set (`authored.ts`) | written for this job, 11 Dec 2026, by the build session (an AI coding assistant working for Praecise); labels by the same author, no second annotator | Praecise's own | 48 reviews, 36 customer messages, 48 guard requests, each used three times |

Not used: OpenBookQA (licence not stated on its card), any review or sentiment corpus with unclear terms, any
private, customer, artist or scraped data. The 152-question test set (`evals/decide/decide-eval-v1.json`)
is not in the training data: `build-data.ts` refuses to write if any 8-word sequence of a test state or
question appears in a training item (result: 0 overlaps; one authored guard item was reworded to pass).
Training file: `out/decide-train-v1.json`, 4,272 items, sha256
58534fa26e9f3de128c4ffd7d1083809b1d0b4f6b7e82ea64690fffa45efe665 (rebuild with `npx tsx decision-4b/build-data.ts`).
