//! The vendored llama.cpp must know the `qwen4` pre-tokenizer.
//!
//! Qwen4-35B-A3B GGUFs name their pre-tokenizer `qwen4`; a llama.cpp without it
//! refuses the vocabulary ("unknown pre-tokenizer type: 'qwen4'"). This test
//! writes a tiny vocabulary-only GGUF (no tensors) with that pre-tokenizer and
//! loads it with `vocab_only`, so it needs no model download. A control file
//! with a made-up pre-tokenizer must still be refused, which shows the check is
//! real and not a loader that accepts everything.

use std::io::Write;

use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};

const STRING: u32 = 8;
const ARRAY: u32 = 9;
const UINT32: u32 = 4;
const FLOAT32: u32 = 6;
const INT32: u32 = 5;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn key(out: &mut Vec<u8>, name: &str, ty: u32) {
    put_str(out, name);
    out.extend_from_slice(&ty.to_le_bytes());
}

fn kv_str(out: &mut Vec<u8>, name: &str, v: &str) {
    key(out, name, STRING);
    put_str(out, v);
}

fn kv_u32(out: &mut Vec<u8>, name: &str, v: u32) {
    key(out, name, UINT32);
    out.extend_from_slice(&v.to_le_bytes());
}

fn kv_f32(out: &mut Vec<u8>, name: &str, v: f32) {
    key(out, name, FLOAT32);
    out.extend_from_slice(&v.to_le_bytes());
}

/// A GGUF with no tensors: a `qwen2` header (the simplest architecture) around a
/// byte-pair vocabulary whose pre-tokenizer is `pre`.
fn vocab_gguf(pre: &str) -> Vec<u8> {
    let tokens = ["a", "b", "ab", "<|endoftext|>"];
    let mut kvs = Vec::new();
    let mut n = 0u64;
    let mut add = |f: &dyn Fn(&mut Vec<u8>)| {
        f(&mut kvs);
        n += 1;
    };
    add(&|o| kv_str(o, "general.architecture", "qwen2"));
    add(&|o| kv_u32(o, "qwen2.context_length", 128));
    add(&|o| kv_u32(o, "qwen2.embedding_length", 8));
    add(&|o| kv_u32(o, "qwen2.block_count", 1));
    add(&|o| kv_u32(o, "qwen2.feed_forward_length", 16));
    add(&|o| kv_u32(o, "qwen2.attention.head_count", 2));
    add(&|o| kv_f32(o, "qwen2.attention.layer_norm_rms_epsilon", 1e-6));
    add(&|o| kv_str(o, "tokenizer.ggml.model", "gpt2"));
    add(&|o| kv_str(o, "tokenizer.ggml.pre", pre));
    add(&|o| {
        key(o, "tokenizer.ggml.tokens", ARRAY);
        o.extend_from_slice(&STRING.to_le_bytes());
        o.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in tokens {
            put_str(o, t);
        }
    });
    add(&|o| {
        key(o, "tokenizer.ggml.token_type", ARRAY);
        o.extend_from_slice(&INT32.to_le_bytes());
        o.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in [1i32, 1, 1, 3] {
            o.extend_from_slice(&t.to_le_bytes());
        }
    });
    add(&|o| {
        key(o, "tokenizer.ggml.merges", ARRAY);
        o.extend_from_slice(&STRING.to_le_bytes());
        o.extend_from_slice(&1u64.to_le_bytes());
        put_str(o, "a b");
    });

    let mut file = Vec::new();
    file.extend_from_slice(b"GGUF");
    file.extend_from_slice(&3u32.to_le_bytes());
    file.extend_from_slice(&0u64.to_le_bytes()); // tensors
    file.extend_from_slice(&n.to_le_bytes());
    file.extend_from_slice(&kvs);
    while file.len() % 32 != 0 {
        file.push(0);
    }
    file
}

fn write(dir: &std::path::Path, name: &str, pre: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&vocab_gguf(pre))
        .unwrap();
    path
}

/// One test: the backend can be started once per process.
#[test]
fn qwen4_pre_tokenizer_is_known() {
    let dir = std::env::temp_dir().join(format!("qwen4-pre-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let backend = LlamaBackend::init().unwrap();
    let params = LlamaModelParams::default().with_vocab_only(true);

    let good = write(&dir, "qwen4.gguf", "qwen4");
    let model = LlamaModel::load_from_file(&backend, &good, &params)
        .expect("llama.cpp must know the qwen4 pre-tokenizer");
    let ids = model.str_to_token("ab", AddBos::Never).unwrap();
    assert!(!ids.is_empty(), "a loaded qwen4 vocabulary tokenizes text");
    drop(model);

    let bad = write(&dir, "unknown.gguf", "no-such-pre-tokenizer");
    assert!(
        LlamaModel::load_from_file(&backend, &bad, &params).is_err(),
        "an unknown pre-tokenizer must be refused"
    );
    std::fs::remove_dir_all(&dir).ok();
}
