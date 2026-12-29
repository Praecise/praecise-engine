//! Test position, ordering and per-sequence isolation of decoder pooling.
#![cfg(feature = "bundled-llama")]

mod common;
use llama_cpp_2::model::LlamaModel;
use praecise_runtime::embed::{EmbedOptions, embed_batched};
use std::time::Instant;

#[test]
#[ignore = "needs a dense decoder GGUF with chat template in PRAECISE_TEST_KV_MODEL"]
fn packed_vectors_follow_serial_inputs_across_batches() {
    let backend = common::backend();
    let model = LlamaModel::load_from_file(backend, common::model_path(), &common::params()).unwrap();
    let options = EmbedOptions {
        n_ctx: 512,
        n_threads: 6,
        dimensions: Some(256),
    };
    let texts = [
        "A boat on a lake.",
        "A long sentence with many different words for testing.",
        "The sun is setting.",
        "One",
        "Стокгольм",
        "Stockholm",
        "Stockholm",
        "1 + 1",
        "3, 5, 7, 11",
        "A final separate prompt that must keep its own slot.",
        "A boat on a lake.",
    ];
    let run = |n| {
        let start = Instant::now();
        let out = embed_batched(backend, &model, "Encode the text", &texts, options, n).unwrap();
        eprintln!("{} inputs, {n} slots: {:?}", out.len(), start.elapsed());
        out
    };
    run(1);
    run(8);
    let reference = run(1);
    let packed = run(8);
    assert_eq!(packed.len(), texts.len());
    for (i, (a, b)) in reference.iter().zip(&packed).enumerate() {
        assert_eq!((b.index, b.tokens, b.vector.len()), (i, a.tokens, 256));
        let cosine: f32 = a.vector.iter().zip(&b.vector).map(|(x, y)| x * y).sum();
        assert!(cosine > 0.999, "input {i} cosine {cosine}");
    }
}
