//! A graph that serves more than text declares inputs for the other
//! modalities; a text request must still run it. The graph here is built in
//! the test: `input_ids` and `attention_mask` as a text encoder has, plus an
//! `image_features` input of shape [n, 1] that a Concat joins to the text
//! rows, the way EmbeddingGemma 2's `multimodal_merge` does. Fed nothing for
//! `image_features`, ONNX Runtime refuses the run; fed an empty tensor, the
//! output is the text rows alone.

use praecise_onnx::session::{Gpus, OnnxConfig, OnnxSettings, install};
use praecise_onnx::text_embedding::{
    EmbeddingTemplate, GenericTextEncoder, TextEmbedConfig, TextEncoder, TextEncoderFamily,
};

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn field(num: u32, wire: u8, body: &[u8], out: &mut Vec<u8>) {
    varint(u64::from(num) << 3 | u64::from(wire), out);
    if wire == 2 {
        varint(body.len() as u64, out);
    }
    out.extend_from_slice(body);
}

fn bytes(num: u32, body: &[u8]) -> Vec<u8> {
    let mut o = Vec::new();
    field(num, 2, body, &mut o);
    o
}

fn int(num: u32, v: u64) -> Vec<u8> {
    let mut o = Vec::new();
    let mut b = Vec::new();
    varint(v, &mut b);
    field(num, 0, &b, &mut o);
    o
}

fn value_info(name: &str, elem: u64, dims: &[Option<i64>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims {
        let dim = match d {
            Some(v) => int(1, *v as u64),
            None => bytes(2, b"n"),
        };
        shape.extend(bytes(1, &dim));
    }
    let mut tensor = int(1, elem);
    tensor.extend(bytes(2, &shape));
    let ty = bytes(1, &tensor);
    let mut vi = bytes(1, name.as_bytes());
    vi.extend(bytes(2, &ty));
    vi
}

fn node(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        n.extend(bytes(1, i.as_bytes()));
    }
    n.extend(bytes(2, output.as_bytes()));
    n.extend(bytes(4, op.as_bytes()));
    for a in attrs {
        n.extend(bytes(5, a));
    }
    n
}

fn attr_int(name: &str, v: u64) -> Vec<u8> {
    let mut a = bytes(1, name.as_bytes());
    a.extend(int(3, v));
    a.extend(int(20, 2));
    a
}

fn attr_ints(name: &str, vs: &[u64]) -> Vec<u8> {
    let mut a = bytes(1, name.as_bytes());
    for v in vs {
        a.extend(int(8, *v));
    }
    a.extend(int(20, 7));
    a
}

fn model(with_image_input: bool) -> Vec<u8> {
    let mut g = Vec::new();
    g.extend(bytes(
        1,
        &node("Cast", &["input_ids"], "ids_f", &[attr_int("to", 1)]),
    ));
    g.extend(bytes(
        1,
        &node(
            "ReduceMean",
            &["ids_f"],
            "ids_mean",
            &[attr_ints("axes", &[1]), attr_int("keepdims", 1)],
        ),
    ));
    let concat_in: &[&str] = if with_image_input {
        &["ids_mean", "image_features"]
    } else {
        &["ids_mean"]
    };
    g.extend(bytes(
        1,
        &node(
            "Concat",
            concat_in,
            "sentence_embedding",
            &[attr_int("axis", 0)],
        ),
    ));
    g.extend(bytes(2, b"text_with_extra_inputs"));
    g.extend(bytes(11, &value_info("input_ids", 7, &[None, None])));
    g.extend(bytes(11, &value_info("attention_mask", 7, &[None, None])));
    if with_image_input {
        g.extend(bytes(
            11,
            &value_info("image_features", 1, &[None, Some(1)]),
        ));
    }
    g.extend(bytes(
        12,
        &value_info("sentence_embedding", 1, &[None, Some(1)]),
    ));
    let mut m = int(1, 8);
    let mut opset = bytes(1, b"");
    opset.extend(int(2, 17));
    m.extend(bytes(8, &opset));
    m.extend(bytes(7, &g));
    m
}

const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
"model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"world":2},"unk_token":"[UNK]"}}"#;

fn encoder(dir: &std::path::Path, with_image_input: bool) -> GenericTextEncoder {
    install(
        OnnxSettings::resolve(&OnnxConfig::default(), 2),
        Gpus::default(),
    );
    let onnx = dir.join(if with_image_input {
        "multi.onnx"
    } else {
        "text.onnx"
    });
    std::fs::write(&onnx, model(with_image_input)).unwrap();
    let tok = dir.join("tokenizer.json");
    std::fs::write(&tok, TOKENIZER).unwrap();
    GenericTextEncoder::from_onnx(
        onnx,
        tok,
        TextEncoderFamily::SentenceEmbedding,
        EmbeddingTemplate::None,
        1,
        32,
    )
    .unwrap()
}

#[test]
fn a_text_request_runs_a_graph_that_declares_inputs_for_other_modalities() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = TextEmbedConfig::default();
    let texts = ["hello world".into(), "world".into()];
    let plain = encoder(dir.path(), false).embed(&texts, &cfg).unwrap();
    let multi = encoder(dir.path(), true).embed(&texts, &cfg).unwrap();
    assert_eq!(
        multi.embeddings.len(),
        2,
        "one row per text, none from the empty image input"
    );
    assert_eq!(
        multi.embeddings, plain.embeddings,
        "the extra input changes nothing"
    );
}

/// The real EmbeddingGemma 2 export declares `image_features`,
/// `video_features` and `audio_features` as float32 [num_*_tokens, 512] beside
/// the text inputs. Runs when a bundle (`onnx/model.onnx` and `tokenizer.json`)
/// is at `PRAECISE_EMBEDDINGGEMMA2_BUNDLE` or the testnet models directory.
#[test]
fn the_real_embeddinggemma2_export_embeds_text() {
    let dir = std::env::var("PRAECISE_EMBEDDINGGEMMA2_BUNDLE")
        .unwrap_or_else(|_| "/var/lib/tenzro-testnet/models/embeddinggemma-2-bundle".into());
    let dir = std::path::Path::new(&dir);
    let (onnx, tok) = (dir.join("onnx/model.onnx"), dir.join("tokenizer.json"));
    if !onnx.exists() || !tok.exists() {
        eprintln!("skipped: no EmbeddingGemma 2 bundle at {}", dir.display());
        return;
    }
    install(
        OnnxSettings::resolve(&OnnxConfig::default(), 4),
        Gpus::default(),
    );
    let enc = GenericTextEncoder::from_onnx(
        onnx,
        tok,
        TextEncoderFamily::SentenceEmbedding,
        EmbeddingTemplate::GemmaTask {
            default_task: "search result".into(),
        },
        768,
        256,
    )
    .unwrap();
    let out = enc
        .embed(&["hello world".into()], &TextEmbedConfig::default())
        .unwrap();
    assert_eq!(out.embeddings.len(), 1);
    assert_eq!(out.embeddings[0].len(), 768);
    assert!(out.embeddings[0].iter().all(|x| x.is_finite()));
    assert!(out.embeddings[0].iter().any(|x| *x != 0.0));
}
