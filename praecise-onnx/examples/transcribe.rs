//! Transcribe one audio file with an ONNX speech model on disk.
//!
//! `cargo run --release -p praecise-onnx --example transcribe -- <family> <model-dir> <audio> [language]`
//!
//! `family` is `whisper-large-v3-turbo` (encoder_model*.onnx, decoder_model_merged*.onnx,
//! tokenizer.json) or `parakeet` (nemo128.onnx, encoder-model*.onnx, decoder_joint-model*.onnx,
//! vocab.txt). The first file in the directory matching each pattern is used.

use std::path::{Path, PathBuf};

use praecise_onnx::audio::{
    ParakeetTranscriber, TranscribeConfig, Transcriber, WhisperFamily, WhisperTranscriber,
};

fn find(dir: &Path, prefix: &str, ext: &str) -> PathBuf {
    let mut hits: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("model directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.starts_with(prefix) && n.ends_with(ext)
        })
        .collect();
    hits.sort();
    hits.into_iter().next().unwrap_or_else(|| panic!("no {prefix}*{ext} in {}", dir.display()))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: transcribe <whisper-large-v3-turbo|parakeet> <model-dir> <audio> [language]");
        std::process::exit(2);
    }
    // CPU only: no accelerators declared.
    praecise_onnx::session::install(
        praecise_onnx::session::OnnxSettings::resolve(&praecise_onnx::session::OnnxConfig::default(), 8),
        praecise_onnx::session::Gpus::default(),
    );
    let dir = Path::new(&a[2]);
    let model: Box<dyn Transcriber> = match a[1].as_str() {
        "whisper-large-v3-turbo" => Box::new(
            WhisperTranscriber::from_onnx(
                find(dir, "encoder_model", ".onnx"),
                find(dir, "decoder_model_merged", ".onnx"),
                dir.join("tokenizer.json"),
                WhisperFamily::LargeV3Turbo,
                30,
            )
            .expect("load whisper"),
        ),
        "parakeet" => Box::new(
            ParakeetTranscriber::from_onnx(
                dir.join("nemo128.onnx"),
                find(dir, "encoder-model", ".onnx"),
                find(dir, "decoder_joint-model", ".onnx"),
                dir.join("vocab.txt"),
                600,
            )
            .expect("load parakeet"),
        ),
        other => panic!("unknown family {other}"),
    };
    let audio = std::fs::read(&a[3]).expect("audio file");
    let config = TranscribeConfig { language: a.get(4).cloned(), ..Default::default() };
    let r = model.transcribe(&audio, &config).expect("transcribe");
    println!(
        "audio {} ms, {} ms to transcribe, language {:?}\n{}",
        r.audio_ms, r.generation_time_ms, r.language, r.text
    );
}
