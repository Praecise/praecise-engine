//! Read-only GGUF header probe: which engine serves an Ergo file.
//!
//! Two layouts of Ergo exist. The one antirez converted (`ds4`) carries
//! `ergo.attention.global_period` and `ergo.expert_preload_order`; the
//! upstream one (ggml-org/Ergo-GGUF, llama.cpp) carries
//! `ergo.expert_weights_norm` and `ergo.attention.sliding_window_pattern`.
//! Both say `general.architecture = ergo`, so the architecture alone cannot
//! route a file. Only the header is read: the metadata key-value section,
//! never a tensor.

use std::io::{BufReader, Read, Seek};
use std::path::Path;

use super::{Ds4Error, Result};
use crate::backend::Backend;

/// The architecture both Ergo layouts declare.
pub const ARCH: &str = "ergo";
/// Keys only the ds4 layout has; either one marks it.
pub const DS4_KEYS: [&str; 2] = ["ergo.attention.global_period", "ergo.expert_preload_order"];
/// Keys of the upstream layout.
pub const UPSTREAM_KEYS: [&str; 2] = [
    "ergo.expert_weights_norm",
    "ergo.attention.sliding_window_pattern",
];

const MAX_KEYS: u64 = 1 << 20;
const MAX_KEY_LEN: u64 = 1 << 16;
const MAX_ARCH_LEN: u64 = 256;
const MAX_DEPTH: u32 = 4;

/// Which engine a file belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Ergo in the ds4 layout: [`Backend::Ds4`].
    Ds4,
    /// Ergo in the upstream layout: llama.cpp.
    Upstream,
    /// Any other architecture, or an Ergo header with neither layout's keys:
    /// not ours to route, left on the default engine.
    Other,
}

/// What the header says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    /// `general.architecture`, when present.
    pub architecture: Option<String>,
    /// A key only the ds4 layout has is present.
    pub has_ds4_keys: bool,
    /// A key of the upstream layout is present.
    pub has_upstream_keys: bool,
}

impl Probe {
    /// The layout the keys name. ds4 wins when both sets are present: the
    /// ds4 keys exist nowhere upstream.
    #[must_use]
    pub fn layout(&self) -> Layout {
        if self.architecture.as_deref() != Some(ARCH) {
            Layout::Other
        } else if self.has_ds4_keys {
            Layout::Ds4
        } else if self.has_upstream_keys {
            Layout::Upstream
        } else {
            Layout::Other
        }
    }

    /// The backend for the file: ds4 for its layout, llama.cpp for everything
    /// else.
    #[must_use]
    pub fn backend(&self) -> Backend {
        match self.layout() {
            Layout::Ds4 => Backend::Ds4,
            Layout::Upstream | Layout::Other => Backend::LlamaCpp,
        }
    }
}

/// Probe the GGUF file at `path` (read-only; only the header is read).
///
/// # Errors
/// When the file cannot be opened or its header is not a GGUF v2/v3 header.
pub fn probe_file(path: &Path) -> Result<Probe> {
    probe_reader(std::fs::File::open(path)?)
}

/// The backend that serves the file at `path`.
///
/// # Errors
/// As [`probe_file`].
pub fn select_backend(path: &Path) -> Result<Backend> {
    Ok(probe_file(path)?.backend())
}

/// Probe a GGUF stream.
///
/// # Errors
/// When the stream is not a GGUF v2/v3 header, or ends inside it.
pub fn probe_reader<R: Read + Seek>(r: R) -> Result<Probe> {
    let mut r = BufReader::with_capacity(1 << 16, r);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(short)?;
    if &magic != b"GGUF" {
        return Err(Ds4Error::Probe("not a GGUF file".into()));
    }
    let version = u32le(&mut r)?;
    if !(2..=3).contains(&version) {
        return Err(Ds4Error::Probe(format!(
            "GGUF version {version} is not read (2 and 3 are, little-endian)"
        )));
    }
    let _tensors = u64le(&mut r)?;
    let keys = u64le(&mut r)?;
    if keys > MAX_KEYS {
        return Err(Ds4Error::Probe(format!("{keys} metadata keys")));
    }
    let mut probe = Probe {
        architecture: None,
        has_ds4_keys: false,
        has_upstream_keys: false,
    };
    for _ in 0..keys {
        let key = read_string(&mut r, MAX_KEY_LEN)?;
        let ty = u32le(&mut r)?;
        if key == b"general.architecture" && ty == STRING {
            probe.architecture =
                Some(String::from_utf8_lossy(&read_string(&mut r, MAX_ARCH_LEN)?).into_owned());
            continue;
        }
        if DS4_KEYS.iter().any(|k| key == k.as_bytes()) {
            probe.has_ds4_keys = true;
        } else if UPSTREAM_KEYS.iter().any(|k| key == k.as_bytes()) {
            probe.has_upstream_keys = true;
        }
        skip_value(&mut r, ty, 0)?;
    }
    Ok(probe)
}

const STRING: u32 = 8;
const ARRAY: u32 = 9;

fn short(e: std::io::Error) -> Ds4Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        Ds4Error::Probe("the header ends early".into())
    } else {
        Ds4Error::Io(e)
    }
}

fn u32le<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(short)?;
    Ok(u32::from_le_bytes(b))
}

fn u64le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(short)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R, max: u64) -> Result<Vec<u8>> {
    let len = u64le(r)?;
    if len > max {
        return Err(Ds4Error::Probe(format!(
            "a string of {len} bytes where at most {max} are read"
        )));
    }
    let mut b =
        vec![0u8; usize::try_from(len).map_err(|_| Ds4Error::Probe("string length".into()))?];
    r.read_exact(&mut b).map_err(short)?;
    Ok(b)
}

/// Byte size of a fixed-width value type, `None` for strings and arrays.
fn fixed_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip<R: Read + Seek>(r: &mut BufReader<R>, n: u64) -> Result<()> {
    let n = i64::try_from(n)
        .map_err(|_| Ds4Error::Probe("a value longer than the file can be".into()))?;
    r.seek_relative(n)?;
    Ok(())
}

fn skip_value<R: Read + Seek>(r: &mut BufReader<R>, ty: u32, depth: u32) -> Result<()> {
    if let Some(n) = fixed_size(ty) {
        // read, not seek, so a header cut inside its last value is noticed
        let mut scratch = [0u8; 8];
        return r
            .read_exact(&mut scratch[..usize::try_from(n).unwrap_or(8)])
            .map_err(short);
    }
    match ty {
        STRING => {
            let len = u64le(r)?;
            skip(r, len)
        }
        ARRAY => {
            if depth >= MAX_DEPTH {
                return Err(Ds4Error::Probe("arrays nested too deep".into()));
            }
            let elem = u32le(r)?;
            let count = u64le(r)?;
            if let Some(n) = fixed_size(elem) {
                return skip(
                    r,
                    n.checked_mul(count)
                        .ok_or_else(|| Ds4Error::Probe("array size".into()))?,
                );
            }
            for _ in 0..count {
                skip_value(r, elem, depth + 1)?;
            }
            Ok(())
        }
        other => Err(Ds4Error::Probe(format!("unknown value type {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    /// A synthetic GGUF v3 header: `(key, value)` pairs, no tensors.
    enum V {
        Str(&'static str),
        U32(u32),
        Bool(bool),
        F32s(Vec<f32>),
        Strs(Vec<&'static str>),
    }

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn header(version: u32, kv: &[(&str, V)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(version.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            string(&mut out, k);
            match v {
                V::Str(s) => {
                    out.extend(8u32.to_le_bytes());
                    string(&mut out, s);
                }
                V::U32(n) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(n.to_le_bytes());
                }
                V::Bool(b) => {
                    out.extend(7u32.to_le_bytes());
                    out.push(u8::from(*b));
                }
                V::F32s(xs) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(6u32.to_le_bytes());
                    out.extend((xs.len() as u64).to_le_bytes());
                    for x in xs {
                        out.extend(x.to_le_bytes());
                    }
                }
                V::Strs(ss) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(8u32.to_le_bytes());
                    out.extend((ss.len() as u64).to_le_bytes());
                    for s in ss {
                        string(&mut out, s);
                    }
                }
            }
        }
        out
    }

    fn probe(bytes: Vec<u8>) -> Result<Probe> {
        probe_reader(Cursor::new(bytes))
    }

    #[test]
    fn the_ds4_layout_routes_to_ds4() {
        let p = probe(header(
            3,
            &[
                ("general.architecture", V::Str("ergo")),
                ("tokenizer.ggml.tokens", V::Strs(vec!["a", "bb", "ccc"])),
                ("ergo.attention.global_period", V::U32(4)),
            ],
        ))
        .unwrap();
        assert_eq!(p.layout(), Layout::Ds4);
        assert_eq!(p.backend(), Backend::Ds4);
    }

    #[test]
    fn the_preload_order_alone_marks_the_ds4_layout() {
        let p = probe(header(
            3,
            &[
                ("general.architecture", V::Str("ergo")),
                ("ergo.expert_preload_order", V::F32s(vec![1.0, 2.0])),
            ],
        ))
        .unwrap();
        assert_eq!(p.backend(), Backend::Ds4);
    }

    #[test]
    fn the_upstream_layout_stays_on_llama_cpp() {
        let p = probe(header(
            3,
            &[
                ("ergo.expert_weights_norm", V::Bool(true)),
                ("general.architecture", V::Str("ergo")),
                (
                    "ergo.attention.sliding_window_pattern",
                    V::F32s(vec![0.0; 6]),
                ),
            ],
        ))
        .unwrap();
        assert_eq!(p.layout(), Layout::Upstream);
        assert_eq!(p.backend(), Backend::LlamaCpp);
    }

    #[test]
    fn another_architecture_is_not_routed_to_ds4_even_with_the_key() {
        let p = probe(header(
            3,
            &[
                ("general.architecture", V::Str("llama")),
                ("ergo.attention.global_period", V::U32(4)),
            ],
        ))
        .unwrap();
        assert_eq!(p.layout(), Layout::Other);
        assert_eq!(p.backend(), Backend::LlamaCpp);
    }

    #[test]
    fn an_ergo_header_with_neither_layouts_keys_is_left_on_llama_cpp() {
        let p = probe(header(2, &[("general.architecture", V::Str("ergo"))])).unwrap();
        assert_eq!(p.layout(), Layout::Other);
        assert_eq!(p.backend(), Backend::LlamaCpp);
    }

    #[test]
    fn a_file_without_an_architecture_is_other() {
        let p = probe(header(3, &[("general.name", V::Str("x"))])).unwrap();
        assert_eq!(p.architecture, None);
        assert_eq!(p.layout(), Layout::Other);
    }

    #[test]
    fn bad_headers_are_errors_not_guesses() {
        assert!(probe(b"GGML\0\0\0\0".to_vec()).is_err());
        assert!(probe(header(1, &[])).is_err());
        assert!(probe(header(9, &[])).is_err());
        let full = header(
            3,
            &[
                ("general.architecture", V::Str("ergo")),
                ("ergo.attention.global_period", V::U32(4)),
            ],
        );
        for cut in [3, 7, 20, full.len() - 2] {
            assert!(probe(full[..cut].to_vec()).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn a_real_file_is_probed_from_its_path() {
        let dir = std::env::temp_dir().join(format!("praecise-ds4-probe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("m.gguf");
        std::fs::write(
            &f,
            header(
                3,
                &[
                    ("general.architecture", V::Str("ergo")),
                    ("ergo.attention.global_period", V::U32(4)),
                ],
            ),
        )
        .unwrap();
        assert_eq!(select_backend(&f).unwrap(), Backend::Ds4);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
