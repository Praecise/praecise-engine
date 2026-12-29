//! A layer-range stage of Ergo over the linked ds4 (see [`super::stage`]).

use std::ffi::{c_char, c_int};
use std::path::Path;

use ds4_sys as sys;

use super::native::{OpenOptions, open_raw};
use super::plan::MemoryPlan;
use super::stage::{ERGO_LAYERS, HIDDEN, StageInfo, StageRunner, stage_error, validate_range};
use super::{Ds4Error, Result};

/// Length of the error buffer handed to ds4.
const ERR_LEN: usize = 512;

/// Layers `lo..=hi` of an Ergo file, opened as a stage.
///
/// The file may be the whole model or a slice holding just these layers (see
/// `ergo_slice.py`); a slice must keep the token embedding when `lo` is 0 and
/// the output head when `hi` is the last layer. The same process-wide rules as
/// [`Ds4Engine`](super::Ds4Engine) hold: ds4 refuses to open beside another
/// ds4 engine or stage of the process, and an open it abandoned with `exit()`
/// fails every later open until the host restarts.
#[derive(Debug)]
pub struct Ds4Stage {
    engine: *mut sys::ds4_engine,
    session: *mut sys::ds4_session,
    info: StageInfo,
}

// SAFETY: the pointers are owned by this value and only used through
// `&mut self` (or `&self` for reads of plain counters); ds4 treats an engine
// and its session as single-threaded.
unsafe impl Send for Ds4Stage {}

impl Ds4Stage {
    /// Open layers `layer_lo..=layer_hi` of the file at `model_path`, with
    /// the default context and the backend of the build (CUDA with
    /// `ds4-cuda`, Metal with `ds4-metal`). `memory` is the resident and expert-cache split (see
    /// [`plan_memory`](super::plan_memory)); a stage needs far less than the
    /// whole model, so it may be built directly.
    ///
    /// # Errors
    /// [`Ds4Error::Stage`] for a bad range; otherwise as
    /// [`open`](super::native::open).
    pub fn open(
        model_path: &Path,
        layer_lo: u32,
        layer_hi: u32,
        memory: MemoryPlan,
    ) -> Result<Self> {
        Self::open_with(model_path, layer_lo, layer_hi, &OpenOptions::new(memory))
    }

    /// [`Ds4Stage::open`] with explicit options (context size, backend,
    /// threads).
    ///
    /// # Errors
    /// As [`Ds4Stage::open`].
    pub fn open_with(
        model_path: &Path,
        layer_lo: u32,
        layer_hi: u32,
        options: &OpenOptions,
    ) -> Result<Self> {
        validate_range(layer_lo, layer_hi, ERGO_LAYERS)?;
        let (engine, session) = open_raw(model_path, options, Some((layer_lo, layer_hi)))?;
        let mut raw = sys::pd4_stage_info::default();
        // SAFETY: `engine` is open; `raw` is an out slot.
        let rc = unsafe { sys::pd4_stage_info_get(engine, &raw mut raw) };
        let free = |engine, session| {
            // SAFETY: both were created by `open_raw` and are freed once.
            unsafe {
                sys::ds4_session_free(session);
                sys::ds4_engine_close(engine);
            }
        };
        if rc != 0 {
            free(engine, session);
            return Err(Ds4Error::Engine(
                "the opened model is not an Ergo stage (no stage info)".into(),
            ));
        }
        // SAFETY: `session` was just created.
        let max_tokens = unsafe { sys::pd4_stage_max_tokens(session) };
        if raw.hidden as usize != HIDDEN || max_tokens == 0 {
            free(engine, session);
            return Err(Ds4Error::Engine(format!(
                "unexpected stage shape: hidden {}, max tokens {max_tokens}",
                raw.hidden
            )));
        }
        let info = StageInfo {
            n_layer: raw.n_layer,
            lo: raw.lo,
            hi: raw.hi,
            hidden: raw.hidden as usize,
            vocab: raw.vocab as usize,
            n_swa: raw.n_swa,
            max_tokens,
            pos: 0,
            has_embedding: raw.has_embedding != 0,
            has_head: raw.has_head != 0,
        };
        Ok(Self {
            engine,
            session,
            info,
        })
    }

    fn call(&self, op: &str, f: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<()> {
        let mut err = [0 as c_char; ERR_LEN];
        let rc = f(err.as_mut_ptr(), ERR_LEN);
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: ds4 NUL-terminates what it writes; the buffer starts zeroed
        // and the last byte is never written (ERR_LEN is passed whole, ds4
        // truncates with a terminator).
        let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
        Err(stage_error(op, &msg))
    }
}

impl StageRunner for Ds4Stage {
    fn info(&self) -> StageInfo {
        // SAFETY: a plain read of a counter of the open session.
        let pos = unsafe { sys::pd4_stage_pos(self.session) };
        StageInfo {
            pos,
            ..self.info.clone()
        }
    }

    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        self.info.check_embed(tokens)?;
        let n =
            u32::try_from(tokens.len()).map_err(|_| Ds4Error::Stage("too many tokens".into()))?;
        let mut out = vec![0f32; tokens.len() * HIDDEN];
        self.call("embed", |err, len| {
            // SAFETY: `tokens` holds `n` ints, `out` n rows; `err` has `len`
            // bytes; the session is open.
            unsafe {
                sys::pd4_stage_embed(self.session, tokens.as_ptr(), n, out.as_mut_ptr(), err, len)
            }
        })?;
        Ok(out)
    }

    fn forward(&mut self, pos0: u32, hidden_in: &[f32]) -> Result<Vec<f32>> {
        let info = self.info();
        let rows = info.check_forward(pos0, hidden_in)?;
        let n = u32::try_from(rows).map_err(|_| Ds4Error::Stage("too many rows".into()))?;
        let mut out = vec![0f32; hidden_in.len()];
        self.call("forward", |err, len| {
            // SAFETY: both buffers hold `n` rows; `err` has `len` bytes; the
            // session is open.
            unsafe {
                sys::pd4_stage_forward(
                    self.session,
                    pos0,
                    n,
                    hidden_in.as_ptr(),
                    out.as_mut_ptr(),
                    err,
                    len,
                )
            }
        })?;
        Ok(out)
    }

    fn logits(&mut self, hidden_row: &[f32]) -> Result<Vec<f32>> {
        self.info.check_logits(hidden_row)?;
        let mut out = vec![0f32; self.info.vocab];
        self.call("logits", |err, len| {
            // SAFETY: the row holds `hidden` floats, `out` the vocabulary;
            // `err` has `len` bytes; the session is open.
            unsafe {
                sys::pd4_stage_logits(
                    self.session,
                    hidden_row.as_ptr(),
                    out.as_mut_ptr(),
                    err,
                    len,
                )
            }
        })?;
        Ok(out)
    }

    fn rewind(&mut self, pos: u32) -> Result<()> {
        self.call("rewind", |err, len| {
            // SAFETY: `err` has `len` bytes; the session is open.
            unsafe { sys::pd4_stage_rewind(self.session, pos, err, len) }
        })
    }

    fn reset(&mut self) {
        // SAFETY: the session is open.
        unsafe { sys::pd4_stage_reset(self.session) };
    }
}

impl Drop for Ds4Stage {
    fn drop(&mut self) {
        // SAFETY: both were created by `open_raw` and are freed once, session
        // first.
        unsafe {
            sys::ds4_session_free(self.session);
            sys::ds4_engine_close(self.engine);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ds4::plan::GIB;

    fn memory() -> MemoryPlan {
        MemoryPlan {
            gpu_vram_bytes: 8 * GIB,
            cache_bytes: 4 * GIB,
        }
    }

    #[test]
    fn a_bad_range_is_refused_before_the_file_is_touched() {
        for (lo, hi) in [(5, 4), (0, 64), (70, 80)] {
            let err =
                Ds4Stage::open(Path::new("/nonexistent/ergo.gguf"), lo, hi, memory()).unwrap_err();
            assert!(matches!(err, Ds4Error::Stage(_)), "{lo}..{hi}: {err}");
        }
    }

    #[test]
    fn a_missing_file_is_an_io_error() {
        let err = Ds4Stage::open(Path::new("/nonexistent/ergo.gguf"), 0, 1, memory()).unwrap_err();
        assert!(matches!(err, Ds4Error::Io(_)), "{err}");
    }

    #[test]
    fn a_file_that_is_not_ergo_is_refused() {
        let dir = std::env::temp_dir().join(format!("praecise-ds4-stage-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("junk.gguf");
        std::fs::write(&f, b"nope").unwrap();
        let err = Ds4Stage::open(&f, 0, 1, memory()).unwrap_err();
        assert!(
            matches!(err, Ds4Error::Probe(_) | Ds4Error::Engine(_)),
            "{err}"
        );
    }
}
