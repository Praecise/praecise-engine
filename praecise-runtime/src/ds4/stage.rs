//! Layer-range stages of Ergo: a contiguous range of layers served on its own,
//! so one model can be split across machines (pipeline parallel).
//!
//! A stage takes hidden states, `n_tokens` rows of `hidden` (8192) `f32`s, runs
//! its layers and returns hidden states. The first stage (layer 0) turns token
//! ids into hidden states ([`StageRunner::embed`]); the last (layer 63) turns
//! one hidden row into raw logits ([`StageRunner::logits`]). Hidden states are
//! always `f32`: bf16 transport failed the strict equivalence check against the
//! full model, while `f32` stages are bit-identical to it.
//!
//! [`StageRunner`] is what higher layers drive. [`Ds4Stage`] (feature `ds4`,
//! in [`native`](super::native)) implements it over ds4; [`FakeStage`]
//! implements it deterministically with no model, for tests.
//!
//! [`Ds4Stage`]: super::native::Ds4Stage

use super::{Ds4Error, Result};

/// Hidden size of Ergo: one hidden row is this many `f32`s.
pub const HIDDEN: usize = 8192;
/// Layers of Ergo.
pub const ERGO_LAYERS: u32 = 64;

/// What a stage is and where it stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageInfo {
    /// Layers in the whole model.
    pub n_layer: u32,
    /// First layer of this stage.
    pub lo: u32,
    /// Last layer of this stage (inclusive).
    pub hi: u32,
    /// Floats in one hidden row.
    pub hidden: usize,
    /// Entries of the logits vector.
    pub vocab: usize,
    /// Sliding window of the local-attention layers.
    pub n_swa: u32,
    /// Most rows one [`StageRunner::forward`] call accepts.
    pub max_tokens: u32,
    /// Next position the stage expects: tokens it has consumed so far.
    pub pos: u32,
    /// The stage starts at layer 0, so [`StageRunner::embed`] works.
    pub has_embedding: bool,
    /// The stage ends at the last layer, so [`StageRunner::logits`] works.
    pub has_head: bool,
}

impl StageInfo {
    /// The row count of `hidden`, which must be a whole number of rows.
    fn rows(&self, hidden: &[f32], what: &str) -> Result<usize> {
        if hidden.is_empty() || !hidden.len().is_multiple_of(self.hidden) {
            return Err(Ds4Error::Stage(format!(
                "{what} holds {} floats, not a whole number (at least 1) of rows of {}",
                hidden.len(),
                self.hidden
            )));
        }
        Ok(hidden.len() / self.hidden)
    }

    /// Check the arguments of a forward call; returns the row count.
    ///
    /// # Errors
    /// [`Ds4Error::Stage`] for a partial row, too many rows, or a start
    /// position beyond the stage's own.
    pub fn check_forward(&self, pos0: u32, hidden_in: &[f32]) -> Result<usize> {
        let rows = self.rows(hidden_in, "the input hidden state")?;
        if rows > self.max_tokens as usize {
            return Err(Ds4Error::Stage(format!(
                "{rows} rows exceed the {} a call accepts; send the chunk in pieces",
                self.max_tokens
            )));
        }
        if pos0 > self.pos {
            return Err(Ds4Error::Stage(format!(
                "cannot start at position {pos0}: the stage is at {} (positions are absolute and contiguous)",
                self.pos
            )));
        }
        Ok(rows)
    }

    /// Check the arguments of a logits call.
    ///
    /// # Errors
    /// [`Ds4Error::Stage`] when the stage has no head or the row is not one row.
    pub fn check_logits(&self, hidden_row: &[f32]) -> Result<()> {
        if !self.has_head {
            return Err(Ds4Error::Stage(format!(
                "layers {}..={} have no output head (the range must end at layer {})",
                self.lo,
                self.hi,
                self.n_layer - 1
            )));
        }
        if hidden_row.len() != self.hidden {
            return Err(Ds4Error::Stage(format!(
                "logits take one row of {} floats, got {}",
                self.hidden,
                hidden_row.len()
            )));
        }
        Ok(())
    }

    /// Check the arguments of an embed call.
    ///
    /// # Errors
    /// [`Ds4Error::Stage`] when the stage has no embedding or no token is given.
    pub fn check_embed(&self, tokens: &[i32]) -> Result<()> {
        if !self.has_embedding {
            return Err(Ds4Error::Stage(format!(
                "layers {}..={} have no token embedding (the range must start at layer 0)",
                self.lo, self.hi
            )));
        }
        if tokens.is_empty() {
            return Err(Ds4Error::Stage("embed needs at least one token".into()));
        }
        Ok(())
    }
}

/// Check a layer range against a model of `n_layer` layers.
///
/// # Errors
/// [`Ds4Error::Stage`] when `lo > hi` or `hi` is past the last layer.
pub fn validate_range(lo: u32, hi: u32, n_layer: u32) -> Result<()> {
    if lo > hi {
        return Err(Ds4Error::Stage(format!(
            "layer range {lo}..={hi} is empty (lo > hi)"
        )));
    }
    if hi >= n_layer {
        return Err(Ds4Error::Stage(format!(
            "layer range {lo}..={hi} is past the last layer ({}) of the model",
            n_layer - 1
        )));
    }
    Ok(())
}

/// Turn a failure message of the stage API into a [`Ds4Error`].
#[must_use]
pub fn stage_error(op: &str, message: &str) -> Ds4Error {
    let message = message.trim();
    if message.is_empty() {
        Ds4Error::Engine(format!("stage {op} failed"))
    } else {
        Ds4Error::Engine(format!("stage {op}: {message}"))
    }
}

/// A stage of the model, driven by hidden states. See the module docs.
pub trait StageRunner {
    /// What the stage is and its current position.
    fn info(&self) -> StageInfo;
    /// Token ids to hidden rows (`tokens.len() * hidden` floats). First stage
    /// only.
    ///
    /// # Errors
    /// When the stage has no embedding, a token id is out of range, or ds4 fails.
    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>>;
    /// Run the stage's layers on `hidden_in` (whole rows) starting at absolute
    /// position `pos0`. A `pos0` below the stage position first rewinds to it.
    /// Returns the same number of rows.
    ///
    /// # Errors
    /// On bad arguments (see [`StageInfo::check_forward`]) or a ds4 failure,
    /// after which the stage needs [`StageRunner::reset`].
    fn forward(&mut self, pos0: u32, hidden_in: &[f32]) -> Result<Vec<f32>>;
    /// Raw logits (`vocab` floats) of one hidden row. Last stage only.
    ///
    /// # Errors
    /// When the stage has no head or the row is not one row.
    fn logits(&mut self, hidden_row: &[f32]) -> Result<Vec<f32>>;
    /// Move the position back to `pos`. Exact only within `max_tokens`
    /// positions of the current one on stages with local-attention layers;
    /// farther, the caller resets and replays.
    ///
    /// # Errors
    /// When `pos` is ahead of the stage or the rewind is too far.
    fn rewind(&mut self, pos: u32) -> Result<()>;
    /// Forget all positions and clear a failed state.
    fn reset(&mut self);
}

/// A deterministic stand-in for a stage: every layer is a fixed arithmetic
/// map of the hidden row, so any chain of fake stages covering layers `0..n`
/// returns, bit for bit, what one fake over all of them returns.
#[derive(Debug, Clone)]
pub struct FakeStage {
    info: StageInfo,
    failed: bool,
}

impl FakeStage {
    /// A fake of layers `lo..=hi` of a model of [`ERGO_LAYERS`] layers with
    /// 16-float rows, 32 logits and at most 8 rows per call.
    ///
    /// # Errors
    /// [`Ds4Error::Stage`] for a bad range.
    pub fn new(lo: u32, hi: u32) -> Result<Self> {
        Self::with_shape(lo, hi, ERGO_LAYERS, 16, 32, 8)
    }

    /// A fake with the given model shape.
    ///
    /// # Errors
    /// [`Ds4Error::Stage`] for a bad range or an empty shape.
    pub fn with_shape(
        lo: u32,
        hi: u32,
        n_layer: u32,
        hidden: usize,
        vocab: usize,
        max_tokens: u32,
    ) -> Result<Self> {
        validate_range(lo, hi, n_layer)?;
        if hidden == 0 || vocab == 0 || max_tokens == 0 {
            return Err(Ds4Error::Stage(
                "a fake stage needs a non-empty shape".into(),
            ));
        }
        Ok(Self {
            info: StageInfo {
                n_layer,
                lo,
                hi,
                hidden,
                vocab,
                n_swa: 128,
                max_tokens,
                pos: 0,
                has_embedding: lo == 0,
                has_head: hi == n_layer - 1,
            },
            failed: false,
        })
    }

    /// Make the next [`StageRunner::forward`] fail, as a ds4 failure does:
    /// the stage then refuses work until [`StageRunner::reset`].
    pub fn fail_next_forward(&mut self) {
        self.failed = true;
    }

    #[allow(clippy::cast_precision_loss)]
    fn layer(l: u32, pos: u32, col: usize, h: f32) -> f32 {
        let k = (l as usize * 131 + col * 7 + pos as usize * 3) % 29;
        h * 0.5 + k as f32 * 0.0625
    }
}

impl StageRunner for FakeStage {
    fn info(&self) -> StageInfo {
        self.info.clone()
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        self.info.check_embed(tokens)?;
        let mut out = Vec::with_capacity(tokens.len() * self.info.hidden);
        for &t in tokens {
            if t < 0 || t as usize >= self.info.vocab {
                return Err(Ds4Error::Engine(format!(
                    "stage embed: token id {t} is outside the vocabulary of {}",
                    self.info.vocab
                )));
            }
            for col in 0..self.info.hidden {
                out.push(((t as usize * 13 + col * 5) % 31) as f32 * 0.125);
            }
        }
        Ok(out)
    }

    fn forward(&mut self, pos0: u32, hidden_in: &[f32]) -> Result<Vec<f32>> {
        if self.failed {
            return Err(stage_error("forward", "stage failed earlier; call reset"));
        }
        let rows = self.info.check_forward(pos0, hidden_in)?;
        if pos0 < self.info.pos {
            self.rewind(pos0)?;
        }
        let mut out = hidden_in.to_vec();
        for (r, row) in out.chunks_mut(self.info.hidden).enumerate() {
            let pos = pos0 + u32::try_from(r).unwrap_or(u32::MAX);
            for l in self.info.lo..=self.info.hi {
                for (col, h) in row.iter_mut().enumerate() {
                    *h = Self::layer(l, pos, col, *h);
                }
            }
        }
        self.info.pos = pos0 + u32::try_from(rows).unwrap_or(u32::MAX);
        Ok(out)
    }

    #[allow(clippy::cast_precision_loss)]
    fn logits(&mut self, hidden_row: &[f32]) -> Result<Vec<f32>> {
        self.info.check_logits(hidden_row)?;
        Ok((0..self.info.vocab)
            .map(|v| {
                hidden_row
                    .iter()
                    .enumerate()
                    .map(|(c, x)| x * ((v + c) % 7) as f32)
                    .sum()
            })
            .collect())
    }

    fn rewind(&mut self, pos: u32) -> Result<()> {
        if pos > self.info.pos {
            return Err(stage_error("rewind", "cannot rewind forward"));
        }
        if self.info.pos - pos > self.info.max_tokens && self.info.n_swa > 0 {
            return Err(stage_error(
                "rewind",
                "rewind exceeds the sliding-window ring; reset and replay the prefix",
            ));
        }
        self.info.pos = pos;
        Ok(())
    }

    fn reset(&mut self) {
        self.info.pos = 0;
        self.failed = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain(ranges: &[(u32, u32)], tokens: &[i32]) -> (Vec<f32>, Vec<f32>) {
        let mut stages: Vec<FakeStage> = ranges
            .iter()
            .map(|&(lo, hi)| FakeStage::new(lo, hi).unwrap())
            .collect();
        let mut h = stages[0].embed(tokens).unwrap();
        for s in &mut stages {
            h = s.forward(0, &h).unwrap();
        }
        let row = h[h.len() - stages[0].info().hidden..].to_vec();
        let logits = stages.last_mut().unwrap().logits(&row).unwrap();
        (h, logits)
    }

    #[test]
    fn three_chained_stages_equal_one_over_all_layers() {
        let tokens = [3, 1, 4, 1, 5];
        let whole = chain(&[(0, 63)], &tokens);
        let split = chain(&[(0, 20), (21, 41), (42, 63)], &tokens);
        assert_eq!(whole.0.len(), tokens.len() * 16);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&whole.0), bits(&split.0));
        assert_eq!(bits(&whole.1), bits(&split.1));
        assert!(whole.0.iter().any(|x| *x != 0.0));
        // and the stages are not all the same map
        let mut short = FakeStage::new(0, 62).unwrap();
        let h = short.embed(&tokens).unwrap();
        assert_ne!(bits(&whole.0), bits(&short.forward(0, &h).unwrap()));
    }

    #[test]
    fn chunked_prefill_equals_one_call() {
        let tokens: Vec<i32> = (0..8).collect();
        let mut one = FakeStage::new(0, 63).unwrap();
        let h = one.embed(&tokens).unwrap();
        let all = one.forward(0, &h).unwrap();
        let mut two = FakeStage::new(0, 63).unwrap();
        let mut got = two.forward(0, &h[..3 * 16]).unwrap();
        got.extend(two.forward(3, &h[3 * 16..]).unwrap());
        assert_eq!(all, got);
        assert_eq!(two.info().pos, 8);
    }

    #[test]
    fn range_validation() {
        assert!(validate_range(0, 63, 64).is_ok());
        assert!(validate_range(10, 10, 64).is_ok());
        for (lo, hi) in [(5, 4), (0, 64), (64, 64)] {
            let e = validate_range(lo, hi, 64).unwrap_err();
            assert!(matches!(e, Ds4Error::Stage(_)), "{lo}..{hi}: {e}");
        }
        assert!(FakeStage::new(30, 10).is_err());
        assert!(FakeStage::new(0, 64).is_err());
        let f = FakeStage::new(0, 0).unwrap();
        assert!(f.info().has_embedding && !f.info().has_head);
        let l = FakeStage::new(63, 63).unwrap();
        assert!(!l.info().has_embedding && l.info().has_head);
    }

    #[test]
    fn argument_errors_are_stage_errors() {
        let mut mid = FakeStage::new(10, 11).unwrap();
        let row = vec![0.0; 16];
        assert!(matches!(mid.embed(&[1]), Err(Ds4Error::Stage(_))));
        assert!(matches!(mid.logits(&row), Err(Ds4Error::Stage(_))));
        assert!(matches!(mid.forward(0, &[]), Err(Ds4Error::Stage(_))));
        assert!(matches!(
            mid.forward(0, &row[..15]),
            Err(Ds4Error::Stage(_))
        ));
        assert!(matches!(
            mid.forward(0, &vec![0.0; 16 * 9]),
            Err(Ds4Error::Stage(_))
        ));
        // a gap before the first position
        assert!(matches!(mid.forward(1, &row), Err(Ds4Error::Stage(_))));
        let mut first = FakeStage::new(0, 1).unwrap();
        assert!(first.embed(&[]).is_err());
        assert!(matches!(first.embed(&[32]), Err(Ds4Error::Engine(_))));
        assert!(matches!(first.embed(&[-1]), Err(Ds4Error::Engine(_))));
        let mut last = FakeStage::new(62, 63).unwrap();
        assert!(last.logits(&row[..8]).is_err());
        assert_eq!(last.logits(&row).unwrap().len(), 32);
    }

    #[test]
    fn rewind_reset_and_failed_state() {
        let mut s = FakeStage::new(0, 3).unwrap();
        let h = s.embed(&[1, 2, 3, 4]).unwrap();
        let a = s.forward(0, &h).unwrap();
        // a forward below the position rewinds first and gives the same rows
        assert_eq!(s.forward(2, &h[2 * 16..]).unwrap(), a[2 * 16..]);
        assert_eq!(s.info().pos, 4);
        s.rewind(1).unwrap();
        assert_eq!(s.info().pos, 1);
        assert!(s.rewind(2).is_err());
        s.fail_next_forward();
        let e = s.forward(1, &h[16..32]).unwrap_err().to_string();
        assert!(e.contains("call reset"), "{e}");
        s.reset();
        assert_eq!(s.info().pos, 0);
        assert!(s.forward(0, &h[..16]).is_ok());
        // a rewind beyond the ring is refused
        let big = vec![0.0; 16 * 8];
        s.forward(1, &big).unwrap();
        s.forward(9, &big).unwrap();
        assert!(
            s.rewind(0)
                .unwrap_err()
                .to_string()
                .contains("sliding-window")
        );
    }

    #[test]
    fn ds4_messages_become_engine_errors() {
        let e = stage_error("forward", " Ergo SSD read failed\n");
        assert!(matches!(e, Ds4Error::Engine(_)));
        assert_eq!(e.to_string(), "ds4: stage forward: Ergo SSD read failed");
        assert_eq!(
            stage_error("embed", "").to_string(),
            "ds4: stage embed failed"
        );
    }
}
