//! What a set of typed questions would cost on this machine now.
//!
//! A caller that has several questions about one state can run them more than
//! one way: each in its own request, together with the state saved once and
//! restored per question, or together with the state kept in the sequence.
//! Which is cheapest depends on the machine and on what it is doing at that
//! moment. [`quote`] prices the ways this engine offers from the scheduler's
//! own cost model and queue, and the caller picks.
//!
//! A quote is an estimate with a short life. It names the state version it was
//! made for and when it expires; [`Quote::is_stale`] says when to ask again.
//! Nothing is reserved by asking.
//!
//! The request carries an identifier for the evidence and token counts, never
//! the text: what is scheduled must not need to know what is asked.

use serde::{Deserialize, Serialize};

use crate::admission::{Class, Decision, Scheduler, Shape};
use crate::prefix_store::RestoreRates;

/// A way to run the questions of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Path {
    /// Every question in its own request: the state is processed once per
    /// question.
    Separate,
    /// One request; the state is processed once, saved, and restored for each
    /// question.
    Grouped,
    /// One request; the state is processed once and stays in the sequence,
    /// and only each question's own tokens are dropped between questions.
    GroupedInPlace,
}

impl Path {
    /// Every path, cheapest to offer first.
    pub const ALL: [Self; 3] = [Self::Separate, Self::Grouped, Self::GroupedInPlace];
}

/// What is asked to be priced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanRequest {
    /// The caller's identifier for the evidence the questions are about,
    /// scoped to its tenant. An identifier, not the text: letters, digits and
    /// `._:-`, at most 128 bytes.
    pub evidence: String,
    /// The version of that evidence the questions were prepared against.
    pub state_version: u64,
    /// Tokens of the shared state.
    pub state_tokens: u64,
    /// Tokens of each question's own part, one entry per question.
    pub question_tokens: Vec<u64>,
    /// The paths the caller would accept. Empty means any.
    #[serde(default)]
    pub paths: Vec<Path>,
    /// How long the caller can wait for all the answers, from now.
    #[serde(default)]
    pub deadline_ms: Option<u64>,
    /// Throughput work, which may wait longer in the queue.
    #[serde(default)]
    pub batch: bool,
}

/// What this engine can do for the request, as its host knows it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Offers {
    /// The backend can save and restore a sequence's state.
    pub save_restore: bool,
    /// The backend can drop a sequence's tail where it lies.
    pub in_place: bool,
    /// Bytes of state one prompt token takes for the loaded model.
    pub state_bytes_per_token: u64,
    /// Measured restore rates, to price the copy of [`Path::Grouped`].
    pub restore: Option<RestoreRates>,
}

/// One way to run the request, priced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PathQuote {
    /// The path.
    pub path: Path,
    /// Tokens the model would process.
    pub input_tokens: u64,
    /// Time to run it once started, at the measured prefill rate.
    pub runtime_ms: u64,
    /// Memory it holds while it runs: the sequence, and the saved state where
    /// one is kept.
    pub memory_bytes: u64,
    /// True when the path copies state and no restore rate was given, so the
    /// copy is not in `runtime_ms`.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub copy_unpriced: bool,
    /// Whether queue and runtime together are within the deadline; absent
    /// when the request named none.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub meets_deadline: Option<bool>,
}

/// The answer to a [`PlanRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quote {
    /// The evidence identifier of the request.
    pub evidence: String,
    /// The state version of the request.
    pub state_version: u64,
    /// When the quote was made, in the caller's clock (`now_ms`).
    pub issued_ms: u64,
    /// When it stops being worth trusting.
    pub expires_ms: u64,
    /// How long the request would wait for a slot.
    pub queue_ms: u64,
    /// Set when the request would be refused now: come back after this long.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub retry_after_ms: Option<u64>,
    /// What the rates rest on, as the cost model counts it: 0 is its built-in
    /// prior with nothing known about this machine, 1 is rates an operator
    /// configured, and more is requests completed here.
    pub samples: u32,
    /// The offered paths, cheapest runtime first.
    pub paths: Vec<PathQuote>,
}

impl Quote {
    /// Whether to ask again: the quote has expired, or the evidence has moved
    /// on from the version it was made for.
    #[must_use]
    pub const fn is_stale(&self, now_ms: u64, state_version: u64) -> bool {
        now_ms >= self.expires_ms || state_version != self.state_version
    }

    /// The cheapest path that meets the deadline, or the cheapest of all when
    /// the request named none. `None` when the request would be refused or
    /// nothing meets the deadline.
    #[must_use]
    pub fn best(&self) -> Option<&PathQuote> {
        if self.retry_after_ms.is_some() {
            return None;
        }
        self.paths.iter().find(|p| p.meets_deadline != Some(false))
    }
}

/// A request that cannot be priced.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuoteError {
    /// The evidence identifier is empty, too long, or is not an identifier.
    #[error("evidence must be an identifier of letters, digits and ._:- (1 to 128 bytes)")]
    Evidence,
    /// No question was given.
    #[error("a plan needs at least one question")]
    NoQuestions,
    /// None of the paths the caller accepts is offered by this engine.
    #[error("none of the accepted paths is offered here")]
    NoPath,
}

fn is_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

/// Price `request` against `scheduler` as it stands at `now_ms`. The quote
/// lasts `ttl_ms`. Nothing is reserved and the scheduler is not changed.
///
/// # Errors
/// [`QuoteError`] when the request is not one this can price.
pub fn quote(
    scheduler: &Scheduler,
    offers: &Offers,
    request: &PlanRequest,
    now_ms: u64,
    ttl_ms: u64,
) -> Result<Quote, QuoteError> {
    if !is_identifier(&request.evidence) {
        return Err(QuoteError::Evidence);
    }
    if request.question_tokens.is_empty() {
        return Err(QuoteError::NoQuestions);
    }
    let offered = |p: Path| match p {
        Path::Separate => true,
        Path::Grouped => offers.save_restore,
        Path::GroupedInPlace => offers.in_place,
    };
    let accepted = |p: Path| request.paths.is_empty() || request.paths.contains(&p);
    let state = request.state_tokens;
    let n = request.question_tokens.len() as u64;
    let own: u64 = request
        .question_tokens
        .iter()
        .fold(0u64, |a, &b| a.saturating_add(b));
    let widest = request.question_tokens.iter().copied().max().unwrap_or(0);
    let per_token = offers.state_bytes_per_token;
    let cost = scheduler.cost();
    let conc = scheduler.running().max(1);

    let mut paths: Vec<PathQuote> = Vec::new();
    for path in Path::ALL {
        if !offered(path) || !accepted(path) {
            continue;
        }
        let input_tokens = match path {
            Path::Separate => state.saturating_mul(n).saturating_add(own),
            Path::Grouped | Path::GroupedInPlace => state.saturating_add(own),
        };
        let mut runtime_ms = cost.predict(Shape::new(input_tokens, 0), conc).prefill_ms;
        let mut copy_unpriced = false;
        let sequence = state.saturating_add(widest).saturating_mul(per_token);
        let memory_bytes = match path {
            Path::Grouped => sequence.saturating_add(state.saturating_mul(per_token)),
            Path::Separate | Path::GroupedInPlace => sequence,
        };
        if path == Path::Grouped && state > 0 {
            match offers.restore {
                Some(r) if r.restore_bytes_per_s.is_finite() && r.restore_bytes_per_s > 0.0 => {
                    let bytes = state.saturating_mul(per_token) as f64;
                    let each_ms = bytes / r.restore_bytes_per_s * 1_000.0;
                    runtime_ms = runtime_ms.saturating_add((each_ms * n as f64).ceil() as u64);
                }
                _ => copy_unpriced = true,
            }
        }
        paths.push(PathQuote {
            path,
            input_tokens,
            runtime_ms,
            memory_bytes,
            copy_unpriced,
            meets_deadline: None,
        });
    }
    if paths.is_empty() {
        return Err(QuoteError::NoPath);
    }
    paths.sort_by_key(|p| (p.runtime_ms, p.memory_bytes));

    let class = if request.batch {
        Class::Batch
    } else {
        Class::Interactive
    };
    let (queue_ms, retry_after_ms) =
        match scheduler.decide(class, Shape::new(paths[0].input_tokens, 0), now_ms) {
            Decision::Admit => (0, None),
            Decision::Wait { eta, .. } => {
                (u64::try_from(eta.as_millis()).unwrap_or(u64::MAX), None)
            }
            Decision::Refuse(r) => (r.retry_after_ms(), Some(r.retry_after_ms())),
        };
    if let Some(deadline) = request.deadline_ms {
        for p in &mut paths {
            p.meets_deadline =
                Some(retry_after_ms.is_none() && queue_ms.saturating_add(p.runtime_ms) <= deadline);
        }
    }
    Ok(Quote {
        evidence: request.evidence.clone(),
        state_version: request.state_version,
        issued_ms: now_ms,
        expires_ms: now_ms.saturating_add(ttl_ms),
        queue_ms,
        retry_after_ms,
        samples: cost.samples(),
        paths,
    })
}

/// Work that would have to leave memory to make room for something else.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Displaced {
    /// Prompt tokens its state covers.
    pub tokens: u64,
    /// Bytes of its state, if it was saved and could be restored.
    pub saved_bytes: Option<u64>,
    /// How likely it is to be needed again, 0 to 1.
    pub returns: f64,
}

/// The time expected to be lost bringing displaced work back: for each, the
/// cheaper of processing its tokens again and restoring its saved state,
/// weighted by how likely it is to return. Fitting in memory is not the whole
/// price of a placement; this is the rest of it.
#[must_use]
pub fn displacement_ms(
    displaced: &[Displaced],
    prefill_tokens_per_s: f64,
    restore: Option<&RestoreRates>,
) -> u64 {
    if !(prefill_tokens_per_s.is_finite() && prefill_tokens_per_s > 0.0) {
        return 0;
    }
    let mut total = 0.0;
    for d in displaced {
        let p = if d.returns.is_finite() {
            d.returns.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let recompute = d.tokens as f64 / prefill_tokens_per_s;
        let back = match (d.saved_bytes, restore) {
            (Some(bytes), Some(r))
                if r.restore_bytes_per_s.is_finite() && r.restore_bytes_per_s > 0.0 =>
            {
                recompute.min(bytes as f64 / r.restore_bytes_per_s)
            }
            _ => recompute,
        };
        total += p * back;
    }
    (total * 1_000.0).ceil() as u64
}

/// Whether making room is worth it: the time the new work saves is more than
/// the time expected to be lost bringing the displaced work back.
#[must_use]
pub fn worth_displacing(
    saving_ms: u64,
    displaced: &[Displaced],
    prefill_tokens_per_s: f64,
    restore: Option<&RestoreRates>,
) -> bool {
    saving_ms > displacement_ms(displaced, prefill_tokens_per_s, restore)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::{CostModel, Policy};

    fn sched(slots: u32) -> Scheduler {
        // 1,000 prompt tokens a second.
        Scheduler::new(slots, Policy::default()).with_cost(CostModel::from_rates(1_000, 50))
    }

    fn offers() -> Offers {
        Offers {
            save_restore: true,
            in_place: true,
            state_bytes_per_token: 100_000,
            restore: Some(RestoreRates {
                restore_bytes_per_s: 1e9,
                prefill_tokens_per_s: 1_000.0,
                safety_margin: 1.0,
            }),
        }
    }

    fn plan() -> PlanRequest {
        PlanRequest {
            evidence: "tenant-a:msg-42".into(),
            state_version: 3,
            state_tokens: 2_000,
            question_tokens: vec![100, 100, 100, 100, 100],
            paths: Vec::new(),
            deadline_ms: None,
            batch: false,
        }
    }

    fn of(q: &Quote, path: Path) -> &PathQuote {
        q.paths.iter().find(|p| p.path == path).unwrap()
    }

    #[test]
    fn each_path_is_priced_from_the_tokens_it_processes() {
        let q = quote(&sched(1), &offers(), &plan(), 10_000, 500).unwrap();
        assert_eq!(of(&q, Path::Separate).input_tokens, 5 * 2_100);
        assert_eq!(of(&q, Path::Grouped).input_tokens, 2_500);
        assert_eq!(of(&q, Path::GroupedInPlace).input_tokens, 2_500);
        // 1,000 tokens a second
        assert_eq!(of(&q, Path::Separate).runtime_ms, 10_500);
        assert_eq!(of(&q, Path::GroupedInPlace).runtime_ms, 2_500);
        // the copy: 200 MB at 1 GB/s is 200 ms, five times
        assert_eq!(of(&q, Path::Grouped).runtime_ms, 2_500 + 5 * 200);
        // the saved state is held beside the sequence
        assert_eq!(of(&q, Path::GroupedInPlace).memory_bytes, 2_100 * 100_000);
        assert_eq!(
            of(&q, Path::Grouped).memory_bytes,
            2_100 * 100_000 + 2_000 * 100_000
        );
        // cheapest first, and that is the one picked
        assert_eq!(q.paths[0].path, Path::GroupedInPlace);
        assert_eq!(q.best().unwrap().path, Path::GroupedInPlace);
        assert_eq!((q.queue_ms, q.retry_after_ms, q.samples), (0, None, 1));
    }

    #[test]
    fn only_what_is_offered_and_accepted_is_quoted() {
        let cannot = Offers {
            in_place: false,
            restore: None,
            ..offers()
        };
        let q = quote(&sched(1), &cannot, &plan(), 0, 500).unwrap();
        assert!(q.paths.iter().all(|p| p.path != Path::GroupedInPlace));
        assert!(
            of(&q, Path::Grouped).copy_unpriced,
            "no restore rate: the copy is not in the price, and it says so"
        );

        let only = PlanRequest {
            paths: vec![Path::GroupedInPlace],
            ..plan()
        };
        assert_eq!(
            quote(&sched(1), &cannot, &only, 0, 500),
            Err(QuoteError::NoPath)
        );
        let q = quote(&sched(1), &offers(), &only, 0, 500).unwrap();
        assert_eq!(q.paths.len(), 1);
    }

    #[test]
    fn a_busy_machine_quotes_its_queue_and_the_deadline_is_checked_against_both() {
        let mut busy = sched(1);
        busy.start(Shape::new(4_000, 0), 0);
        let asked = PlanRequest {
            deadline_ms: Some(3_000),
            ..plan()
        };
        let q = quote(&busy, &offers(), &asked, 0, 500).unwrap();
        assert!(q.queue_ms > 0);
        assert_eq!(
            of(&q, Path::GroupedInPlace).meets_deadline,
            Some(q.queue_ms + 2_500 <= 3_000)
        );
        assert_eq!(of(&q, Path::Separate).meets_deadline, Some(false));

        let idle = quote(&sched(1), &offers(), &asked, 0, 500).unwrap();
        assert_eq!(of(&idle, Path::GroupedInPlace).meets_deadline, Some(true));
        assert_eq!(of(&idle, Path::Grouped).meets_deadline, Some(false));
        assert_eq!(idle.best().unwrap().path, Path::GroupedInPlace);
    }

    #[test]
    fn a_quote_goes_stale_with_time_and_with_the_evidence() {
        let q = quote(&sched(1), &offers(), &plan(), 1_000, 500).unwrap();
        assert!(!q.is_stale(1_499, 3));
        assert!(q.is_stale(1_500, 3));
        assert!(q.is_stale(1_000, 4));
    }

    #[test]
    fn text_is_refused_where_an_identifier_belongs() {
        let text = PlanRequest {
            evidence: "The parcel arrived broken".into(),
            ..plan()
        };
        assert_eq!(
            quote(&sched(1), &offers(), &text, 0, 500),
            Err(QuoteError::Evidence)
        );
        let none = PlanRequest {
            question_tokens: Vec::new(),
            ..plan()
        };
        assert_eq!(
            quote(&sched(1), &offers(), &none, 0, 500),
            Err(QuoteError::NoQuestions)
        );
    }

    #[test]
    fn the_wire_shape_is_plain_and_leaves_out_what_is_absent() {
        let q = quote(&sched(1), &offers(), &plan(), 0, 500).unwrap();
        let v = serde_json::to_value(&q).unwrap();
        assert_eq!(v["paths"][0]["path"], "grouped_in_place");
        assert!(v.get("retry_after_ms").is_none());
        assert!(v["paths"][0].get("meets_deadline").is_none());
        assert_eq!(serde_json::from_value::<Quote>(v).unwrap(), q);
        let asked: PlanRequest = serde_json::from_str(
            r#"{"evidence":"e-1","state_version":1,"state_tokens":10,"question_tokens":[3]}"#,
        )
        .unwrap();
        assert!(asked.paths.is_empty() && asked.deadline_ms.is_none() && !asked.batch);
    }

    #[test]
    fn displaced_work_is_priced_at_the_cheaper_way_back() {
        let restore = RestoreRates {
            restore_bytes_per_s: 1e9,
            prefill_tokens_per_s: 1_000.0,
            safety_margin: 1.0,
        };
        // 4,000 tokens: 4 s to process again, or 0.5 s to restore 500 MB.
        let saved = Displaced {
            tokens: 4_000,
            saved_bytes: Some(500_000_000),
            returns: 1.0,
        };
        assert_eq!(displacement_ms(&[saved], 1_000.0, Some(&restore)), 500);
        // not saved: it has to be processed again
        let unsaved = Displaced {
            saved_bytes: None,
            ..saved
        };
        assert_eq!(displacement_ms(&[unsaved], 1_000.0, Some(&restore)), 4_000);
        // half as likely to return, half the price
        assert_eq!(
            displacement_ms(
                &[Displaced {
                    returns: 0.5,
                    ..unsaved
                }],
                1_000.0,
                None
            ),
            2_000
        );
        assert!(worth_displacing(4_001, &[unsaved], 1_000.0, None));
        assert!(!worth_displacing(4_000, &[unsaved], 1_000.0, None));
        assert_eq!(displacement_ms(&[unsaved], 0.0, None), 0);
    }
}
