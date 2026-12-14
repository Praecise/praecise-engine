//! Typed decisions from any instruct model.
//!
//! A decision is a shared `state` text and a batch of typed questions
//! (`choice`, `score`, `noul`); the answer to each is a probability for every
//! option and the most probable one. No text is generated and nothing is
//! parsed: the options are listed in the prompt under single-token labels
//! (`A`, `B`, ...), the prompt is run to the position where the reply would
//! start, and the logits of the label tokens at that position are read in the
//! same forward pass. A softmax over those logits (at an optional temperature)
//! is the option distribution.
//!
//! The request and response types follow the shape of the System One API of
//! Jev (`POST /v1/systemone`: `model`, `state`, `questions`; answers keyed by
//! question id), see <https://docs.typesafe.ai>. This module is a library
//! only: a node or harness puts it behind whatever transport it uses.
//! [`crate::decision`] is the other way to answer the same questions, with a
//! dedicated decision model (bundled llama.cpp only); both share the types in
//! [`crate::decision_types`].
//!
//! # Position bias and rotation
//!
//! A language model prefers some letters regardless of what they name. Every
//! question is therefore asked under several option orders (a cyclic rotation
//! set by default, see [`OrderPolicy`]) and the per-order log-probabilities are
//! averaged and renormalized (the normalized geometric mean, as AnyJev does). With as many rotations as options every option sits at every
//! position once.
//!
//! # Shared state
//!
//! The prompts of all questions and orders of one request start with the same
//! system text and state. The longest common token prefix is prefilled once
//! (through the persistent prefix store when one is given, otherwise through
//! the backend's own save and restore) and every question and order then
//! prefills only its own suffix. A backend with no save and restore prefills
//! each prompt whole: the answers are the same, only slower.
//!
//! # Determinism and the digest
//!
//! For a given backend that returns the same logits for the same tokens, the
//! answer is a pure function of the request and the [`DecideConfig`]: the
//! option orders come from the config (the `seed` only picks where the cyclic
//! rotations start), nothing is sampled. [`DecideConfig::digest_decimals`]
//! rounds the probabilities before they are hashed so that float noise below
//! that precision does not change a digest. The `decision_digest` of an answer
//! is a domain-separated SHA-256, see [`decision_digest`], built the way the
//! stage attestation records are (`crate::attestation`), so that a decision
//! can be named in a receipt. A backend that does not know the identity of its
//! weights ([`ModelBackend::model_digest`]) cannot produce a digest.
//!
//! What this module does not know is how accurate the answers are on a real
//! model. That is not measured; see `docs/decide.md`.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::attestation::Digest32;
use crate::decide_calibration::{SubsetEnsemble, should_abstain, subset_orders, top_probability};
use crate::decision_types::{
    Answer, DecisionOption, MAX_QUESTIONS, Question, QuestionKind, answer_from_probabilities,
};
use crate::model_backend::{ModelBackend, Prefill, PrefixError, SeqId};
use crate::prefix_cache::Namespace;
use crate::prefix_store::{PrefixStore, prefill_cached};

const DECISION_DOMAIN: &[u8] = b"praecise/decide/decision/v1";
const STATE_DOMAIN: &[u8] = b"praecise/decide/state/v1";

/// Most options one question may have: one letter label each.
pub const MAX_LABELS: usize = 26;

/// The sequence the readout uses.
const SEQ: SeqId = 0;

/// The system text of the readout prompt.
pub const SYSTEM_PROMPT: &str = "You answer multiple-choice questions about the text you are given. Reply with the letter of the best option and nothing else.";

// ---------------------------------------------------------------------------
// Wire types

/// One question of a request, as the System One API writes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum QuestionSpec {
    /// One option out of several: `criteria` maps each option's key to its
    /// description. A JSON object has no order, so options are taken in key
    /// order; build the [`Question`] directly to choose one.
    Choice {
        /// The question: text, or any JSON value.
        instructions: Value,
        /// Option key to description.
        criteria: BTreeMap<String, Value>,
    },
    /// An ordered scale: `criteria` describes the levels from low to high (2
    /// to 10 of them); the answer keys are `"0"`, `"1"`, ...
    Score {
        /// The question: text, or any JSON value.
        instructions: Value,
        /// One description per level, lowest first.
        criteria: Vec<Value>,
    },
    /// Yes or no; the answer is the probability of yes.
    Noul {
        /// The question or statement: text, or any JSON value.
        instructions: Value,
        /// Optional descriptions of the `true` and `false` answers.
        #[serde(default)]
        criteria: BTreeMap<String, Value>,
    },
    /// Bounding boxes in images. Part of the System One API, not served here:
    /// a request that carries one is refused by name.
    #[serde(rename = "box")]
    Region {
        /// Whatever the request wrote.
        #[serde(flatten)]
        fields: Map<String, Value>,
    },
}

impl QuestionSpec {
    /// The engine's own form of the question, checked against its limits.
    ///
    /// # Errors
    /// [`RequestError::UnsupportedType`] for a box; [`RequestError::Malformed`]
    /// for a question whose options do not fit its kind;
    /// [`RequestError::TooManyOptions`] above [`MAX_LABELS`].
    pub fn to_question(&self, id: &str) -> Result<Question, RequestError> {
        let question = match self {
            Self::Choice { instructions, criteria } => Question::choice(
                id,
                instructions.clone(),
                criteria
                    .iter()
                    .map(|(k, d)| DecisionOption { key: k.clone(), description: d.clone() })
                    .collect(),
            ),
            Self::Score { instructions, criteria } => Question::score(id, instructions.clone(), criteria.clone()),
            Self::Noul { instructions, criteria } => {
                let d = |k: &str| criteria.get(k).cloned().unwrap_or(Value::Null);
                Question::noul(id, instructions.clone(), d("false"), d("true"))
            }
            Self::Region { .. } => {
                return Err(RequestError::UnsupportedType { id: id.into(), kind: "box".into() });
            }
        };
        question
            .validate()
            .map_err(|e| RequestError::Malformed { id: id.into(), reason: e.to_string() })?;
        if question.options.len() > MAX_LABELS {
            return Err(RequestError::TooManyOptions { id: id.into(), got: question.options.len(), max: MAX_LABELS });
        }
        Ok(question)
    }
}

/// A decision request: the System One shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecideRequest {
    /// The model the caller names; echoed in the response. The backend that
    /// runs the request is the caller's choice, not read from here.
    #[serde(default)]
    pub model: String,
    /// What the questions are about: text, or any JSON value (written as
    /// compact JSON).
    pub state: Value,
    /// The questions, by the id the answers are returned under.
    pub questions: BTreeMap<String, QuestionSpec>,
}

impl DecideRequest {
    /// Parse a request from JSON. A question of an unknown type, a box, or a
    /// question with no type is refused with a typed error rather than a
    /// parser message.
    ///
    /// # Errors
    /// [`RequestError::Json`], [`RequestError::UnknownType`],
    /// [`RequestError::UnsupportedType`], [`RequestError::MissingField`] or
    /// [`RequestError::Schema`].
    pub fn parse(json: &str) -> Result<Self, RequestError> {
        let value: Value = serde_json::from_str(json).map_err(|e| RequestError::Json(e.to_string()))?;
        if let Some(questions) = value.get("questions").and_then(Value::as_object) {
            for (id, q) in questions {
                match q.get("type").and_then(Value::as_str) {
                    None => return Err(RequestError::MissingField { id: id.clone(), field: "type".into() }),
                    Some("choice" | "score" | "noul") => {}
                    Some("box") => return Err(RequestError::UnsupportedType { id: id.clone(), kind: "box".into() }),
                    Some(other) => return Err(RequestError::UnknownType { id: id.clone(), kind: other.into() }),
                }
            }
        }
        serde_json::from_value(value).map_err(|e| RequestError::Schema(e.to_string()))
    }

    /// The questions in the engine's form, in id order, and the state as text.
    ///
    /// # Errors
    /// [`RequestError::NoState`], [`RequestError::NoQuestions`],
    /// [`RequestError::TooManyQuestions`], or an error of
    /// [`QuestionSpec::to_question`].
    pub fn prepared(&self) -> Result<(String, Vec<Question>), RequestError> {
        let state = text_of(&self.state);
        if state.trim().is_empty() {
            return Err(RequestError::NoState);
        }
        if self.questions.is_empty() {
            return Err(RequestError::NoQuestions);
        }
        if self.questions.len() > MAX_QUESTIONS {
            return Err(RequestError::TooManyQuestions { got: self.questions.len(), max: MAX_QUESTIONS });
        }
        let questions = self
            .questions
            .iter()
            .map(|(id, q)| q.to_question(id))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((state, questions))
    }
}

/// The answer to one question, in the System One shape plus the digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnswerOut {
    /// The question's type.
    #[serde(rename = "type")]
    pub kind: QuestionKind,
    /// Choice: the most probable key.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub choice: Option<String>,
    /// Score: the expected level.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub score: Option<f64>,
    /// Noul: the probability of yes.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub noul: Option<f64>,
    /// How decided the model is, 0 to 1 (choice and score).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub confidence: Option<f64>,
    /// The probability of every key (choice and score); the keys of a score
    /// are its level numbers.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub probabilities: BTreeMap<String, f64>,
    /// Score: what each level means.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub legend: BTreeMap<String, Value>,
    /// The option orders the probabilities were averaged over: each is the
    /// original option indices in the order they were listed.
    pub orders: Vec<Vec<usize>>,
    /// Lowercase hex of [`decision_digest`]; present when the backend knows
    /// its weights' identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub decision_digest: Option<String>,
    /// The probability of the answer given, at `DecideConfig::temperature`:
    /// a calibrated confidence when the temperature was fitted (see
    /// `decide_calibration`). For a yes/no question the larger of the two.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub top_probability: Option<f64>,
    /// True when `DecideConfig::abstain_below` is set and `top_probability`
    /// is under it: the caller should escalate instead of acting.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub abstain: bool,
}

/// Tokens a request used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens the model processed: the shared prefix once and each
    /// question's own part; fewer than the sum of the prompts when state was
    /// shared.
    pub input_tokens: u64,
    /// Always 0: nothing is generated.
    pub output_tokens: u64,
    /// Prompt tokens served from the prefix store or a saved prefix instead
    /// of being processed.
    pub reused_tokens: u64,
    /// The part of `reused_tokens` that was read where it lay in the
    /// sequence, with no copy out and back (see
    /// [`DecideConfig::prefix_in_place`]). Left out of the JSON when 0.
    #[serde(skip_serializing_if = "is_zero", default)]
    pub in_place_tokens: u64,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// A decision response: the System One shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecideResponse {
    /// The model name from the request.
    pub model: String,
    /// The answers by question id.
    pub answers: BTreeMap<String, AnswerOut>,
    /// Tokens used.
    pub usage: Usage,
}

// ---------------------------------------------------------------------------
// Errors

/// A request the readout refuses before it touches a model.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RequestError {
    /// The text is not JSON.
    #[error("request is not valid JSON: {0}")]
    Json(String),
    /// The JSON is not a request.
    #[error("request does not match the schema: {0}")]
    Schema(String),
    /// A question names a type this API does not have.
    #[error("question {id}: unknown type {kind:?}")]
    UnknownType {
        /// Question id.
        id: String,
        /// The type it named.
        kind: String,
    },
    /// A question of a type this readout does not serve.
    #[error("question {id}: type {kind:?} is not served by the text readout")]
    UnsupportedType {
        /// Question id.
        id: String,
        /// The type.
        kind: String,
    },
    /// A question lacks a required field.
    #[error("question {id}: missing field {field:?}")]
    MissingField {
        /// Question id.
        id: String,
        /// The field.
        field: String,
    },
    /// A question whose options do not fit its type.
    #[error("question {id}: {reason}")]
    Malformed {
        /// Question id.
        id: String,
        /// What is wrong.
        reason: String,
    },
    /// More options than labels.
    #[error("question {id}: {got} options, at most {max}")]
    TooManyOptions {
        /// Question id.
        id: String,
        /// Options given.
        got: usize,
        /// Labels available.
        max: usize,
    },
    /// The state is empty.
    #[error("state must not be empty")]
    NoState,
    /// There are no questions.
    #[error("a request needs at least one question")]
    NoQuestions,
    /// Too many questions.
    #[error("{got} questions, at most {max}")]
    TooManyQuestions {
        /// Questions given.
        got: usize,
        /// The limit.
        max: usize,
    },
    /// An option order that is not a permutation, or a rotation count of 0.
    #[error("bad option order: {0}")]
    BadOrder(String),
    /// A temperature that is not positive and finite.
    #[error("temperature must be positive and finite, got {0}")]
    BadTemperature(f32),
}

/// Why a decision could not be made.
#[derive(Debug, thiserror::Error)]
pub enum DecideError<E: std::error::Error + 'static> {
    /// The request was refused.
    #[error(transparent)]
    Request(#[from] RequestError),
    /// The backend does not offer a call the readout needs.
    #[error("this backend does not support {0}")]
    Unsupported(&'static str),
    /// An option label is not exactly one token of this model.
    #[error("option label {label:?} is {tokens} tokens in this model's vocabulary, not one")]
    LabelToken {
        /// The label.
        label: String,
        /// Tokens it took.
        tokens: usize,
    },
    /// A decision digest was asked for but the backend has no weights identity.
    #[error("the backend does not know its weights' identity, so no digest can be made")]
    NoModelDigest,
    /// The model returned a logit that is not a number.
    #[error("question {question}: the model returned a non-finite logit")]
    NonFinite {
        /// Question id.
        question: String,
    },
    /// The prefix store failed.
    #[error("prefix store: {0}")]
    Store(String),
    /// The backend failed.
    #[error("backend: {0}")]
    Backend(E),
}

fn prefix_err<E: std::error::Error + 'static>(e: PrefixError<E>) -> DecideError<E> {
    match e {
        PrefixError::Backend(e) => DecideError::Backend(e),
        PrefixError::Unsupported => DecideError::Unsupported("prefix save and restore"),
        other => DecideError::Store(other.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Configuration

/// How the options of a question are ordered across the passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderPolicy {
    /// One pass in the given order. No bias removal.
    Fixed,
    /// This many cyclic rotations, evenly spaced (at most one per option).
    /// With as many as there are options, every option is listed at every
    /// position once.
    Cyclic(usize),
    /// These orders, each a permutation of `0..n`, for questions of exactly
    /// `n` options. A question of another size is refused.
    Explicit(Vec<Vec<usize>>),
}

impl Default for OrderPolicy {
    fn default() -> Self {
        Self::Cyclic(4)
    }
}

/// Settings of a decision.
#[derive(Debug, Clone, PartialEq)]
pub struct DecideConfig {
    /// The option orders.
    pub order: OrderPolicy,
    /// The softmax temperature over the option logits; above 1 flattens.
    pub temperature: f32,
    /// Picks where the cyclic rotations start (`seed % options`). It is the
    /// only thing a seed does here: nothing is sampled.
    pub seed: u64,
    /// Decimals the probabilities are rounded to before they are hashed.
    pub digest_decimals: u8,
    /// Whether to require and write a [`decision_digest`].
    pub deterministic: bool,
    /// The system text; [`SYSTEM_PROMPT`] when `None`.
    pub system: Option<String>,
    /// Flag an answer as `abstain` when its top probability is below this.
    pub abstain_below: Option<f64>,
    /// Opt-in option-subset ensemble for choice questions with more options
    /// than the subset size. It replaces `order` for those questions: each
    /// prompt lists a random subset, and an option's log-probability is
    /// averaged over the subsets that held it. Other questions use `order`.
    pub subset_ensemble: Option<SubsetEnsemble>,
    /// Keep the shared state in the sequence between the questions of a
    /// request: after each question only that question's own tokens are
    /// dropped ([`ModelBackend::trim_to`]) and the next question is appended to
    /// the state where it lies. Without it the state is saved once and
    /// restored for every question. Off by default; used only without a prefix
    /// store, and a backend that cannot trim falls back to save and restore.
    pub prefix_in_place: bool,
}

impl Default for DecideConfig {
    fn default() -> Self {
        Self {
            order: OrderPolicy::default(),
            temperature: 1.0,
            seed: 0,
            digest_decimals: 6,
            deterministic: false,
            system: None,
            abstain_below: None,
            subset_ensemble: None,
            prefix_in_place: false,
        }
    }
}

impl DecideConfig {
    /// A config for decisions that go in receipts: the default rotations, a
    /// fixed seed, and a digest on every answer.
    #[must_use]
    pub fn deterministic() -> Self {
        Self { deterministic: true, ..Self::default() }
    }
}

/// The option orders for `n` options: `order[pos]` is the original index of
/// the option listed at position `pos`.
///
/// # Errors
/// [`RequestError::BadOrder`] for 0 rotations, an empty explicit list, or an
/// explicit order that is not a permutation of `0..n`.
pub fn option_orders(n: usize, policy: &OrderPolicy, seed: u64) -> Result<Vec<Vec<usize>>, RequestError> {
    match policy {
        OrderPolicy::Fixed => Ok(vec![(0..n).collect()]),
        OrderPolicy::Cyclic(k) => {
            if *k == 0 {
                return Err(RequestError::BadOrder("0 rotations".into()));
            }
            let k = (*k).min(n.max(1));
            let offset = (seed % n.max(1) as u64) as usize;
            Ok((0..k)
                .map(|i| {
                    let shift = (offset + i * n / k) % n.max(1);
                    (0..n).map(|pos| (pos + shift) % n).collect()
                })
                .collect())
        }
        OrderPolicy::Explicit(orders) => {
            if orders.is_empty() {
                return Err(RequestError::BadOrder("no orders".into()));
            }
            for o in orders {
                let mut seen = vec![false; n];
                let ok = o.len() == n
                    && o.iter().all(|&i| {
                        let fresh = i < n && !seen[i];
                        if fresh {
                            seen[i] = true;
                        }
                        fresh
                    });
                if !ok {
                    return Err(RequestError::BadOrder(format!("{o:?} is not a permutation of 0..{n}")));
                }
            }
            Ok(orders.clone())
        }
    }
}

// ---------------------------------------------------------------------------
// Digest

/// Text of a JSON value as the prompt and the digest write it: a string as
/// itself, anything else as compact JSON (object keys in sorted order).
fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn put(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Domain-separated SHA-256 of the state text.
#[must_use]
pub fn state_hash(state: &str) -> Digest32 {
    let mut h = Sha256::new();
    h.update(STATE_DOMAIN);
    put(&mut h, state.as_bytes());
    Digest32(h.finalize().into())
}

/// The digest of one decision, for a receipt.
///
/// Domain `praecise/decide/decision/v1`, then, each variable part prefixed by
/// its length as 8 little-endian bytes: the model identity digest; the state
/// hash; the system text; the question (id, kind name, instructions as
/// [`text_of`] writes it, then each option's key and description in the order
/// given); the option orders used (count, then each order's indices as 8-byte
/// little-endian values); the temperature as its 4-byte IEEE bits; the
/// rounding decimals; and the final probabilities, each as
/// `round(p * 10^decimals)` in 8 little-endian bytes. Changing any of these
/// changes the digest; float noise below the rounding does not.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn decision_digest(
    model: &[u8; 32],
    state: &str,
    system: &str,
    question: &Question,
    orders: &[Vec<usize>],
    temperature: f32,
    decimals: u8,
    probabilities: &[f64],
) -> Digest32 {
    let mut h = Sha256::new();
    h.update(DECISION_DOMAIN);
    h.update(model);
    h.update(state_hash(state).0);
    put(&mut h, system.as_bytes());
    put(&mut h, question.id.as_bytes());
    put(&mut h, question.kind.name().as_bytes());
    put(&mut h, text_of(&question.instructions).as_bytes());
    h.update((question.options.len() as u64).to_le_bytes());
    for o in &question.options {
        put(&mut h, o.key.as_bytes());
        put(&mut h, text_of(&o.description).as_bytes());
    }
    h.update((orders.len() as u64).to_le_bytes());
    for o in orders {
        h.update((o.len() as u64).to_le_bytes());
        for &i in o {
            h.update((i as u64).to_le_bytes());
        }
    }
    h.update(temperature.to_bits().to_le_bytes());
    h.update([decimals]);
    let scale = 10f64.powi(i32::from(decimals));
    h.update((probabilities.len() as u64).to_le_bytes());
    for p in probabilities {
        h.update(((p * scale).round() as u64).to_le_bytes());
    }
    Digest32(h.finalize().into())
}

// ---------------------------------------------------------------------------
// The readout

/// The letter label of position `pos`.
fn label(pos: usize) -> String {
    char::from(b'A' + u8::try_from(pos).unwrap_or(25)).to_string()
}

fn option_text(q: &Question, o: &DecisionOption) -> String {
    let head = match q.kind {
        QuestionKind::Choice => o.key.clone(),
        QuestionKind::Score => format!("level {}", o.key),
        QuestionKind::Noul => if o.key == "true" { "Yes" } else { "No" }.to_string(),
    };
    let d = text_of(&o.description);
    if d.is_empty() { head } else { format!("{head}: {d}") }
}

/// The user message of one question under one option order. It starts with
/// the state, so that every question of a request shares that prefix.
pub fn user_prompt(state: &str, q: &Question, order: &[usize]) -> String {
    let scale = if q.kind == QuestionKind::Score { " (levels run from lowest to highest)" } else { "" };
    let mut s = format!("{state}\n\nQuestion: {}\nOptions{scale}:\n", text_of(&q.instructions));
    for (pos, &i) in order.iter().enumerate() {
        s.push_str(&format!("{}. {}\n", label(pos), option_text(q, &q.options[i])));
    }
    s.push_str("Answer with the letter of the best option.");
    s
}

/// Log-softmax of the option logits at `temperature`.
fn log_softmax(logits: &[f32], temperature: f32) -> Option<Vec<f64>> {
    if logits.iter().any(|l| !l.is_finite()) {
        return None;
    }
    let t = f64::from(temperature);
    let scaled: Vec<f64> = logits.iter().map(|&l| f64::from(l) / t).collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = max + scaled.iter().map(|s| (s - max).exp()).sum::<f64>().ln();
    Some(scaled.iter().map(|s| s - lse).collect())
}

/// Softmax of mean log-probabilities: the normalized geometric mean.
fn normalize_log(mean_logs: &[f64]) -> Vec<f64> {
    let max = mean_logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = mean_logs.iter().map(|l| (l - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

fn common_prefix(prompts: &[Vec<i32>]) -> usize {
    let first = &prompts[0];
    let mut n = first.len();
    for p in &prompts[1..] {
        n = n.min(first.iter().zip(p).take_while(|(a, b)| a == b).count());
    }
    n
}

/// Answer every question of `request` with `backend`.
///
/// `store` is the persistent prefix store and the namespace to keep the
/// shared state under; with `None` the shared prefix is held in memory for
/// the duration of the call through the backend's own save and restore.
///
/// # Errors
/// [`DecideError::Request`] before the model is touched; the backend or the
/// store failing; [`DecideError::Unsupported`] when the backend cannot
/// tokenize plain text or expose logits; [`DecideError::LabelToken`] when a
/// letter is more than one token; [`DecideError::NoModelDigest`] in
/// deterministic mode with a backend that has no weights identity.
pub fn decide<B: ModelBackend>(
    backend: &mut B,
    request: &DecideRequest,
    config: &DecideConfig,
    mut store: Option<(&mut PrefixStore, &Namespace)>,
) -> Result<DecideResponse, DecideError<B::Error>> {
    if !(config.temperature.is_finite() && config.temperature > 0.0) {
        return Err(RequestError::BadTemperature(config.temperature).into());
    }
    let (state, questions) = request.prepared()?;
    let orders: Vec<Vec<Vec<usize>>> = questions
        .iter()
        .map(|q| match &config.subset_ensemble {
            Some(e) if q.kind == QuestionKind::Choice && q.options.len() > e.subset_size.max(2) => {
                // The subsets depend on the question as well as the seed.
                let mix = q.id.bytes().fold(config.seed, |h, b| h.wrapping_mul(0x100_0000_01B3) ^ u64::from(b));
                Ok(subset_orders(q.options.len(), e, mix))
            }
            _ => option_orders(q.options.len(), &config.order, config.seed),
        })
        .collect::<Result<_, _>>()?;
    let system = config.system.as_deref().unwrap_or(SYSTEM_PROMPT);
    let model = backend.model_digest();
    if config.deterministic && model.is_none() {
        return Err(DecideError::NoModelDigest);
    }

    // The label tokens, one per position needed.
    let widest = questions.iter().map(|q| q.options.len()).max().unwrap_or(0);
    let mut label_tokens = Vec::with_capacity(widest);
    for pos in 0..widest {
        let text = label(pos);
        let t = backend
            .tokenize_plain(&text)
            .map_err(DecideError::Backend)?
            .ok_or(DecideError::Unsupported("plain tokenization"))?;
        if t.len() != 1 {
            return Err(DecideError::LabelToken { label: text, tokens: t.len() });
        }
        label_tokens.push(t[0]);
    }

    // Every (question, order) is one prompt.
    let mut variants: Vec<(usize, usize)> = Vec::new();
    let mut prompts: Vec<Vec<i32>> = Vec::new();
    for (qi, q) in questions.iter().enumerate() {
        for (oi, order) in orders[qi].iter().enumerate() {
            let tokens = backend
                .encode_chat(Some(system), &user_prompt(&state, q, order))
                .map_err(DecideError::Backend)?;
            variants.push((qi, oi));
            prompts.push(tokens);
        }
    }
    let min_len = prompts.iter().map(Vec::len).min().unwrap_or(0);
    let shared = common_prefix(&prompts).min(min_len.saturating_sub(1));

    let cancel = AtomicBool::new(false);
    let mut usage = Usage::default();

    // Without the store the shared prefix is prefilled once. It then stays in
    // the sequence (in place) or is kept as a blob to restore per question.
    let mut local: Option<Vec<u8>> = None;
    let mut in_place = false;
    if store.is_none() && shared > 0 {
        let outcome = backend.prefill(SEQ, &prompts[0][..shared], &cancel).map_err(DecideError::Backend)?;
        debug_assert_eq!(outcome, Prefill::Done);
        usage.input_tokens += shared as u64;
        if config.prefix_in_place {
            // Keeping all it holds changes nothing; it says whether the backend can trim.
            match backend.trim_to(SEQ, shared) {
                Ok(()) => in_place = true,
                Err(PrefixError::Unsupported) => {}
                Err(e) => return Err(prefix_err(e)),
            }
        }
        if !in_place {
            match backend.save_prefix(SEQ, &prompts[0][..shared]) {
                Ok(blob) => local = Some(blob),
                Err(PrefixError::Unsupported) => {}
                Err(e) => return Err(prefix_err(e)),
            }
        }
    }

    let mut sums: Vec<Vec<f64>> = questions.iter().map(|q| vec![0.0; q.options.len()]).collect();
    let mut counts: Vec<Vec<u32>> = questions.iter().map(|q| vec![0; q.options.len()]).collect();
    for (&(qi, oi), tokens) in variants.iter().zip(&prompts) {
        let q = &questions[qi];
        // A subset prompt lists fewer options than the question has.
        let n = orders[qi][oi].len();
        if let Some((st, ns)) = store.as_mut() {
            let r = prefill_cached(st, backend, SEQ, ns, tokens, Some(shared), &cancel).map_err(prefix_err)?;
            usage.input_tokens += (tokens.len() - r.restored) as u64;
            usage.reused_tokens += r.restored as u64;
        } else if in_place {
            backend.trim_to(SEQ, shared).map_err(prefix_err)?;
            if backend.position(SEQ) != shared {
                return Err(DecideError::Store(format!("kept {} tokens, expected {shared}", backend.position(SEQ))));
            }
            backend.prefill_suffix(SEQ, &tokens[shared..], &cancel).map_err(prefix_err)?;
            usage.input_tokens += (tokens.len() - shared) as u64;
            usage.reused_tokens += shared as u64;
            usage.in_place_tokens += shared as u64;
        } else if let Some(blob) = &local {
            let held = backend.restore_prefix(SEQ, blob).map_err(prefix_err)?;
            if held.len() != shared {
                return Err(DecideError::Store(format!("restored {} tokens, expected {shared}", held.len())));
            }
            backend.prefill_suffix(SEQ, &tokens[shared..], &cancel).map_err(prefix_err)?;
            usage.input_tokens += (tokens.len() - shared) as u64;
            usage.reused_tokens += shared as u64;
        } else {
            backend.prefill(SEQ, tokens, &cancel).map_err(DecideError::Backend)?;
            usage.input_tokens += tokens.len() as u64;
        }
        let logits = backend
            .token_logits(SEQ, &label_tokens[..n])
            .map_err(DecideError::Backend)?
            .ok_or(DecideError::Unsupported("reading token logits"))?;
        let p = log_softmax(&logits, config.temperature).ok_or_else(|| DecideError::NonFinite { question: q.id.clone() })?;
        for (pos, &orig) in orders[qi][oi].iter().enumerate() {
            sums[qi][orig] += p[pos];
            counts[qi][orig] += 1;
        }
    }

    let mut answers = BTreeMap::new();
    for (qi, q) in questions.iter().enumerate() {
        let mean_logs: Vec<f64> =
            sums[qi].iter().zip(&counts[qi]).map(|(s, &c)| s / f64::from(c.max(1))).collect();
        let p = normalize_log(&mean_logs);
        let digest = model.map(|m| {
            decision_digest(&m, &state, system, q, &orders[qi], config.temperature, config.digest_decimals, &p).to_hex()
        });
        let mut out = to_out(answer_from_probabilities(q, &p, 0), orders[qi].clone(), digest);
        let top = match (q.kind, out.noul) {
            (QuestionKind::Noul, Some(yes)) => yes.max(1.0 - yes),
            _ => top_probability(&p),
        };
        out.top_probability = Some(top);
        out.abstain = config.abstain_below.is_some_and(|t| should_abstain(top, t));
        answers.insert(q.id.clone(), out);
    }
    Ok(DecideResponse { model: request.model.clone(), answers, usage })
}

fn to_out(a: Answer, orders: Vec<Vec<usize>>, decision_digest: Option<String>) -> AnswerOut {
    AnswerOut {
        kind: a.kind,
        choice: a.choice,
        score: a.score,
        noul: a.noul,
        confidence: a.confidence,
        probabilities: a.probabilities.into_iter().collect(),
        legend: a.legend.into_iter().collect(),
        orders,
        decision_digest,
        top_probability: None,
        abstain: false,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::backend::Backend;
    use crate::model_backend::{
        BackendBudget, BackendCaps, BackendStats, MemoryNeeds, ModelSpec, SampleParams,
    };
    use crate::kv_migration::{KvBlob, ModelFingerprint};
    use crate::prefix_store::PrefixBudget;

    #[derive(Debug, thiserror::Error)]
    #[error("toy backend: {0}")]
    struct ToyError(String);

    /// A model whose logits are a function of the prompt text. Tokens are
    /// bytes. The logit of the letter that labels an option is the `[q=N]`
    /// quality written in that option's line, plus a fixed bias for the letter
    /// `A` (the planted position bias). It counts what it was asked to process.
    struct Toy {
        seqs: Vec<Vec<i32>>,
        bias_a: f32,
        digest: Option<[u8; 32]>,
        prefix_support: bool,
        no_logits: bool,
        full_prefills: usize,
        suffix_prefills: usize,
        processed: usize,
        trim_support: bool,
        trims: usize,
        restores: usize,
    }

    impl Toy {
        fn new() -> Self {
            Self {
                seqs: vec![Vec::new(); 2],
                bias_a: 0.0,
                digest: Some([7; 32]),
                prefix_support: true,
                no_logits: false,
                full_prefills: 0,
                suffix_prefills: 0,
                processed: 0,
                trim_support: true,
                trims: 0,
                restores: 0,
            }
        }
        fn biased(mut self, bias_a: f32) -> Self {
            self.bias_a = bias_a;
            self
        }
        fn text(&self, seq: SeqId) -> String {
            String::from_utf8_lossy(&self.seqs[seq as usize].iter().map(|&t| t as u8).collect::<Vec<u8>>()).into_owned()
        }
    }

    impl ModelBackend for Toy {
        type Error = ToyError;
        fn kind() -> Backend {
            Backend::LlamaCpp
        }
        fn needs(_: &ModelSpec) -> Result<MemoryNeeds, ToyError> {
            Err(ToyError("no file".into()))
        }
        fn load(_: &ModelSpec, _: &BackendBudget) -> Result<Self, ToyError> {
            Err(ToyError("no file".into()))
        }
        fn capabilities(&self) -> BackendCaps {
            BackendCaps { max_sequences: 2, context_size: 1 << 16, stages: false }
        }
        fn encode_chat(&mut self, system: Option<&str>, prompt: &str) -> Result<Vec<i32>, ToyError> {
            let text = format!("{}\n{prompt}", system.unwrap_or(""));
            Ok(text.bytes().map(i32::from).collect())
        }
        fn prefill(&mut self, seq: SeqId, tokens: &[i32], _: &AtomicBool) -> Result<Prefill, ToyError> {
            self.full_prefills += 1;
            self.processed += tokens.len();
            self.seqs[seq as usize] = tokens.to_vec();
            Ok(Prefill::Done)
        }
        fn decode(&mut self, _: &[(SeqId, i32)]) -> Result<(), ToyError> {
            Ok(())
        }
        fn sample(&mut self, _: SeqId, _: &SampleParams, _: &mut u64) -> i32 {
            0
        }
        fn is_stop(&self, _: i32) -> bool {
            false
        }
        fn token_bytes(&self, t: i32) -> Vec<u8> {
            vec![t as u8]
        }
        fn position(&self, seq: SeqId) -> usize {
            self.seqs[seq as usize].len()
        }
        fn model_digest(&self) -> Option<[u8; 32]> {
            self.digest
        }
        fn stats(&self) -> BackendStats {
            BackendStats::default()
        }
        fn tokenize_plain(&mut self, text: &str) -> Result<Option<Vec<i32>>, ToyError> {
            Ok(Some(text.bytes().map(i32::from).collect()))
        }
        fn token_logits(&mut self, seq: SeqId, tokens: &[i32]) -> Result<Option<Vec<f32>>, ToyError> {
            if self.no_logits {
                return Ok(None);
            }
            let text = self.text(seq);
            let options = text.rsplit_once("Options").map_or("", |(_, o)| o);
            Ok(Some(
                tokens
                    .iter()
                    .map(|&t| {
                        let letter = char::from(t as u8);
                        let line = options.lines().find(|l| l.starts_with(&format!("{letter}. "))).unwrap_or("");
                        let q = line
                            .split_once("[q=")
                            .and_then(|(_, r)| r.split_once(']'))
                            .and_then(|(n, _)| n.parse::<f32>().ok())
                            .unwrap_or(0.0);
                        q + if letter == 'A' { self.bias_a } else { 0.0 }
                    })
                    .collect(),
            ))
        }
        fn save_prefix(&mut self, seq: SeqId, tokens: &[i32]) -> Result<Vec<u8>, PrefixError<ToyError>> {
            if !self.prefix_support {
                return Err(PrefixError::Unsupported);
            }
            let held = &self.seqs[seq as usize];
            assert_eq!(&held[..tokens.len()], tokens);
            let model = ModelFingerprint(self.digest.ok_or(PrefixError::Unsupported)?);
            Ok(KvBlob { model, prev_digest: [0; 32], base_pos: 0, tokens: tokens.to_vec(), payload: Vec::new() }.encode())
        }
        fn restore_prefix(&mut self, seq: SeqId, blob: &[u8]) -> Result<Vec<i32>, PrefixError<ToyError>> {
            if !self.prefix_support {
                return Err(PrefixError::Unsupported);
            }
            let b = KvBlob::decode(blob).map_err(|e| PrefixError::Blob(e.to_string()))?;
            self.restores += 1;
            self.seqs[seq as usize] = b.tokens.clone();
            Ok(b.tokens)
        }
        fn trim_to(&mut self, seq: SeqId, keep: usize) -> Result<(), PrefixError<ToyError>> {
            if !self.prefix_support || !self.trim_support {
                return Err(PrefixError::Unsupported);
            }
            let held = &mut self.seqs[seq as usize];
            if keep > held.len() {
                return Err(PrefixError::Blob(format!("holds {}, asked to keep {keep}", held.len())));
            }
            if keep < held.len() {
                self.trims += 1;
                held.truncate(keep);
            }
            Ok(())
        }
        fn prefill_suffix(&mut self, seq: SeqId, tokens: &[i32], _: &AtomicBool) -> Result<Prefill, PrefixError<ToyError>> {
            if !self.prefix_support {
                return Err(PrefixError::Unsupported);
            }
            self.suffix_prefills += 1;
            self.processed += tokens.len();
            self.seqs[seq as usize].extend_from_slice(tokens);
            Ok(Prefill::Done)
        }
    }

    fn choice(options: &[(&str, &str)]) -> QuestionSpec {
        QuestionSpec::Choice {
            instructions: Value::from("Which one?"),
            criteria: options.iter().map(|(k, d)| ((*k).to_string(), Value::from(*d))).collect(),
        }
    }

    fn request(state: &str, questions: Vec<(&str, QuestionSpec)>) -> DecideRequest {
        DecideRequest {
            model: "toy".into(),
            state: Value::from(state),
            questions: questions.into_iter().map(|(k, q)| (k.to_string(), q)).collect(),
        }
    }

    fn mixed() -> DecideRequest {
        request(
            "The parcel arrived broken and I want my money back.",
            vec![
                ("dept", choice(&[("billing", "[q=1] charges"), ("returns", "[q=3] exchanges"), ("ship", "[q=0] delays")])),
                (
                    "urgency",
                    QuestionSpec::Score {
                        instructions: Value::from("How urgent?"),
                        criteria: vec![Value::from("[q=0] low"), Value::from("[q=2] medium"), Value::from("[q=1] high")],
                    },
                ),
                (
                    "angry",
                    QuestionSpec::Noul { instructions: Value::from("Is the writer angry?"), criteria: BTreeMap::new() },
                ),
            ],
        )
    }

    fn run(toy: &mut Toy, req: &DecideRequest, cfg: &DecideConfig) -> DecideResponse {
        decide(toy, req, cfg, None).unwrap()
    }

    #[test]
    fn probabilities_sum_to_one_and_argmax_is_named() {
        let r = run(&mut Toy::new(), &mixed(), &DecideConfig::default());
        for id in ["dept", "urgency"] {
            let a = &r.answers[id];
            let sum: f64 = a.probabilities.values().sum();
            assert!((sum - 1.0).abs() < 1e-9, "{id}: {sum}");
            assert!(a.probabilities.values().all(|p| (0.0..=1.0).contains(p)));
        }
        assert_eq!(r.answers["dept"].choice.as_deref(), Some("returns"));
        let score = r.answers["urgency"].score.unwrap();
        assert!((0.0..=2.0).contains(&score));
        let noul = r.answers["angry"].noul.unwrap();
        assert!((0.0..=1.0).contains(&noul));
        assert_eq!(r.usage.output_tokens, 0);
    }

    #[test]
    fn a_higher_temperature_flattens_the_distribution() {
        let req = mixed();
        let cold = run(&mut Toy::new(), &req, &DecideConfig { temperature: 0.5, ..DecideConfig::default() });
        let hot = run(&mut Toy::new(), &req, &DecideConfig { temperature: 4.0, ..DecideConfig::default() });
        assert!(hot.answers["dept"].probabilities["returns"] < cold.answers["dept"].probabilities["returns"]);
    }

    #[test]
    fn rotation_removes_a_planted_position_bias() {
        // three options of equal quality: only the bias on letter A can differ
        let req = request("s", vec![("q", choice(&[("x", "[q=1]"), ("y", "[q=1]"), ("z", "[q=1]")]))]);
        let fixed = DecideConfig { order: OrderPolicy::Fixed, ..DecideConfig::default() };
        let f = run(&mut Toy::new().biased(2.0), &req, &fixed);
        assert_eq!(f.answers["q"].choice.as_deref(), Some("x"), "the bias must show with one fixed order");
        assert!(f.answers["q"].probabilities["x"] > 0.6);

        let rotated = DecideConfig { order: OrderPolicy::Cyclic(3), ..DecideConfig::default() };
        let r = run(&mut Toy::new().biased(2.0), &req, &rotated);
        for p in r.answers["q"].probabilities.values() {
            assert!((p - 1.0 / 3.0).abs() < 1e-9, "{p}");
        }

        // a real preference smaller than the bias: fixed order gets it wrong,
        // a full rotation gets it right
        let req = request("s", vec![("q", choice(&[("x", "[q=0]"), ("y", "[q=0]"), ("z", "[q=1]")]))]);
        let f = run(&mut Toy::new().biased(2.0), &req, &fixed);
        assert_eq!(f.answers["q"].choice.as_deref(), Some("x"));
        let r = run(&mut Toy::new().biased(2.0), &req, &rotated);
        assert_eq!(r.answers["q"].choice.as_deref(), Some("z"));
    }

    #[test]
    fn default_rotations_are_cyclic_and_capped_at_the_option_count() {
        let o = option_orders(3, &OrderPolicy::default(), 0).unwrap();
        assert_eq!(o, vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]);
        let o = option_orders(8, &OrderPolicy::default(), 0).unwrap();
        assert_eq!(o.len(), 4);
        assert_eq!(o[1][0], 2);
        assert_eq!(option_orders(3, &OrderPolicy::Cyclic(2), 1).unwrap()[0], vec![1, 2, 0]);
        assert!(option_orders(3, &OrderPolicy::Explicit(vec![vec![0, 0, 1]]), 0).is_err());
        assert!(option_orders(3, &OrderPolicy::Explicit(vec![vec![2, 1, 0]]), 0).is_ok());
        assert!(option_orders(3, &OrderPolicy::Cyclic(0), 0).is_err());
    }

    #[test]
    fn the_shared_state_kept_in_place_answers_the_same_with_no_restore() {
        let state = "word ".repeat(200);
        let req = request(
            &state,
            vec![
                ("a", choice(&[("x", "[q=1]"), ("y", "[q=2]")])),
                ("b", choice(&[("x", "[q=2]"), ("y", "[q=1]"), ("z", "[q=0]")])),
            ],
        );
        let det = DecideConfig::deterministic();
        let mut copied = Toy::new();
        let by_restore = run(&mut copied, &req, &det);
        let variants: usize = by_restore.answers.values().map(|a| a.orders.len()).sum();
        assert_eq!(copied.restores, variants);
        assert_eq!(by_restore.usage.in_place_tokens, 0);

        let cfg = DecideConfig { prefix_in_place: true, ..det.clone() };
        let mut kept = Toy::new();
        let in_place = run(&mut kept, &req, &cfg);
        assert_eq!(kept.restores, 0, "nothing is saved or restored");
        assert_eq!(kept.full_prefills, 1, "the shared state is prefilled once");
        assert_eq!(kept.suffix_prefills, variants);
        assert_eq!(kept.trims, variants - 1, "every question but the first drops the one before it");
        // the same answers, digests included, and the same tokens processed
        assert_eq!(in_place.answers, by_restore.answers);
        assert_eq!(in_place.usage.input_tokens, by_restore.usage.input_tokens);
        assert_eq!(in_place.usage.reused_tokens, by_restore.usage.reused_tokens);
        assert_eq!(in_place.usage.in_place_tokens, in_place.usage.reused_tokens);
        assert_eq!(kept.processed, copied.processed);

        // a backend that cannot trim falls back to save and restore
        let mut cannot = Toy::new();
        cannot.trim_support = false;
        let fell_back = run(&mut cannot, &req, &cfg);
        assert_eq!(cannot.restores, variants);
        assert_eq!(fell_back.answers, by_restore.answers);
        assert_eq!(fell_back.usage.in_place_tokens, 0);

        // the JSON is unchanged where nothing was kept in place
        let plain = serde_json::to_value(by_restore.usage).unwrap();
        assert!(plain.get("in_place_tokens").is_none());
        assert_eq!(serde_json::to_value(in_place.usage).unwrap()["in_place_tokens"], in_place.usage.in_place_tokens);
    }

    #[test]
    fn questions_about_one_state_prefill_it_once() {
        let state = "word ".repeat(200);
        let req = request(
            &state,
            vec![
                ("a", choice(&[("x", "[q=1]"), ("y", "[q=2]")])),
                ("b", choice(&[("x", "[q=2]"), ("y", "[q=1]"), ("z", "[q=0]")])),
                ("c", choice(&[("x", "[q=0]"), ("y", "[q=0]")])),
            ],
        );
        let mut toy = Toy::new();
        let r = run(&mut toy, &req, &DecideConfig::default());
        let variants: usize = r.answers.values().map(|a| a.orders.len()).sum();
        assert_eq!(variants, 2 + 3 + 2);
        assert_eq!(toy.full_prefills, 1, "the shared state is prefilled once");
        assert_eq!(toy.suffix_prefills, variants);
        assert!(toy.processed < state.len() * 2, "processed {} for a {}-byte state", toy.processed, state.len());
        assert_eq!(r.usage.input_tokens as usize, toy.processed);
        assert!(r.usage.reused_tokens as usize > state.len() * (variants - 1));

        // the same answers without prefix support, which prefills every prompt whole
        let mut plain = Toy::new();
        plain.prefix_support = false;
        let q = run(&mut plain, &req, &DecideConfig::default());
        assert_eq!(plain.suffix_prefills, 0);
        assert_eq!(plain.full_prefills, variants + 1);
        assert_eq!(q.answers, r.answers);
        assert!(plain.processed > toy.processed * 3);
    }

    #[test]
    fn the_prefix_store_serves_the_shared_state_across_requests() {
        let dir = std::env::temp_dir().join(format!("decide-store-{}", std::process::id()));
        let mut store =
            PrefixStore::open(&dir, PrefixBudget { disk_bytes: 1 << 24, max_entry_bytes: 1 << 20 }).unwrap().with_block_tokens(16);
        let ns = Namespace::of(Some("t"));
        let state = "word ".repeat(100);
        let req = request(&state, vec![("a", choice(&[("x", "[q=1]"), ("y", "[q=2]")]))]);
        let mut toy = Toy::new();
        let first = decide(&mut toy, &req, &DecideConfig::default(), Some((&mut store, &ns))).unwrap();
        assert!(!store.is_empty());
        let mut again = Toy::new();
        let second = decide(&mut again, &req, &DecideConfig::default(), Some((&mut store, &ns))).unwrap();
        assert_eq!(first.answers, second.answers);
        assert!(second.usage.reused_tokens >= 400, "reused {}", second.usage.reused_tokens);
        assert!(again.processed < toy.processed);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn digest_of(toy: &mut Toy, req: &DecideRequest, cfg: &DecideConfig) -> String {
        run(toy, req, cfg).answers["dept"].decision_digest.clone().unwrap()
    }

    #[test]
    fn the_digest_is_stable_and_changes_with_every_input() {
        let cfg = DecideConfig::deterministic();
        let base = digest_of(&mut Toy::new(), &mixed(), &cfg);
        assert_eq!(base, digest_of(&mut Toy::new(), &mixed(), &cfg), "stable");

        let mut changed = vec![];
        let mut req = mixed();
        req.state = Value::from("a different state");
        changed.push(digest_of(&mut Toy::new(), &req, &cfg));
        let mut req = mixed();
        if let Some(QuestionSpec::Choice { instructions, .. }) = req.questions.get_mut("dept") {
            *instructions = Value::from("Which desk?");
        }
        changed.push(digest_of(&mut Toy::new(), &req, &cfg));
        let mut req = mixed();
        if let Some(QuestionSpec::Choice { criteria, .. }) = req.questions.get_mut("dept") {
            criteria.insert("ship".into(), Value::from("[q=0] delays!"));
        }
        changed.push(digest_of(&mut Toy::new(), &req, &cfg));
        let mut toy = Toy::new();
        toy.digest = Some([8; 32]);
        changed.push(digest_of(&mut toy, &mixed(), &cfg));
        changed.push(digest_of(&mut Toy::new(), &mixed(), &DecideConfig { order: OrderPolicy::Cyclic(2), ..cfg.clone() }));
        changed.push(digest_of(&mut Toy::new(), &mixed(), &DecideConfig { seed: 1, ..cfg.clone() }));
        changed.push(digest_of(&mut Toy::new(), &mixed(), &DecideConfig { temperature: 2.0, ..cfg.clone() }));
        changed.push(digest_of(&mut Toy::new(), &mixed(), &DecideConfig { system: Some("Other.".into()), ..cfg.clone() }));
        // other probabilities from the same text: a bias on letter A shows only
        // when the order is fixed (a full rotation cancels it)
        let fixed = DecideConfig { order: OrderPolicy::Fixed, ..cfg.clone() };
        assert_ne!(
            digest_of(&mut Toy::new().biased(0.7), &mixed(), &fixed),
            digest_of(&mut Toy::new(), &mixed(), &fixed)
        );
        for (i, d) in changed.iter().enumerate() {
            assert_ne!(*d, base, "input {i} did not change the digest");
        }
        let mut sorted = changed.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), changed.len(), "every change gives its own digest");
    }

    #[test]
    fn the_digest_ignores_noise_below_the_rounding() {
        let m = [1u8; 32];
        let q = Question::choice("q", "?", vec![DecisionOption { key: "a".into(), description: Value::Null }]);
        let d = |p: f64| decision_digest(&m, "s", "sys", &q, &[vec![0]], 1.0, 6, &[p]);
        assert_eq!(d(0.250_000_01), d(0.250_000_02));
        assert_ne!(d(0.25), d(0.250_01));
    }

    #[test]
    fn deterministic_mode_needs_the_weights_identity() {
        let mut toy = Toy::new();
        toy.digest = None;
        let e = decide(&mut toy, &mixed(), &DecideConfig::deterministic(), None).unwrap_err();
        assert!(matches!(e, DecideError::NoModelDigest));
        let r = run(&mut toy, &mixed(), &DecideConfig::default());
        assert!(r.answers.values().all(|a| a.decision_digest.is_none()));
    }

    #[test]
    fn malformed_requests_get_typed_errors() {
        let parse = |s: &str| DecideRequest::parse(s).unwrap_err();
        assert!(matches!(parse("{"), RequestError::Json(_)));
        assert!(matches!(
            parse(r#"{"state":"s","questions":{"q":{"type":"rank","instructions":"i"}}}"#),
            RequestError::UnknownType { .. }
        ));
        assert!(matches!(
            parse(r#"{"state":"s","questions":{"q":{"type":"box","instructions":"i"}}}"#),
            RequestError::UnsupportedType { .. }
        ));
        assert!(matches!(
            parse(r#"{"state":"s","questions":{"q":{"instructions":"i"}}}"#),
            RequestError::MissingField { .. }
        ));
        assert!(matches!(parse(r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"i"}}}"#), RequestError::Schema(_)));

        let err = |req: DecideRequest| decide(&mut Toy::new(), &req, &DecideConfig::default(), None).unwrap_err();
        let one_level = request(
            "s",
            vec![("q", QuestionSpec::Score { instructions: Value::from("i"), criteria: vec![Value::from("only")] })],
        );
        assert!(matches!(err(one_level), DecideError::Request(RequestError::Malformed { .. })));
        let none = request("s", vec![("q", choice(&[]))]);
        assert!(matches!(err(none), DecideError::Request(RequestError::Malformed { .. })));
        let keys: Vec<String> = (0..27).map(|i| format!("k{i:02}")).collect();
        let many = request(
            "s",
            vec![(
                "q",
                QuestionSpec::Choice {
                    instructions: Value::from("i"),
                    criteria: keys.iter().map(|k| (k.clone(), Value::Null)).collect(),
                },
            )],
        );
        assert!(matches!(err(many), DecideError::Request(RequestError::TooManyOptions { .. })));
        assert!(matches!(err(request("  ", vec![("q", choice(&[("a", "")]))])), DecideError::Request(RequestError::NoState)));
        assert!(matches!(err(request("s", vec![])), DecideError::Request(RequestError::NoQuestions)));
        let boxed = request("s", vec![("q", QuestionSpec::Region { fields: Map::new() })]);
        assert!(matches!(err(boxed), DecideError::Request(RequestError::UnsupportedType { .. })));
        let e = decide(&mut Toy::new(), &mixed(), &DecideConfig { temperature: 0.0, ..DecideConfig::default() }, None).unwrap_err();
        assert!(matches!(e, DecideError::Request(RequestError::BadTemperature(_))));
        let e = decide(
            &mut Toy::new(),
            &mixed(),
            &DecideConfig { order: OrderPolicy::Explicit(vec![vec![0, 1]]), ..DecideConfig::default() },
            None,
        )
        .unwrap_err();
        assert!(matches!(e, DecideError::Request(RequestError::BadOrder(_))));
    }

    #[test]
    fn a_backend_without_logits_is_refused_by_name() {
        let mut toy = Toy::new();
        toy.no_logits = true;
        let e = decide(&mut toy, &mixed(), &DecideConfig::default(), None).unwrap_err();
        assert!(matches!(e, DecideError::Unsupported("reading token logits")));
    }

    #[test]
    fn the_wire_shape_follows_system_one() {
        let req = DecideRequest::parse(
            r#"{"model":"jev-1","state":"My shoes are the wrong size.","questions":{
                "department":{"type":"choice","instructions":"Which team?","criteria":{"returns":"[q=2] exchanges","billing":"[q=0] charges"}},
                "angry":{"type":"noul","instructions":"Angry?"}}}"#,
        )
        .unwrap();
        let r = run(&mut Toy::new(), &req, &DecideConfig::deterministic());
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["model"], "jev-1");
        assert_eq!(v["answers"]["department"]["type"], "choice");
        assert_eq!(v["answers"]["department"]["choice"], "returns");
        assert!(v["answers"]["department"]["probabilities"]["billing"].is_number());
        assert!(v["answers"]["department"]["decision_digest"].is_string());
        assert!(v["answers"]["angry"]["noul"].is_number());
        assert_eq!(v["usage"]["output_tokens"], 0);
        let back: DecideResponse = serde_json::from_value(v).unwrap();
        assert_eq!(back, r);
    }

    #[test]
    fn abstain_flags_a_flat_answer_and_not_a_clear_one() {
        let req = request(
            "s",
            vec![
                ("flat", choice(&[("x", "[q=1]"), ("y", "[q=1]"), ("z", "[q=1]")])),
                ("clear", choice(&[("x", "[q=0]"), ("y", "[q=9]"), ("z", "[q=0]")])),
            ],
        );
        let cfg = DecideConfig { abstain_below: Some(0.6), ..DecideConfig::default() };
        let r = run(&mut Toy::new(), &req, &cfg);
        assert!(r.answers["flat"].abstain);
        assert!((r.answers["flat"].top_probability.unwrap() - 1.0 / 3.0).abs() < 1e-9);
        assert!(!r.answers["clear"].abstain);
        // no threshold, no flag
        let r = run(&mut Toy::new(), &req, &DecideConfig::default());
        assert!(!r.answers["flat"].abstain && r.answers["flat"].top_probability.is_some());
    }

    #[test]
    fn a_higher_temperature_lowers_the_reported_confidence() {
        let req = request("s", vec![("q", choice(&[("x", "[q=0]"), ("y", "[q=3]"), ("z", "[q=0]")]))]);
        let at = |t: f32| run(&mut Toy::new(), &req, &DecideConfig { temperature: t, ..DecideConfig::default() });
        assert!(at(3.0).answers["q"].top_probability.unwrap() < at(1.0).answers["q"].top_probability.unwrap());
    }

    #[test]
    fn the_subset_ensemble_keeps_the_best_option_and_lists_fewer_options() {
        let req = request(
            "s",
            vec![("q", choice(&[("a", "[q=0]"), ("b", "[q=0]"), ("c", "[q=5]"), ("d", "[q=0]"), ("e", "[q=0]")]))],
        );
        let cfg = DecideConfig {
            subset_ensemble: Some(SubsetEnsemble { rounds: 6, subset_size: 3 }),
            ..DecideConfig::default()
        };
        let r = run(&mut Toy::new(), &req, &cfg);
        let a = &r.answers["q"];
        assert_eq!(a.choice.as_deref(), Some("c"));
        assert!(a.orders.len() >= 6 && a.orders.iter().all(|o| o.len() == 3));
        let sum: f64 = a.probabilities.values().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        // deterministic for a seed
        assert_eq!(r, run(&mut Toy::new(), &req, &cfg));
        // a question at or under the subset size is asked whole
        let small = request("s", vec![("q", choice(&[("a", "[q=0]"), ("b", "[q=2]"), ("c", "[q=0]")]))]);
        let r = run(&mut Toy::new(), &small, &cfg);
        assert!(r.answers["q"].orders.iter().all(|o| o.len() == 3));
    }
}
