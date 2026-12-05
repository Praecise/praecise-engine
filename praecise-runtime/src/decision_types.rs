//! The types of a decision request and its answers, and the arithmetic that
//! turns option scores into probabilities. Pure: no backend, no model file.
//! Shared by the decision-model path (`crate::decision`, bundled llama.cpp
//! only) and the instruct-model readout (`crate::decide`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};

/// Most questions one request may carry.
pub const MAX_QUESTIONS: usize = 64;
/// Most options one question may carry.
pub const MAX_OPTIONS: usize = 255;
/// Fewest levels of a score question.
pub const MIN_SCORE_LEVELS: usize = 2;
/// Most levels of a score question.
pub const MAX_SCORE_LEVELS: usize = 10;

/// The kind of a question.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionKind {
    /// One option out of several.
    Choice,
    /// An ordered scale of 2 to 10 levels.
    Score,
    /// Yes or no.
    Noul,
}

impl QuestionKind {
    /// The name the template and the answer use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }

    /// The column of the model's output row that scores this kind.
    #[cfg(feature = "bundled-llama")]
    pub(crate) fn column(self) -> usize {
        match self {
            Self::Choice => 0,
            Self::Score => 1,
            Self::Noul => 2,
        }
    }
}

/// One option of a question: a key and an optional description (text, or any
/// JSON value, which the template writes as JSON).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionOption {
    /// The key the answer names.
    pub key: String,
    /// What the option means; `null` when not given.
    #[serde(default)]
    pub description: Value,
}

/// One question of a request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    /// The id the answer is returned under.
    pub id: String,
    /// What the question is: text, or any JSON value.
    pub instructions: Value,
    /// The kind of the question.
    pub kind: QuestionKind,
    /// The options, in the order the prompt lists them. A `noul` question
    /// has exactly two (`false`, `true`), a `score` question one per level
    /// (keys `0`, `1`, ...).
    pub options: Vec<DecisionOption>,
}

impl Question {
    /// A choice question.
    pub fn choice(
        id: impl Into<String>,
        instructions: impl Into<Value>,
        options: Vec<DecisionOption>,
    ) -> Self {
        Self {
            id: id.into(),
            instructions: instructions.into(),
            kind: QuestionKind::Choice,
            options,
        }
    }

    /// A score question with one level per description.
    pub fn score(
        id: impl Into<String>,
        instructions: impl Into<Value>,
        levels: Vec<Value>,
    ) -> Self {
        Self {
            id: id.into(),
            instructions: instructions.into(),
            kind: QuestionKind::Score,
            options: levels
                .into_iter()
                .enumerate()
                .map(|(i, description)| DecisionOption {
                    key: i.to_string(),
                    description,
                })
                .collect(),
        }
    }

    /// A yes or no question, with optional descriptions of the two answers.
    pub fn noul(
        id: impl Into<String>,
        instructions: impl Into<Value>,
        description_false: Value,
        description_true: Value,
    ) -> Self {
        Self {
            id: id.into(),
            instructions: instructions.into(),
            kind: QuestionKind::Noul,
            options: vec![
                DecisionOption {
                    key: "false".into(),
                    description: description_false,
                },
                DecisionOption {
                    key: "true".into(),
                    description: description_true,
                },
            ],
        }
    }

    /// Check the question against the limits of the model.
    ///
    /// # Errors
    ///
    /// When the options do not fit the kind or exceed [`MAX_OPTIONS`].
    pub fn validate(&self) -> Result<()> {
        let err = |m: &str| Error::Inference(format!("question {}: {m}", self.id));
        if self.instructions.is_null() {
            return Err(err("instructions must be provided"));
        }
        if self.options.len() > MAX_OPTIONS {
            return Err(err(&format!(
                "too many options ({}), at most {MAX_OPTIONS}",
                self.options.len()
            )));
        }
        match self.kind {
            QuestionKind::Choice => {
                if self.options.is_empty() {
                    return Err(err("a choice needs at least one option"));
                }
                let mut keys: Vec<&str> = self.options.iter().map(|o| o.key.as_str()).collect();
                keys.sort_unstable();
                keys.dedup();
                if keys.len() != self.options.len() {
                    return Err(err("option keys must be distinct"));
                }
            }
            QuestionKind::Score => {
                let n = self.options.len();
                if !(MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS).contains(&n) {
                    return Err(err(&format!(
                        "a score has {MIN_SCORE_LEVELS} to {MAX_SCORE_LEVELS} levels, got {n}"
                    )));
                }
            }
            QuestionKind::Noul => {
                let keys: Vec<&str> = self.options.iter().map(|o| o.key.as_str()).collect();
                if keys != ["false", "true"] {
                    return Err(err("a yes/no question has the options false and true"));
                }
            }
        }
        Ok(())
    }
}

/// The answer to one question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    /// The question's id.
    pub id: String,
    /// The question's kind.
    pub kind: QuestionKind,
    /// Choice: the most probable key.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice: Option<String>,
    /// Score: the expected level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Yes or no: the probability of yes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub noul: Option<f64>,
    /// The probability of every key, in option order (choice and score).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub probabilities: Vec<(String, f64)>,
    /// How decided the model is, from 0 to 1 (choice and score).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    /// Score: what each level means.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub legend: Vec<(String, Value)>,
    /// Tokens the question's prompt took.
    pub tokens: usize,
}

/// Softmax of `scores` at `temperature`, after the score bias of a question
/// with that many levels when it has one.
pub fn probabilities(scores: &[f32], temperature: f32, bias: Option<&[f32]>) -> Vec<f64> {
    let logits: Vec<f64> = scores
        .iter()
        .enumerate()
        .map(|(i, s)| f64::from(*s) + bias.map_or(0.0, |b| f64::from(b[i])))
        .collect();
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|l| ((l - max) / f64::from(temperature)).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

pub(crate) fn confidence_choice(p: &[f64]) -> f64 {
    if p.len() < 2 {
        return 1.0;
    }
    let uniform = 1.0 / p.len() as f64;
    let p_max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ((p_max - uniform) / (1.0 - uniform)).max(0.0)
}

pub(crate) fn confidence_score(p: &[f64]) -> f64 {
    if p.len() < 2 {
        return 1.0;
    }
    let n = p.len();
    let mode = p
        .iter()
        .enumerate()
        .fold((0usize, f64::NEG_INFINITY), |best, (i, v)| {
            if *v > best.1 { (i, *v) } else { best }
        })
        .0;
    let mut dist = 0.0;
    let mut dist_uniform = 0.0;
    for (i, v) in p.iter().enumerate() {
        dist += v * (i as f64 - mode as f64).abs();
        dist_uniform += (i as f64 - (n as f64 - 1.0) / 2.0).abs() / n as f64;
    }
    (1.0 - dist / dist_uniform).max(0.0)
}

/// The answer to `question` from the probabilities `p` of its options.
pub fn answer_from_probabilities(question: &Question, p: &[f64], tokens: usize) -> Answer {
    let mut out = Answer {
        id: question.id.clone(),
        kind: question.kind,
        choice: None,
        score: None,
        noul: None,
        probabilities: Vec::new(),
        confidence: None,
        legend: Vec::new(),
        tokens,
    };
    match question.kind {
        QuestionKind::Noul => {
            out.noul = question
                .options
                .iter()
                .position(|o| o.key == "true")
                .map(|i| p[i]);
        }
        QuestionKind::Choice => {
            let best = p
                .iter()
                .enumerate()
                .fold((0usize, f64::NEG_INFINITY), |b, (i, v)| {
                    if *v > b.1 { (i, *v) } else { b }
                })
                .0;
            out.choice = Some(question.options[best].key.clone());
            out.probabilities = question
                .options
                .iter()
                .zip(p)
                .map(|(o, p)| (o.key.clone(), *p))
                .collect();
            out.confidence = Some(confidence_choice(p));
        }
        QuestionKind::Score => {
            out.score = Some(p.iter().enumerate().map(|(i, v)| i as f64 * v).sum());
            out.probabilities = question
                .options
                .iter()
                .zip(p)
                .map(|(o, p)| (o.key.clone(), *p))
                .collect();
            out.legend = question
                .options
                .iter()
                .map(|o| (o.key.clone(), o.description.clone()))
                .collect();
            out.confidence = Some(confidence_score(p));
        }
    }
    out
}
