//! [`Ds4Engine`]: one request at a time over a ds4 session.
//!
//! The engine is generic over [`Ds4Core`], the few operations it needs from
//! ds4, so the request loop (streaming, stop handling, cancellation, counts,
//! refusing a second caller) is tested without a model. The linked ds4
//! library is the [`Ds4Core`] in `super::native`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::{Ds4Error, Result};

/// How a prefill ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prefill {
    /// The prompt is in the session.
    Done,
    /// The cancel flag stopped it.
    Cancelled,
}

/// The operations the engine needs from ds4. A core holds one model and one
/// session.
pub trait Ds4Core: Send {
    /// Tokens of a chat prompt (`system` optional) up to the assistant turn.
    ///
    /// # Errors
    /// When ds4 cannot render the prompt.
    fn encode_chat(&mut self, system: Option<&str>, prompt: &str) -> Result<Vec<i32>>;
    /// Bring the session to exactly `tokens` (ds4 reuses a common prefix).
    /// `cancel` is checked while it runs.
    ///
    /// # Errors
    /// When ds4 fails the prefill.
    fn prefill(&mut self, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill>;
    /// The next token from the session's logits. `temperature <= 0` is argmax.
    fn sample(&mut self, temperature: f32, top_p: f32, min_p: f32, rng: &mut u64) -> i32;
    /// Feed `token` back and advance one position.
    ///
    /// # Errors
    /// When ds4 fails the step.
    fn eval(&mut self, token: i32) -> Result<()>;
    /// Whether `token` ends the reply.
    fn is_stop(&self, token: i32) -> bool;
    /// The bytes of `token`'s text (a piece may end inside a UTF-8 character).
    fn token_bytes(&self, token: i32) -> Vec<u8>;
    /// Tokens in the session now.
    fn position(&self) -> usize;
    /// Context size of the session.
    fn capacity(&self) -> usize;
}

/// One request.
#[derive(Debug, Clone, PartialEq)]
pub struct Ds4Request {
    /// System prompt, if any.
    pub system: Option<String>,
    /// The user turn.
    pub prompt: String,
    /// Most tokens to generate.
    pub max_tokens: u32,
    /// Sampling temperature; `0` is greedy.
    pub temperature: f32,
    /// Nucleus mass.
    pub top_p: f32,
    /// Minimum probability relative to the best token.
    pub min_p: f32,
    /// RNG seed; `0` picks one from the clock.
    pub seed: u64,
}

impl Default for Ds4Request {
    fn default() -> Self {
        Self {
            system: None,
            prompt: String::new(),
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.05,
            seed: 0,
        }
    }
}

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its reply.
    Stop,
    /// `max_tokens` or the context ran out.
    Length,
    /// The caller cancelled.
    Cancelled,
}

/// What a request produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Ds4Output {
    /// The reply text.
    pub text: String,
    /// Tokens in the rendered prompt.
    pub prompt_tokens: usize,
    /// Tokens generated (a stop token is not counted).
    pub completion_tokens: usize,
    /// Why it ended.
    pub finish: Finish,
    /// Seconds spent on the prompt.
    pub prefill_secs: f64,
    /// Seconds spent generating.
    pub decode_secs: f64,
}

impl Ds4Output {
    /// Prompt tokens per second.
    #[must_use]
    pub fn prefill_tokens_per_second(&self) -> f64 {
        rate(self.prompt_tokens, self.prefill_secs)
    }

    /// Generated tokens per second.
    #[must_use]
    pub fn decode_tokens_per_second(&self) -> f64 {
        rate(self.completion_tokens, self.decode_secs)
    }
}

#[allow(clippy::cast_precision_loss)]
fn rate(tokens: usize, secs: f64) -> f64 {
    if secs > 0.0 {
        tokens as f64 / secs
    } else {
        0.0
    }
}

/// Holds back the bytes of an unfinished UTF-8 character until it completes.
#[derive(Debug, Default)]
struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) if e.error_len().is_none() => {
                // the tail is an incomplete character: wait for the rest
                let ok = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..ok]).into_owned();
                self.pending.drain(..ok);
                out
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                out
            }
        }
    }

    fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// The ds4 engine. One session, one request at a time: a call made while
/// another runs is refused with [`Ds4Error::Busy`], never queued behind a
/// request that can take minutes.
#[derive(Debug)]
pub struct Ds4Engine<C: Ds4Core> {
    core: Mutex<C>,
}

impl<C: Ds4Core> Ds4Engine<C> {
    /// An engine over `core`.
    pub fn new(core: C) -> Self {
        Self {
            core: Mutex::new(core),
        }
    }

    /// Whether a request is running now.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        matches!(
            self.core.try_lock(),
            Err(std::sync::TryLockError::WouldBlock)
        )
    }

    /// Run `request`, passing each piece of reply text to `on_text` as it is
    /// generated. Setting `cancel` stops the prefill or the next step.
    ///
    /// # Errors
    /// [`Ds4Error::Busy`] while another request runs;
    /// [`Ds4Error::PromptTooLong`]; ds4's own failures.
    pub fn generate(
        &self,
        request: &Ds4Request,
        cancel: &AtomicBool,
        mut on_text: impl FnMut(&str),
    ) -> Result<Ds4Output> {
        let mut core = match self.core.try_lock() {
            Ok(c) => c,
            Err(std::sync::TryLockError::WouldBlock) => return Err(Ds4Error::Busy),
            // a panic in an earlier request must not wedge the engine; ds4
            // re-syncs the session from the prompt at the next prefill
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        };
        let tokens = core.encode_chat(request.system.as_deref(), &request.prompt)?;
        let capacity = core.capacity();
        if tokens.len() >= capacity {
            return Err(Ds4Error::PromptTooLong {
                tokens: tokens.len(),
                context: capacity,
            });
        }
        let started = Instant::now();
        let prefilled = core.prefill(&tokens, cancel)?;
        let prefill_secs = started.elapsed().as_secs_f64();
        let mut out = Ds4Output {
            text: String::new(),
            prompt_tokens: tokens.len(),
            completion_tokens: 0,
            finish: Finish::Length,
            prefill_secs,
            decode_secs: 0.0,
        };
        if prefilled == Prefill::Cancelled {
            out.finish = Finish::Cancelled;
            return Ok(out);
        }
        let room = capacity.saturating_sub(core.position()).saturating_sub(1);
        let limit = room.min(request.max_tokens as usize);
        let mut rng = if request.seed == 0 {
            clock_seed()
        } else {
            request.seed
        };
        let mut text = Utf8Stream::default();
        let decode = Instant::now();
        while out.completion_tokens < limit {
            if cancel.load(Ordering::Relaxed) {
                out.finish = Finish::Cancelled;
                break;
            }
            let token = core.sample(request.temperature, request.top_p, request.min_p, &mut rng);
            if core.is_stop(token) {
                out.finish = Finish::Stop;
                break;
            }
            out.completion_tokens += 1;
            let piece = text.push(&core.token_bytes(token));
            if !piece.is_empty() {
                on_text(&piece);
                out.text.push_str(&piece);
            }
            if out.completion_tokens >= limit {
                break;
            }
            core.eval(token)?;
        }
        let rest = text.finish();
        if !rest.is_empty() {
            on_text(&rest);
            out.text.push_str(&rest);
        }
        out.decode_secs = decode.elapsed().as_secs_f64();
        Ok(out)
    }
}

fn clock_seed() -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos());
    #[allow(clippy::cast_possible_truncation)]
    let s = (t as u64) ^ (u64::from(std::process::id()) << 32);
    s.max(1)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc;

    use super::*;

    /// A model that replies with a fixed token script, one byte string per
    /// token; token 0 is the stop token.
    struct Script {
        prompt: Vec<i32>,
        reply: Vec<Vec<u8>>,
        cursor: usize,
        pos: usize,
        cap: usize,
        gate: Option<mpsc::Receiver<()>>,
        prefill_calls: usize,
        seen_prompt: Vec<i32>,
    }

    impl Script {
        fn new(reply: &[&[u8]]) -> Self {
            Self {
                prompt: vec![5, 6, 7],
                reply: reply.iter().map(|b| b.to_vec()).collect(),
                cursor: 0,
                pos: 0,
                cap: 64,
                gate: None,
                prefill_calls: 0,
                seen_prompt: Vec::new(),
            }
        }
    }

    impl Ds4Core for Script {
        fn encode_chat(&mut self, _: Option<&str>, _: &str) -> Result<Vec<i32>> {
            Ok(self.prompt.clone())
        }
        fn prefill(&mut self, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill> {
            self.prefill_calls += 1;
            self.seen_prompt = tokens.to_vec();
            if let Some(g) = &self.gate {
                let _ = g.recv();
            }
            if cancel.load(Ordering::Relaxed) {
                return Ok(Prefill::Cancelled);
            }
            self.pos = tokens.len();
            Ok(Prefill::Done)
        }
        fn sample(&mut self, _: f32, _: f32, _: f32, _: &mut u64) -> i32 {
            // token ids are 1.. for reply pieces, 0 after the script ends
            if self.cursor < self.reply.len() {
                i32::try_from(self.cursor + 1).unwrap()
            } else {
                0
            }
        }
        fn eval(&mut self, _: i32) -> Result<()> {
            self.cursor += 1;
            self.pos += 1;
            Ok(())
        }
        fn is_stop(&self, token: i32) -> bool {
            token == 0
        }
        fn token_bytes(&self, token: i32) -> Vec<u8> {
            self.reply[usize::try_from(token).unwrap() - 1].clone()
        }
        fn position(&self) -> usize {
            self.pos
        }
        fn capacity(&self) -> usize {
            self.cap
        }
    }

    fn request(max: u32) -> Ds4Request {
        Ds4Request {
            prompt: "hi".into(),
            max_tokens: max,
            ..Ds4Request::default()
        }
    }

    #[test]
    fn a_reply_streams_and_counts() {
        let e = Ds4Engine::new(Script::new(&[b"Lis", b"bon", b"."]));
        let mut pieces = Vec::new();
        let out = e
            .generate(&request(16), &AtomicBool::new(false), |p| {
                pieces.push(p.to_string())
            })
            .unwrap();
        assert_eq!(pieces, ["Lis", "bon", "."]);
        assert_eq!(out.text, "Lisbon.");
        assert_eq!((out.prompt_tokens, out.completion_tokens), (3, 3));
        assert_eq!(out.finish, Finish::Stop);
        assert!(!e.is_busy());
    }

    #[test]
    fn max_tokens_ends_the_reply_with_length() {
        let e = Ds4Engine::new(Script::new(&[b"a", b"b", b"c", b"d"]));
        let out = e
            .generate(&request(2), &AtomicBool::new(false), |_| {})
            .unwrap();
        assert_eq!(
            (out.text.as_str(), out.completion_tokens, out.finish),
            ("ab", 2, Finish::Length)
        );
    }

    #[test]
    fn the_context_bounds_the_reply() {
        let reply: Vec<&[u8]> = vec![b"a"; 100];
        let mut s = Script::new(&reply);
        s.cap = 6; // prompt of 3 leaves room for 2 tokens
        let e = Ds4Engine::new(s);
        let out = e
            .generate(&request(50), &AtomicBool::new(false), |_| {})
            .unwrap();
        assert_eq!((out.completion_tokens, out.finish), (2, Finish::Length));
    }

    #[test]
    fn a_prompt_that_fills_the_context_is_refused() {
        let mut s = Script::new(&[b"a"]);
        s.cap = 3;
        let e = Ds4Engine::new(s);
        let err = e
            .generate(&request(4), &AtomicBool::new(false), |_| {})
            .unwrap_err();
        assert!(
            matches!(
                err,
                Ds4Error::PromptTooLong {
                    tokens: 3,
                    context: 3
                }
            ),
            "{err}"
        );
    }

    #[test]
    fn a_character_split_across_tokens_is_emitted_whole() {
        // U+00E9 is C3 A9; U+1F600 is F0 9F 98 80
        let e = Ds4Engine::new(Script::new(&[b"caf\xC3", b"\xA9 \xF0\x9F", b"\x98\x80!"]));
        let mut pieces = Vec::new();
        let out = e
            .generate(&request(8), &AtomicBool::new(false), |p| {
                pieces.push(p.to_string())
            })
            .unwrap();
        assert_eq!(out.text, "caf\u{e9} \u{1F600}!");
        assert!(pieces.iter().all(|p| !p.contains('\u{FFFD}')), "{pieces:?}");
    }

    #[test]
    fn cancelling_before_the_prefill_ends_returns_what_there_is() {
        let e = Ds4Engine::new(Script::new(&[b"a", b"b"]));
        let cancel = AtomicBool::new(true);
        let out = e
            .generate(&request(8), &cancel, |_| {
                panic!("no text after a cancelled prefill")
            })
            .unwrap();
        assert_eq!(
            (out.finish, out.completion_tokens, out.prompt_tokens),
            (Finish::Cancelled, 0, 3)
        );
    }

    #[test]
    fn cancelling_mid_reply_stops_at_the_next_step() {
        let e = Ds4Engine::new(Script::new(&[b"a", b"b", b"c", b"d"]));
        let cancel = AtomicBool::new(false);
        let mut n = 0;
        let out = e
            .generate(&request(8), &cancel, |_| {
                n += 1;
                if n == 2 {
                    cancel.store(true, Ordering::Relaxed);
                }
            })
            .unwrap();
        assert_eq!(
            (out.text.as_str(), out.finish, out.completion_tokens),
            ("ab", Finish::Cancelled, 2)
        );
    }

    #[test]
    fn a_second_request_while_one_runs_is_refused_not_queued() {
        let (release, gate) = mpsc::channel();
        let mut s = Script::new(&[b"a"]);
        s.gate = Some(gate);
        let e = Arc::new(Ds4Engine::new(s));
        let first = {
            let e = Arc::clone(&e);
            std::thread::spawn(move || e.generate(&request(4), &AtomicBool::new(false), |_| {}))
        };
        while !e.is_busy() {
            std::thread::yield_now();
        }
        let err = e
            .generate(&request(4), &AtomicBool::new(false), |_| {})
            .unwrap_err();
        assert!(matches!(err, Ds4Error::Busy), "{err}");
        release.send(()).unwrap();
        assert_eq!(first.join().unwrap().unwrap().text, "a");
        assert!(!e.is_busy());
    }

    #[test]
    fn the_session_serves_request_after_request() {
        let e = Ds4Engine::new(Script::new(&[b"a"]));
        for _ in 0..2 {
            // the script restarts its reply each time
            let out = e
                .generate(&request(4), &AtomicBool::new(false), |_| {})
                .unwrap();
            assert_eq!(out.prompt_tokens, 3);
            e.core.lock().unwrap().cursor = 0;
        }
        assert_eq!(e.core.lock().unwrap().prefill_calls, 2);
    }

    #[test]
    fn rates_are_zero_without_time() {
        let o = Ds4Output {
            text: String::new(),
            prompt_tokens: 9,
            completion_tokens: 3,
            finish: Finish::Stop,
            prefill_secs: 2.0,
            decode_secs: 0.0,
        };
        assert!((o.prefill_tokens_per_second() - 4.5).abs() < 1e-9);
        assert!(o.decode_tokens_per_second().abs() < 1e-9);
    }
}
