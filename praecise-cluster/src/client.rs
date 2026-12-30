use super::{
    Allow, Device, Engine, Hello, Output, Phase, Receipt, Request, Task, receipt,
    wire::{self, Call, Reply},
};
use anyhow::{Context, Result, anyhow, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::BufReader;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

/// A worker slot. Program and profile are operator-controlled absolute paths.
/// `peak_mib` reserves space for the entire job, including scratch and KV.
/// Nodes sharing a physical memory pool must share a pool name.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct Node {
    pub name: String,
    pub pool: String,
    #[serde(default)]
    pub ssh: Option<String>,
    pub program: String,
    pub profile: String,
    pub model: String,
    pub revision: String,
    pub engine: Engine,
    pub device: Device,
    pub peak_mib: u64,
    #[serde(default)]
    pub public_key: Option<String>,
    #[serde(default)]
    pub economics: Economics,
    #[serde(default)]
    pub context: Option<u32>,
    pub ms_per_unit: f64,
    #[serde(default)]
    pub startup_ms: u32,
    #[serde(default)]
    pub roundtrip_ms: u32,
    #[serde(default)]
    pub max_units: Option<f64>,
}

/// Static memory reservations prevent concurrent residency from exceeding the
/// declared pool budget. No model loads during plan parsing.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct Plan {
    pub pools_mib: std::collections::BTreeMap<String, u64>,
    pub nodes: Vec<Node>,
    pub timeout_seconds: u64,
    pub max_transfer_mib: usize,
    #[serde(default = "margin")]
    pub spill_margin_ms: u32,
}

/// End-to-end timings for one stage, in microseconds.
#[allow(missing_docs)]
#[derive(Debug, Serialize)]
pub struct Timing {
    pub node: String,
    pub phase: Phase,
    pub device: Device,
    pub cold: bool,
    pub ready_us: u64,
    pub worker_us: u64,
    pub elapsed_us: u64,
    pub resident_bytes: u64,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub receipt: Option<Receipt>,
    pub billed_micros: Option<u64>,
}
/// The final result and the measurements for the route that produced it.
#[allow(missing_docs)]
#[derive(Debug)]
pub struct Run {
    pub output: Output,
    pub quote: Quote,
    pub attempts: Vec<Aborted>,
    pub stages: Vec<Timing>,
    pub elapsed_us: u64,
    pub first_token_us: Option<u64>,
}

fn margin() -> u32 {
    10
}

/// Calibrated rates. Price is in millionths of the operator's currency per
/// second of occupation. Wattage is an estimate, never a power meter reading.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[allow(missing_docs)]
#[serde(default, deny_unknown_fields)]
pub struct Economics {
    pub micros_per_second: Option<u64>,
    pub watts: Option<u32>,
    pub prefill_tps: Option<u32>,
    pub p95_token_ms: Option<u32>,
    pub transfer_mib_s: Option<u32>,
    pub kv_bytes_per_token: Option<u32>,
}

/// How to rank workers that already meet the request's constraints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueuePreference {
    /// Minimize predicted completion time, including outstanding reservations.
    #[default]
    EstimatedFinish,
    /// Use a free slot before queuing on a busy one in the same preference class.
    IdleFirst,
}

/// Constraints are applied before any request bytes are sent. The price
/// ceiling applies to the estimate. Runtime and network deadlines are enforced
/// separately. Remote trust is pinned to each operator-supplied key.
#[allow(missing_docs)]
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Policy {
    pub deadline_ms: Option<u32>,
    pub max_quote_micros: Option<u64>,
    pub max_joules: Option<u64>,
    pub require_signed: bool,
    pub prompt_tokens: Option<u32>,
    pub retry_once: bool,
    pub prefer_cost: bool,
    /// Defaults to estimated finish. Idle-first is useful for deep queues.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue: Option<QueuePreference>,
    /// Opt in to a signed peer competing with queued local short work.
    /// Sets a minimum time advantage in addition to the plan's floor.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub busy_spill_margin_ms: Option<u32>,
    /// Optional narrower trust boundary, including on retries.
    pub allowed_nodes: Option<Vec<String>>,
}

/// A dry-run admission estimate, without a reservation.
#[allow(missing_docs)]
#[derive(Clone, Debug, Default, Serialize)]
pub struct Quote {
    pub nodes: Vec<String>,
    pub first_token_ms: f64,
    pub elapsed_ms: f64,
    pub cost_micros: Option<u64>,
    pub energy_joules: Option<f64>,
}

/// Sanitized runtime measurements. No path, prompt or address is logged.
#[allow(missing_docs)]
#[derive(Clone, Debug, Serialize)]
pub struct Telemetry {
    pub node: String,
    pub pending: u32,
    /// Sum of service estimates for outstanding stages including active work.
    pub queued_ms: f64,
    pub warm: bool,
    pub healthy: bool,
    pub available_bytes: Option<u64>,
    pub transport_ms: Option<f64>,
    pub p95_token_ms: Option<f64>,
    pub measured_mib_s: Option<f64>,
    pub active_prefill_tokens: u64,
    pub active_decode_slots: u32,
    pub device: Device,
    pub remote: bool,
    pub pinned: bool,
    pub prefill_tps: Option<f64>,
    pub long_prefill_tps: Option<f64>,
}

/// Terminal failure after dispatch. The caller can distinguish a partial
/// stream from an unstarted request, including in an error returned by Rust.
#[allow(missing_docs)]
#[derive(Clone, Debug, Serialize, thiserror::Error)]
#[error("worker {node} aborted during {phase:?} after {pieces} emitted pieces ({reason})")]
pub struct Aborted {
    pub node: String,
    pub phase: Phase,
    pub pieces: u32,
    pub elapsed_us: u64,
    pub reason: String,
    pub billed_micros: Option<u64>,
}

struct Session {
    child: Arc<Mutex<Child>>,
    reader: BufReader<ChildStdout>,
    writer: ChildStdin,
    hello: Option<Hello>,
}
fn lock<T>(v: &Mutex<T>) -> MutexGuard<'_, T> {
    v.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
impl Drop for Session {
    fn drop(&mut self) {
        let mut child = lock(&self.child);
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn safe_path(s: &str) -> bool {
    s.starts_with('/')
        && s.len() <= 1024
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"/._-".contains(&c))
        && !s.split('/').any(|p| p == "..")
}
fn alias(s: &str) -> bool {
    s.len() <= 128
        && s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

impl Session {
    fn start(n: &Node) -> Result<Self> {
        let mut cmd = if let Some(h) = &n.ssh {
            let mut ssh = Command::new("ssh");
            ssh.args([
                "-T",
                "-oBatchMode=yes",
                "-oStrictHostKeyChecking=yes",
                "-oForwardAgent=no",
                "-oClearAllForwardings=yes",
                "-oForwardX11=no",
                "-oConnectTimeout=10",
                "-oServerAliveInterval=15",
                "-oServerAliveCountMax=2",
                "--",
                h,
                &n.program,
            ]);
            ssh
        } else {
            Command::new(&n.program)
        };
        let mut child = cmd
            .arg(&n.profile)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        Ok(Self {
            reader: BufReader::new(child.stdout.take().context("missing worker output")?),
            writer: child.stdin.take().context("missing worker input")?,
            child: Arc::new(Mutex::new(child)),
            hello: None,
        })
    }
    fn exchange(
        &mut self,
        n: &Node,
        call: &Call,
        body: &[u8],
        limit: usize,
        timeout: Duration,
        stall: Option<Duration>,
        piece: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<(Reply, Vec<u8>, u64, usize)> {
        let (end, deadline) = mpsc::channel::<()>();
        let child = Arc::clone(&self.child);
        let watchdog = std::thread::Builder::new().spawn(move || {
            let expiry = Instant::now() + timeout;
            let mut next = timeout;
            loop {
                match deadline.recv_timeout(next) {
                    Ok(()) => {
                        let left = expiry.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            break;
                        }
                        next = left.min(stall.unwrap_or(left));
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return false,
                    Err(mpsc::RecvTimeoutError::Timeout) => break,
                }
            }
            let _ = lock(&child).kill();
            true
        })?;
        let result = (|| {
            let start = Instant::now();
            if self.hello.is_none() {
                let (h, _) =
                    wire::read::<Hello>(&mut self.reader, 0)?.context("worker failed to start")?;
                ensure!(
                    h.revision == n.revision
                        && h.model == n.model
                        && h.engine == n.engine
                        && h.device == n.device,
                    "worker identity, backend or revision mismatch"
                );
                ensure!(
                    h.resident_bytes <= n.peak_mib << 20,
                    "worker exceeds declared reservation"
                );
                ensure!(
                    n.public_key.is_none() || n.public_key == h.public_key,
                    "unexpected worker key"
                );
                ensure!(
                    n.context.is_none_or(|v| h.context >= v),
                    "worker context is smaller than advertised"
                );
                ensure!(
                    h.available_bytes == 0
                        || h.available_bytes >= (n.peak_mib << 20).saturating_sub(h.resident_bytes),
                    "insufficient live memory"
                );
                self.hello = Some(h);
            }
            let ready = start.elapsed().as_micros() as u64;
            wire::write(&mut self.writer, call, body)?;
            let mut expected = if call.sign {
                Some(Receipt::begin(
                    self.hello.as_ref().context("missing worker")?,
                    call.phase,
                    &call.task,
                    body,
                    call.challenge.clone(),
                    call.previous.clone(),
                )?)
            } else {
                None
            };
            let mut held: Vec<Vec<u8>> = Vec::new();
            let mut stream = Sha256::new();
            let mut used = 0;
            let mut remaining = match call.task {
                Task::Text { tokens, .. } if call.phase != Phase::Prefill => tokens,
                _ => 0,
            };
            loop {
                let (r, out) = wire::read::<Reply>(&mut self.reader, limit - used)?
                    .context("worker disconnected")?;
                used += out.len();
                if !r.piece {
                    ensure!(r.ok, "job rejected");
                    if let Some(ref mut expected) = expected {
                        let signed = r.receipt.as_ref().context("missing signature")?;
                        signed.verify(n.public_key.as_deref().context("key required")?)?;
                        expected.finish(&r.value, &out, stream, r.compute_us)?;
                        expected.signature.clone_from(&signed.signature);
                        ensure!(signed == expected, "signed result mismatch");
                        for part in held {
                            piece(&part)?;
                        }
                    } else {
                        ensure!(r.receipt.is_none(), "unexpected receipt");
                    }
                    break Ok((r, out, ready, used));
                }
                ensure!(
                    r.ok && remaining > 0 && !out.is_empty() && out.len() <= 4096,
                    "invalid stream"
                );
                remaining -= 1;
                let _ = end.send(());
                if call.sign {
                    stream.update(&out);
                    held.push(out);
                } else {
                    piece(&out)?;
                }
            }
        })();
        drop(end);
        ensure!(
            !watchdog
                .join()
                .map_err(|_| anyhow!("worker watchdog failed"))?,
            "worker deadline exceeded"
        );
        result
    }
}

#[derive(Default)]
struct State {
    cost: [Option<f64>; 7],
    warm: bool,
    pending: u32,
    queued_ms: f64,
    failed_at: Option<Instant>,
    failures: u32,
    memory: Option<(Instant, u64, u64)>,
    transport: Option<f64>,
    bandwidth: Option<f64>,
    rates: std::collections::VecDeque<f64>,
    prefill: u64,
    decoding: u32,
    prefill_tps: [Option<f64>; 2],
}
impl State {
    fn healthy(&self) -> bool {
        self.failed_at
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(1u64 << self.failures.min(6)))
    }
    fn p95(&self) -> Option<f64> {
        if self.rates.is_empty() {
            return None;
        }
        let mut v = self.rates.iter().copied().collect::<Vec<_>>();
        v.sort_by(f64::total_cmp);
        Some(v[(v.len() * 95).div_ceil(100) - 1])
    }
    fn free(&self) -> Option<u64> {
        self.memory
            .filter(|(at, _, _)| at.elapsed() < Duration::from_secs(30))
            .map(|(_, free, res)| free.saturating_add(res))
    }
}
fn charge(ms: f64, rate: Option<u64>) -> Option<u64> {
    rate.map(|v| (ms * v as f64 / 1000.).ceil() as u64)
}
fn input_tokens(r: &Request) -> u32 {
    r.policy.prompt_tokens.unwrap_or_else(|| match &r.task {
        Task::Text { prompt, .. } => prompt.len().div_ceil(4) as u32,
        _ => 0,
    })
}
fn smooth(rate: Option<f64>, v: f64) -> f64 {
    rate.map_or(v, |old| old * 0.75 + v * 0.25)
}
type Candidate = (
    (u8, u64, bool, f64),
    usize,
    f64,
    f64,
    f64,
    Option<u64>,
    Option<f64>,
);
type Route = Vec<(usize, Phase, f64)>;
/// Concurrent callers share a resident child per node. A retry requires explicit consent.
pub struct Cluster {
    plan: Plan,
    state: Mutex<Vec<State>>,
    sessions: Vec<Mutex<Option<Session>>>,
}
impl std::fmt::Debug for Cluster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cluster")
            .field("nodes", &self.sessions.len())
            .finish_non_exhaustive()
    }
}

impl Cluster {
    /// Validate the complete plan before starting any child process.
    ///
    /// # Errors
    /// Invalid profiles, unapproved destinations or overcommitted memory.
    pub fn open(plan: Plan, allow: &Allow) -> Result<Self> {
        ensure!(
            (1..=86400).contains(&plan.timeout_seconds)
                && (1..=512).contains(&plan.max_transfer_mib),
            "invalid timeout or transfer budget"
        );
        ensure!(
            (1..=128).contains(&plan.nodes.len()),
            "invalid worker count"
        );
        let mut left = plan.pools_mib.clone();
        for mb in left.values_mut() {
            *mb = mb.saturating_mul(85) / 100;
        }
        let mut names = std::collections::BTreeSet::new();
        let mut models = std::collections::BTreeMap::new();
        for n in &plan.nodes {
            ensure!(
                alias(&n.name) && names.insert(&n.name) && !n.model.is_empty(),
                "invalid or duplicate worker name"
            );
            ensure!(
                n.public_key
                    .as_ref()
                    .is_none_or(|s| s.len() == 64 && hex::decode(s).is_ok()),
                "invalid public key"
            );
            ensure!(
                n.economics.kv_bytes_per_token != Some(0)
                    && n.economics.prefill_tps != Some(0)
                    && n.economics.transfer_mib_s != Some(0)
                    && n.economics.p95_token_ms != Some(0),
                "invalid calibration"
            );
            ensure!(
                safe_path(&n.program) && safe_path(&n.profile),
                "use absolute worker and profile paths"
            );
            ensure!(
                n.revision.len() == 64 && n.revision.bytes().all(|c| c.is_ascii_hexdigit()),
                "expected SHA-256 revision"
            );
            ensure!(
                models
                    .insert(&n.model, &n.revision)
                    .is_none_or(|x| *x == n.revision),
                "model revisions disagree"
            );
            ensure!(
                n.ms_per_unit.is_finite()
                    && (0.000_001..=1e9).contains(&n.ms_per_unit)
                    && n.max_units.is_none_or(|v| v > 0. && v.is_finite()),
                "invalid cost or work limit"
            );
            ensure!(
                (1..=1 << 30).contains(&n.peak_mib),
                "invalid memory reservation"
            );
            let pool = left.get_mut(&n.pool).context("unknown memory pool")?;
            *pool = pool
                .checked_sub(n.peak_mib)
                .context("memory pool overcommitted")?;
            if let Some(h) = &n.ssh {
                ensure!(
                    alias(h) && allow.permits(h),
                    "unapproved worker destination"
                );
            }
            ensure!(
                (n.engine == Engine::Experts) == (n.device == Device::Router),
                "invalid expert router"
            );
        }
        let count = plan.nodes.len();
        Ok(Self {
            plan,
            state: Mutex::new((0..count).map(|_| State::default()).collect()),
            sessions: (0..count).map(|_| Mutex::new(None)).collect(),
        })
    }
    /// Inspect live queue, timing, memory and circuit breaker state.
    #[must_use]
    pub fn telemetry(&self) -> Vec<Telemetry> {
        let state = lock(&self.state);
        self.plan
            .nodes
            .iter()
            .zip(state.iter())
            .map(|(n, s)| Telemetry {
                node: n.name.clone(),
                pending: s.pending,
                queued_ms: s.queued_ms,
                warm: s.warm,
                healthy: s.healthy(),
                available_bytes: s
                    .memory
                    .filter(|(t, _, _)| t.elapsed() < Duration::from_secs(30))
                    .map(|(_, b, _)| b),
                transport_ms: s.transport,
                p95_token_ms: s.p95(),
                measured_mib_s: s.bandwidth,
                active_prefill_tokens: s.prefill,
                active_decode_slots: s.decoding,
                device: n.device,
                remote: n.ssh.is_some() || n.engine == Engine::Experts,
                pinned: n.public_key.is_some(),
                prefill_tps: s.prefill_tps[0],
                long_prefill_tps: s.prefill_tps[1],
            })
            .collect()
    }
    /// Quote the current route without starting workers or sending prompts.
    ///
    /// # Errors
    /// No eligible route within the requested trust, memory and time constraints.
    pub fn quote(&self, req: &Request) -> Result<Quote> {
        self.quote_with_input_len(req, 0)
    }

    /// Include the size of an RGB or RGBA attachment without reading its contents.
    ///
    /// # Errors
    /// Invalid shape, transfer size or placement.
    pub fn quote_with_input_len(&self, req: &Request, bytes: usize) -> Result<Quote> {
        self.plan_request(req, &mut lock(&self.state), false, bytes)
            .map(|p| p.0)
    }

    fn plan_request(
        &self,
        req: &Request,
        state: &mut [State],
        reserve: bool,
        input_len: usize,
    ) -> Result<(Quote, Route)> {
        req.task.validate()?;
        let limit =
            (self.plan.max_transfer_mib << 20).min(req.max_transfer_bytes.unwrap_or(usize::MAX));
        ensure!(input_len <= limit, "input exceeds transfer limit");
        match &req.task {
            Task::Image { width, height, .. } => ensure!(
                input_len == 0 || input_len == *width as usize * *height as usize * 3,
                "incorrect RGB input length"
            ),
            Task::Mesh { width, height, .. } => ensure!(
                input_len == *width as usize * *height as usize * 4,
                "incorrect RGBA input length"
            ),
            Task::Decide { request } => {
                ensure!(input_len == 0, "unexpected input bytes");
                praecise_runtime::decide::DecideRequest::parse(&request.to_string())
                    .map_err(|_| anyhow!("invalid decision request"))?;
            }
            _ => ensure!(input_len == 0, "unexpected input bytes"),
        }
        if req.route.len() > 1
            || matches!(
                req.task,
                Task::Image { .. } | Task::Mesh { .. } | Task::Video { .. }
            )
        {
            ensure!(limit > 0, "binary result requires a transfer budget");
        }
        ensure!(
            serde_json::to_vec(&req.task)?.len() + 512 <= wire::MAX_HEADER,
            "request too large"
        );
        let phases: &[Phase] = match (req.route.len(), &req.task) {
            (0 | 1, _) => &[Phase::Whole],
            (2, Task::Text { .. }) => &[Phase::Prefill, Phase::Decode],
            (3, Task::Video { .. }) => &[Phase::Encode, Phase::Denoise, Phase::Render],
            _ => anyhow::bail!("unsupported stage sequence"),
        };
        let (k, units) = req.task.cost();
        let prompt = input_tokens(req);
        let short = matches!(
            req.task,
            Task::Decide { .. } | Task::Text { tokens: 0..=64, .. }
        ) && prompt <= 512;
        let mut quote = Quote {
            cost_micros: Some(0),
            energy_joules: Some(0.),
            ..Default::default()
        };
        let mut path = Vec::new();
        let mut handoff = 0u64;
        for (j, &phase) in phases.iter().enumerate() {
            let mut best: Option<Candidate> = None;
            for (i, n) in self.plan.nodes.iter().enumerate() {
                let s = &state[i];
                let remote = n.ssh.is_some() || n.engine == Engine::Experts;
                if !s.healthy()
                    || s.pending >= 32
                    || n.model != req.model
                    || !req.task.supports(n.engine, phase)
                    || req
                        .policy
                        .allowed_nodes
                        .as_ref()
                        .is_some_and(|ids| !ids.contains(&n.name))
                    || (!req.remote && remote)
                    || req.route.get(j).is_some_and(|t| t != &n.name)
                    || (req.policy.require_signed && n.public_key.is_none())
                    || n.max_units.is_some_and(|max| units > max)
                    || s.free().is_some_and(|mem| mem < (n.peak_mib << 20))
                {
                    continue;
                }
                let startup = if s.warm || s.pending > 0 {
                    0.
                } else {
                    f64::from(n.startup_ms)
                };
                let link = s.transport.unwrap_or(2. * f64::from(n.roundtrip_ms));
                let pre = f64::from(prompt) * 1000.
                    / s.prefill_tps[usize::from(prompt > 512)]
                        .unwrap_or_else(|| f64::from(n.economics.prefill_tps.unwrap_or(2500)));
                let bytes = match phase {
                    Phase::Prefill => {
                        u64::from(prompt.saturating_sub(1))
                            * u64::from(n.economics.kv_bytes_per_token.unwrap_or(0))
                    }
                    Phase::Decode => handoff,
                    _ => input_len as u64,
                };
                if bytes
                    > (self.plan.max_transfer_mib << 20)
                        .min(req.max_transfer_bytes.unwrap_or(usize::MAX))
                        as u64
                {
                    continue;
                }
                let rate = s.cost[k].unwrap_or(n.ms_per_unit);
                let mut first = startup + link;
                if let Some(bw) = s
                    .bandwidth
                    .or_else(|| n.economics.transfer_mib_s.map(f64::from))
                {
                    first += bytes as f64 / 1048.576 / bw;
                }
                let mut service = first;
                if let Task::Text { tokens, .. } = req.task {
                    if n.context
                        .is_some_and(|ctx| prompt.saturating_add(tokens) > ctx)
                    {
                        continue;
                    }
                    if phase != Phase::Decode {
                        first += pre;
                        service += pre;
                    }
                    if phase != Phase::Prefill {
                        first += rate;
                        service += f64::from(tokens) * rate;
                    }
                } else {
                    service += units * rate;
                    first = service;
                }
                let ttl = quote.elapsed_ms + s.queued_ms + service;
                let price = quote
                    .cost_micros
                    .zip(charge(service, n.economics.micros_per_second))
                    .map(|(x, y)| x.saturating_add(y));
                let joules = quote
                    .energy_joules
                    .zip(n.economics.watts)
                    .map(|(x, y)| x + service * f64::from(y) / 1000.);
                if ttl > self.plan.timeout_seconds as f64 * 1000.
                    || req.policy.deadline_ms.is_some_and(|d| ttl > f64::from(d))
                    || req
                        .policy
                        .max_quote_micros
                        .is_some_and(|max| price.is_none_or(|p| p > max))
                    || req
                        .policy
                        .max_joules
                        .is_some_and(|max| joules.is_none_or(|p| p > max as f64))
                {
                    continue;
                }
                let mut score = ttl;
                if remote {
                    let mut margin = self.plan.spill_margin_ms;
                    if short && !req.policy.prefer_cost {
                        margin = margin.max(req.policy.busy_spill_margin_ms.unwrap_or(0));
                    }
                    score += f64::from(margin);
                }
                // Keep an idle local slot first for short requests. A signed
                // peer can compete with *queued* local work only on opt-in.
                let priority = if !short || req.policy.prefer_cost {
                    0
                } else if req.policy.busy_spill_margin_ms.is_none() {
                    u8::from(remote)
                } else if remote {
                    if n.public_key.is_some() { 1 } else { 2 }
                } else {
                    u8::from(s.pending != 0)
                };
                let key = (
                    priority,
                    if req.policy.prefer_cost {
                        price.unwrap_or(u64::MAX)
                    } else {
                        0
                    },
                    // A queued local short job must still beat a peer when
                    // the measured advantage falls below the requested floor.
                    req.policy.queue == Some(QueuePreference::IdleFirst)
                        && !(short && req.policy.busy_spill_margin_ms.is_some())
                        && s.pending > 0,
                    score,
                );
                if best.as_ref().is_none_or(|(prev, ..)| key < *prev) {
                    best = Some((
                        key,
                        i,
                        service,
                        ttl,
                        quote.elapsed_ms + s.queued_ms + first,
                        price,
                        joules,
                    ));
                }
            }
            let (_, i, service, ttl, first, cost, energy) =
                best.context("admission refused: no eligible worker within budget")?;
            if phase == Phase::Prefill {
                handoff = u64::from(prompt.saturating_sub(1))
                    * u64::from(self.plan.nodes[i].economics.kv_bytes_per_token.unwrap_or(0));
            }
            quote.nodes.push(self.plan.nodes[i].name.clone());
            quote.elapsed_ms = ttl;
            quote.first_token_ms = if self.plan.nodes[i].public_key.is_some() {
                ttl
            } else {
                first
            };
            quote.cost_micros = cost;
            quote.energy_joules = energy;
            path.push((i, phase, service));
        }
        if reserve {
            for &(i, _, ms) in &path {
                state[i].pending += 1;
                state[i].queued_ms += ms;
            }
        }
        Ok((quote, path))
    }
    /// Run one job, reusing healthy workers.
    ///
    /// # Errors
    /// Refusals happen before dispatch. Transport failures include an [Aborted] record.
    pub fn run(&self, req: &Request, input: Vec<u8>) -> Result<Run> {
        self.stream(req, input, |_| Ok(()))
    }

    /// Stream plain token bytes. Signed jobs buffer pieces until verification.
    /// The callback must not re-enter this cluster. No retry after any emission.
    ///
    /// # Errors
    /// Placement, deadline, callback, worker or signature errors.
    pub fn stream(
        &self,
        req: &Request,
        input: Vec<u8>,
        mut piece: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<Run> {
        let start = Instant::now();
        let retry = req.policy.retry_once
            && req.route.is_empty()
            && matches!(
                req.task,
                Task::Decide { .. } | Task::Text { .. } | Task::Embed { .. }
            )
            && input.is_empty();
        let mut attempts = Vec::new();
        let mut request = req.clone();
        let mut input = input;
        loop {
            let result = self.attempt(&request, std::mem::take(&mut input), start, &mut piece);
            match result {
                Ok(mut r) => {
                    r.attempts = attempts;
                    return Ok(r);
                }
                Err(e) => {
                    let Some(a) = e.downcast_ref::<Aborted>() else {
                        return Err(e);
                    };
                    if !retry
                        || !attempts.is_empty()
                        || a.pieces > 0
                        || req.policy.max_joules.is_some()
                    {
                        return Err(e);
                    }
                    request.policy.deadline_ms = req
                        .policy
                        .deadline_ms
                        .map(|ms| ms.saturating_sub(start.elapsed().as_millis() as u32));
                    request.policy.max_quote_micros = req
                        .policy
                        .max_quote_micros
                        .map(|cap| cap.saturating_sub(a.billed_micros.unwrap_or(u64::MAX)));
                    if self.quote(&request).is_err() {
                        return Err(e);
                    }
                    attempts.push(a.clone());
                }
            }
        }
    }
    fn attempt(
        &self,
        req: &Request,
        mut input: Vec<u8>,
        start: Instant,
        piece: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<Run> {
        let mut limit =
            (self.plan.max_transfer_mib << 20).min(req.max_transfer_bytes.unwrap_or(usize::MAX));
        ensure!(input.len() <= limit, "input exceeds transfer limit");
        let attempt = Instant::now();
        let challenge = receipt::nonce()?;
        let (quote, path) = self.plan_request(req, &mut lock(&self.state), true, input.len())?;
        let mut reservations = Reservations {
            state: &self.state,
            path: &path,
        };
        let mut stages = Vec::new();
        let mut first_token_us = None;
        let mut previous = String::new();
        let mut value = serde_json::Value::Null;
        let mut pieces = 0;
        let mut gaps = Vec::new();
        let max = Duration::from_secs(self.plan.timeout_seconds).min(
            req.policy
                .deadline_ms
                .map_or(Duration::MAX, |m| Duration::from_millis(u64::from(m))),
        );
        for &(i, phase, _) in &path {
            let n = &self.plan.nodes[i];
            let mut slot = loop {
                ensure!(attempt.elapsed() < max, "queue deadline exceeded");
                match self.sessions[i].try_lock() {
                    Ok(g) => break g,
                    Err(std::sync::TryLockError::Poisoned(g)) => break g.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                }
            };
            let cold = slot.is_none();
            let begin = Instant::now();
            let call = Call {
                phase,
                task: req.task.clone(),
                challenge: challenge.clone(),
                previous: previous.clone(),
                sign: n.public_key.is_some(),
                limit,
            };
            let stall = {
                let mut all = lock(&self.state);
                let state = &mut all[i];
                ensure!(state.healthy(), "worker in backoff");
                state.prefill = u64::from(input_tokens(req));
                state.decoding =
                    u32::from(matches!(req.task, Task::Text { .. }) && phase != Phase::Prefill);
                n.economics
                    .p95_token_ms
                    .map(f64::from)
                    .or_else(|| state.p95().filter(|_| state.rates.len() >= 8))
                    .map(|ms| Duration::from_secs_f64((ms * 0.003).max(0.1)))
            };
            let mut emitted = false;
            let mut last_piece = None;
            let result = (|| -> Result<_> {
                if slot.is_none() {
                    *slot = Some(Session::start(n)?);
                }
                let s = slot.as_mut().context("worker startup failed")?;
                let (reply, payload, ready, used) = s.exchange(
                    n,
                    &call,
                    &input,
                    limit,
                    max.saturating_sub(attempt.elapsed()),
                    stall,
                    &mut |part| {
                        if !emitted {
                            lock(&self.state)[i].prefill = 0;
                            emitted = true;
                        }
                        if !call.sign {
                            let now = Instant::now();
                            if let Some(last) = last_piece {
                                gaps.push(now.duration_since(last).as_secs_f64() * 1000.);
                            }
                            last_piece = Some(now);
                        }
                        pieces += 1;
                        first_token_us.get_or_insert_with(|| start.elapsed().as_micros() as u64);
                        piece(part)
                    },
                )?;
                let hello = s.hello.as_ref().context("worker not ready")?;
                Ok((reply, payload, ready, hello.resident_bytes, used))
            })();
            let elapsed = begin.elapsed().as_micros() as u64;
            let price = charge(elapsed as f64 / 1000., n.economics.micros_per_second);
            {
                let mut all = lock(&self.state);
                let state = &mut all[i];
                state.prefill = 0;
                state.decoding = 0;
                state.warm = result.is_ok();
                if let Ok((reply, out, ready, res, _)) = &result {
                    state.failed_at = None;
                    state.failures = 0;
                    for gap in gaps.drain(..) {
                        if state.rates.len() == 128 {
                            state.rates.pop_front();
                        }
                        state.rates.push_back(gap);
                    }
                    if reply.available_bytes != 0 {
                        state.memory = Some((Instant::now(), reply.available_bytes, *res));
                    }
                    let transit = elapsed
                        .saturating_sub(*ready)
                        .saturating_sub(reply.compute_us) as f64
                        / 1000.;
                    let size = input.len() + out.len();
                    if size >= 65536 && transit > 0. {
                        state.bandwidth =
                            Some(smooth(state.bandwidth, size as f64 / 1048.576 / transit));
                    } else if phase == Phase::Whole {
                        state.transport = Some(smooth(state.transport, transit));
                    }
                    if phase == Phase::Whole {
                        if let (Some(count), Some(us)) = (
                            reply.value["input_tokens"].as_u64(),
                            reply.value["prefill_us"].as_u64(),
                        ) {
                            if count > 0 && us > 0 {
                                let rate = &mut state.prefill_tps[usize::from(count > 512)];
                                *rate = Some(smooth(*rate, count as f64 * 1e6 / us as f64));
                            }
                        }
                        let (k, units) = req.task.cost();
                        let obs = if let Some(tok) =
                            reply.value["tokens"].as_array().filter(|a| !a.is_empty())
                        {
                            reply
                                .compute_us
                                .saturating_sub(reply.value["prefill_us"].as_u64().unwrap_or(0))
                                as f64
                                / 1000.
                                / tok.len() as f64
                        } else {
                            reply.compute_us as f64 / 1000. / units
                        };
                        state.cost[k] = Some(smooth(state.cost[k], obs.max(0.000_001)));
                    }
                } else {
                    state.failed_at = Some(Instant::now());
                    state.failures = state.failures.saturating_add(1);
                }
            }
            if result.is_err() {
                *slot = None;
            }
            let (reply, bytes, ready, resident, used) = result.map_err(|e| Aborted {
                node: n.name.clone(),
                phase,
                pieces,
                elapsed_us: elapsed,
                reason: if e.to_string().contains("deadline") {
                    "deadline"
                } else if e.to_string().contains("signature") {
                    "signature"
                } else if e.to_string() == "job rejected" {
                    "rejected"
                } else {
                    "transport or verification"
                }
                .into(),
                billed_micros: price,
            })?;
            limit -= used;
            if let Some(r) = &reply.receipt {
                previous = r.digest()?;
            }
            stages.push(Timing {
                node: n.name.clone(),
                phase,
                device: n.device,
                cold,
                ready_us: ready,
                worker_us: reply.compute_us,
                elapsed_us: elapsed,
                resident_bytes: resident,
                input_bytes: input.len(),
                output_bytes: used,
                receipt: reply.receipt,
                billed_micros: price,
            });
            value = reply.value;
            input = bytes;
            // Another job may use this worker during the next stage.
            // Leases on the remaining stages stay in force until used.
            reservations.complete();
        }
        Ok(Run {
            first_token_us,
            quote,
            attempts: Vec::new(),
            output: Output {
                value,
                bytes: input,
            },
            stages,
            elapsed_us: start.elapsed().as_micros() as u64,
        })
    }
}

struct Reservations<'a> {
    state: &'a Mutex<Vec<State>>,
    path: &'a [(usize, Phase, f64)],
}
impl Reservations<'_> {
    fn complete(&mut self) {
        if let Some((&(i, _, estimate), rest)) = self.path.split_first() {
            let mut all = lock(self.state);
            let state = &mut all[i];
            state.pending -= 1;
            state.queued_ms = if state.pending == 0 {
                0.
            } else {
                (state.queued_ms - estimate).max(0.)
            };
            self.path = rest;
        }
    }
}
impl Drop for Reservations<'_> {
    fn drop(&mut self) {
        while !self.path.is_empty() {
            self.complete();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn plan() -> Plan {
        let mut p:Plan=serde_json::from_value(json!({
            "timeout_seconds":10,"max_transfer_mib":8,
            "pools_mib":{"one":1024,"two":1024},
            "nodes":[{"name":"local","pool":"one","program":"/bin/false","profile":"/profiles/test",
                "model":"m","revision":"a".repeat(64),"engine":"gguf","device":"cpu","peak_mib":800,
                "ms_per_unit":5,"economics":{"prefill_tps":2000,"transfer_mib_s":10,"kv_bytes_per_token":1024}}]
        })).unwrap();
        let mut b = p.nodes[0].clone();
        b.device = Device::Cuda;
        b.ssh = Some("test-peer".into());
        b.name = "peer".into();
        b.pool = "two".into();
        b.economics.prefill_tps = Some(4000);
        b.ms_per_unit = 1.;
        p.nodes.push(b);
        p
    }
    fn req() -> Request {
        serde_json::from_value(
            json!({"model":"m","task":{"kind":"text","prompt":"test","tokens":8}}),
        )
        .unwrap()
    }
    fn open(p: Plan) -> Result<Cluster> {
        Cluster::open(p, &Allow::hosts(["test-peer"]))
    }

    #[test]
    fn short_spill_requires_pressure_consent_and_a_competitive_pinned_peer() -> Result<()> {
        for pinned in [false, true] {
            let mut p = plan();
            if pinned {
                p.nodes[1].public_key = Some("a".repeat(64));
            }
            let c = open(p)?;
            let mut r = req();
            r.policy.busy_spill_margin_ms = Some(20);
            r.remote = true;
            assert_eq!(c.quote(&r)?.nodes, ["local"]);
            {
                let mut s = lock(&c.state);
                s[0].pending = 1;
                s[0].queued_ms = 80.;
            }
            assert_eq!(c.quote(&r)?.nodes, [if pinned { "peer" } else { "local" }]);
            r.policy.busy_spill_margin_ms = Some(200);
            r.policy.queue = Some(QueuePreference::IdleFirst);
            assert_eq!(c.quote(&r)?.nodes, ["local"]);
            r.policy.busy_spill_margin_ms = None;
            assert_eq!(c.quote(&r)?.nodes, ["local"]);
            r.policy.busy_spill_margin_ms = Some(20);
            r.remote = false;
            assert_eq!(c.quote(&r)?.nodes, ["local"]);
            r.remote = true;
            r.policy.allowed_nodes = Some(vec!["local".into()]);
            assert_eq!(c.quote(&r)?.nodes, ["local"]);
            r.policy.allowed_nodes = None;
            lock(&c.state)[1].transport = Some(150.);
            assert_eq!(c.quote(&r)?.nodes, ["local"]);
        }
        Ok(())
    }

    #[test]
    fn idle_first_fills_an_eligible_free_slot_while_honouring_budgets() -> Result<()> {
        let c = open(plan())?;
        let mut r = req();
        r.remote = true;
        r.policy.prompt_tokens = Some(1024);
        {
            let mut s = lock(&c.state);
            s[1].pending = 1;
            s[1].queued_ms = 50.;
        }
        assert_eq!(c.quote(&r)?.nodes, ["peer"]);
        r.policy.queue = Some(QueuePreference::IdleFirst);
        assert_eq!(c.quote(&r)?.nodes, ["local"]);
        r.policy.deadline_ms = Some(400);
        assert_eq!(c.quote(&r)?.nodes, ["peer"]);
        r.remote = false;
        assert!(c.quote(&r).is_err());
        r.policy.deadline_ms = None;
        r.policy.prompt_tokens = Some(1);
        r.remote = true;
        lock(&c.state).swap(0, 1);
        assert_eq!(c.quote(&r)?.nodes, ["local"]);
        Ok(())
    }

    #[test]
    fn release_finished_phase_once_and_cancel_the_remainder() -> Result<()> {
        let c = open(plan())?;
        let mut r = req();
        r.remote = true;
        r.route = vec!["local".into(), "peer".into()];
        let (_, path) = c.plan_request(&r, &mut lock(&c.state), true, 0)?;
        let mut held = Reservations {
            state: &c.state,
            path: &path,
        };
        assert!(
            c.telemetry()
                .iter()
                .all(|n| n.pending == 1 && n.queued_ms > 0.)
        );
        held.complete();
        let now = c.telemetry();
        assert_eq!((now[0].pending, now[0].queued_ms), (0, 0.));
        assert_eq!(now[1].pending, 1);
        drop(held);
        assert!(
            c.telemetry()
                .iter()
                .all(|n| n.pending == 0 && n.queued_ms == 0.)
        );
        Ok(())
    }

    #[test]
    fn rejects_unsafe_plans() {
        assert!(Cluster::open(plan(), &Allow::default()).is_err());
        let mut p = plan();
        p.nodes[1].pool = "one".into();
        assert!(open(p).is_err());
        let mut p = plan();
        p.nodes[1].peak_mib = 871;
        assert!(open(p).is_err());
        let mut p = plan();
        p.nodes[1].program = "/bin/foo;bar".into();
        assert!(open(p).is_err());
        let mut p = plan();
        p.nodes[1].revision = "b".repeat(64);
        assert!(open(p).is_err());
    }
    #[test]
    fn admission_never_relaxes_trust_or_unknown_budgets() -> Result<()> {
        let c = open(plan())?;
        let mut r = req();
        r.route = vec!["peer".into()];
        assert!(c.quote(&r).is_err());
        r.remote = true;
        r.policy.allowed_nodes = Some(vec!["local".into()]);
        assert!(c.quote(&r).is_err());
        r.route.clear();
        r.policy.require_signed = true;
        assert!(c.quote(&r).is_err());
        r.policy = Policy {
            max_joules: Some(1),
            ..Default::default()
        };
        assert!(c.quote(&r).is_err());
        r.policy = Policy {
            max_quote_micros: Some(1),
            ..Default::default()
        };
        assert!(c.quote(&r).is_err());
        r.policy = Policy {
            deadline_ms: Some(1),
            ..Default::default()
        };
        assert!(c.quote(&r).is_err());
        assert!(c.telemetry().iter().all(|n| !n.warm && n.pending == 0));
        Ok(())
    }
    #[test]
    fn pressure_queue_and_breaker_change_admission() -> Result<()> {
        let c = open(plan())?;
        let mut r = req();
        r.remote = true;
        assert_eq!(c.quote(&r)?.nodes, ["local"]);
        lock(&c.state)[0].memory = Some((Instant::now(), 1, 1));
        assert_eq!(c.quote(&r)?.nodes, ["peer"]);
        lock(&c.state)[0].memory = None;
        r.policy.prompt_tokens = Some(16384);
        assert_eq!(c.quote(&r)?.nodes, ["peer"]);
        lock(&c.state)[1].queued_ms = 9000.;
        assert_eq!(c.quote(&r)?.nodes, ["local"]);
        lock(&c.state)[1].queued_ms = 0.;
        lock(&c.state)[1].failed_at = Some(Instant::now());
        assert_eq!(c.quote(&r)?.nodes, ["local"]);
        Ok(())
    }
    #[test]
    fn admission_includes_attachments_and_stage_timeout() -> Result<()> {
        let mut p = plan();
        p.nodes[0].engine = Engine::Trellis;
        let c = open(p)?;
        let mut r = req();
        r.task = Task::Mesh {
            width: 128,
            height: 128,
            seed: 1,
        };
        assert!(c.quote(&r).is_err());
        assert!(c.quote_with_input_len(&r, 128 * 128 * 4).is_ok());
        r.max_transfer_bytes = Some(1024);
        assert!(c.quote_with_input_len(&r, 128 * 128 * 4).is_err());
        let mut r = req();
        r.policy.prompt_tokens = Some(25000);
        assert!(open(plan())?.quote(&r).is_err());
        Ok(())
    }

    #[test]
    fn rtt_sweep_and_kv_budget() -> Result<()> {
        for (rtt, winner) in [(5, "peer"), (25, "peer"), (80, "local")] {
            let mut p = plan();
            p.nodes[1].roundtrip_ms = rtt;
            let c = open(p)?;
            let mut r = req();
            r.remote = true;
            r.policy.prompt_tokens = Some(520);
            assert_eq!(c.quote(&r)?.nodes, [winner]);
            r.route = vec!["local".into(), "peer".into()];
            assert!(c.quote(&r)?.elapsed_ms > 360.);
            r.max_transfer_bytes = Some(1024);
            assert!(c.quote(&r).is_err());
        }
        Ok(())
    }

    #[test]
    fn pricing_and_energy_are_applied_before_local_preference() -> Result<()> {
        let mut p = plan();
        p.nodes[0].economics.micros_per_second = Some(1000);
        p.nodes[1].economics.micros_per_second = Some(200);
        p.nodes[0].economics.watts = Some(100);
        p.nodes[1].economics.watts = Some(30);
        let c = open(p)?;
        let mut r = req();
        r.remote = true;
        r.policy.prefer_cost = true;
        assert_eq!(c.quote(&r)?.nodes, ["peer"]);
        r.policy.prefer_cost = false;
        r.policy.max_joules = Some(1);
        assert_eq!(c.quote(&r)?.nodes, ["peer"]);
        r.policy.max_quote_micros = Some(1);
        assert!(c.quote(&r).is_err());
        Ok(())
    }

    #[test]
    fn spill_margin_holds_through_single_delayed_sample() -> Result<()> {
        // Model one delayed round trip per hundred observations. This is
        // a scheduler sensitivity test, not network packet injection.
        for rtt in [5, 25, 80] {
            let mut p = plan();
            p.nodes[1].roundtrip_ms = rtt;
            let c = open(p)?;
            let mut r = req();
            r.remote = true;
            r.policy.prompt_tokens = Some(16384);
            for sample in 0..100 {
                let ms = f64::from(rtt) * if sample == 50 { 3. } else { 2. };
                {
                    let mut state = lock(&c.state);
                    state[1].transport = Some(smooth(state[1].transport, ms));
                }
                assert_eq!(c.quote(&r)?.nodes, ["peer"]);
            }
        }
        let mut p = plan();
        p.nodes[1].roundtrip_ms = 78;
        let c = open(p)?;
        let mut r = req();
        r.remote = true;
        r.policy.prompt_tokens = Some(520);
        assert_eq!(c.quote(&r)?.nodes, ["local"]);
        Ok(())
    }
}
