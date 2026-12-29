//! Persistent expert workers over private pipes. Each pool belongs to one
//! checkpoint. The host chooses the transport (local process or SSH) and
//! explicitly assigns weights. No listener or automatic peer discovery.

use crate::{
    ExpertExecuteRequest, ExpertId, MoeExpertRuntime, RoutedToken, combine_expert_outputs,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

const MAX_MESSAGE: usize = 64 << 20;
const MAX_BLOB: usize = 1 << 30;
// A worker is created exclusively for one pool and cannot switch models.
const MODEL: &str = "session";

#[derive(Serialize, Deserialize)]
enum Request {
    Load { id: ExpertId, bytes: usize },
    Run(Batch),
}

#[derive(Default, Serialize, Deserialize)]
struct Batch {
    width: u32,
    routes: Vec<RoutedToken>,
    #[serde(skip)]
    hidden: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
enum Reply {
    Loaded { id: ExpertId, width: u32 },
    Partial(#[serde(skip)] Vec<f32>),
    Failed(String),
}

fn invalid(reason: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.to_string())
}

fn send(w: &mut impl Write, value: &impl Serialize) -> io::Result<()> {
    let bytes = serde_json::to_vec(value).map_err(invalid)?;
    if bytes.len() > MAX_MESSAGE {
        return Err(invalid("expert message exceeds 64 MiB; reduce batch size"));
    }
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(&bytes)
}

fn receive<T: serde::de::DeserializeOwned>(r: &mut impl Read) -> io::Result<T> {
    let mut size = [0; 4];
    r.read_exact(&mut size)?;
    let len = u32::from_le_bytes(size) as usize;
    if len > MAX_MESSAGE {
        return Err(invalid("oversized expert message"));
    }
    let mut data = vec![0; len];
    r.read_exact(&mut data)?;
    serde_json::from_slice(&data).map_err(invalid)
}

// Keep routing metadata readable and send the large activation planes in
// binary. A 4096-wide row is exactly 16 KiB, independent of float values.
fn write_rows(w: &mut impl Write, rows: &[f32]) -> io::Result<()> {
    if rows.len() > MAX_MESSAGE / 4 {
        return Err(invalid("activation plane too large"));
    }
    let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
    w.write_all(&bytes)
}

fn read_rows(r: &mut impl Read, count: usize) -> io::Result<Vec<f32>> {
    if count > MAX_MESSAGE / 4 {
        return Err(invalid("activation plane too large"));
    }
    let mut bytes = vec![0; count * 4];
    r.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

impl Batch {
    // Execute each expert on its selected rows and reduce locally. A token
    // selected by k experts on one worker crosses the link only once each way.
    fn execute(self, rt: &MoeExpertRuntime) -> io::Result<Reply> {
        let d = self.width as usize;
        if d == 0
            || self.routes.is_empty()
            || self.routes.len().checked_mul(d) != Some(self.hidden.len())
        {
            return Err(invalid("invalid expert batch shape"));
        }
        let mut jobs = BTreeMap::new();
        for (row, route) in self.routes.iter().enumerate() {
            if route.slots.is_empty() {
                return Err(invalid("missing expert selection"));
            }
            for slot in &route.slots {
                let id = slot.expert;
                let job = jobs.entry(id).or_insert_with(|| ExpertExecuteRequest {
                    model_id: MODEL.into(),
                    layer: id.layer,
                    expert: id.expert,
                    token_indices: vec![],
                    d_model: self.width,
                    hidden_states: vec![],
                    hidden_q8: None,
                });
                job.token_indices.push(route.token_index);
                job.hidden_states
                    .extend_from_slice(&self.hidden[row * d..(row + 1) * d]);
            }
        }
        let results = jobs
            .values()
            .map(|job| rt.execute(job))
            .collect::<Result<Vec<_>, _>>()
            .map_err(invalid)?;
        Ok(Reply::Partial(
            combine_expert_outputs(d, &self.routes, &results).map_err(invalid)?,
        ))
    }
}

/// Serve one trusted controller on an already authenticated private stream.
/// Raw safetensors follow their headers and stay in the worker's memory.
pub fn serve(
    rt: &MoeExpertRuntime,
    mut input: impl io::BufRead,
    mut output: impl Write,
) -> io::Result<()> {
    let mut resident = 0u64;
    while !input.fill_buf()?.is_empty() {
        let reply = match receive(&mut input)? {
            Request::Load { id, bytes } => {
                if bytes == 0 || bytes > MAX_BLOB {
                    return Err(invalid("invalid expert weight size"));
                }
                let mut blob = vec![0; bytes];
                input.read_exact(&mut blob)?;
                let row = rt
                    .load_expert(MODEL, id.layer, id.expert, &blob, None)
                    .map_err(invalid)?;
                resident = resident
                    .checked_add(row.approx_bytes)
                    .ok_or_else(|| invalid("weight size overflow"))?;
                if resident > rt.memory_budget_bytes() {
                    Reply::Failed("assigned experts exceed this worker's memory budget".into())
                } else {
                    Reply::Loaded {
                        id,
                        width: row.d_model,
                    }
                }
            }
            Request::Run(mut batch) => {
                let count = batch
                    .routes
                    .len()
                    .checked_mul(batch.width as usize)
                    .ok_or_else(|| invalid("invalid activation shape"))?;
                batch.hidden = read_rows(&mut input, count)?;
                batch
                    .execute(rt)
                    .unwrap_or_else(|e| Reply::Failed(e.to_string()))
            }
        };
        send(&mut output, &reply)?;
        if let Reply::Partial(values) = &reply {
            write_rows(&mut output, values)?;
        }
        output.flush()?;
        if matches!(reply, Reply::Failed(_)) {
            break;
        }
    }
    Ok(())
}

struct Worker {
    child: Child,
    tx: Sender<(Request, Vec<u8>)>,
    rx: Receiver<io::Result<Reply>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn spawn(command: &mut Command) -> io::Result<Self> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut input = child.stdin.take().unwrap();
        let mut output = child.stdout.take().unwrap();
        let (tx, requests) = mpsc::channel::<(Request, Vec<u8>)>();
        let (replies, rx) = mpsc::channel();
        // One blocking I/O thread per worker. The controller can enforce a
        // deadline even if a worker stops reading halfway through a write.
        std::thread::spawn(move || {
            for (request, blob) in requests {
                let result = (|| {
                    send(&mut input, &request)?;
                    input.write_all(&blob)?;
                    let count = if let Request::Run(batch) = &request {
                        write_rows(&mut input, &batch.hidden)?;
                        batch.hidden.len()
                    } else {
                        0
                    };
                    input.flush()?;
                    let mut reply = receive(&mut output)?;
                    if let Reply::Partial(values) = &mut reply {
                        *values = read_rows(&mut output, count)?;
                    }
                    Ok(reply)
                })();
                let failed = result.is_err();
                if replies.send(result).is_err() || failed {
                    break;
                }
            }
        });
        Ok(Self { child, tx, rx })
    }

    fn reply(&self, deadline: Instant) -> io::Result<Reply> {
        match self
            .rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(Ok(Reply::Failed(reason))) => Err(io::Error::other(reason)),
            Ok(reply) => reply,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(io::ErrorKind::TimedOut.into()),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(io::ErrorKind::BrokenPipe.into()),
        }
    }
}

/// Persistent expert placement for a single model revision. One batch at
/// a time, with concurrent dispatch to all selected holders.
pub struct ExpertPool {
    workers: Vec<Worker>,
    owners: BTreeMap<ExpertId, (usize, u32)>,
    timeout: Duration,
    failed: bool,
}

impl ExpertPool {
    /// Start trusted worker commands speaking the private stdio protocol.
    pub fn start(commands: &mut [Command], timeout: Duration) -> io::Result<Self> {
        if commands.is_empty() || timeout.is_zero() || Instant::now().checked_add(timeout).is_none()
        {
            return Err(invalid("expected workers and a finite positive timeout"));
        }
        let workers = commands
            .iter_mut()
            .map(Worker::spawn)
            .collect::<io::Result<_>>()?;
        Ok(Self {
            workers,
            owners: BTreeMap::new(),
            timeout,
            failed: false,
        })
    }

    /// Transfer one expert once. A failed transfer invalidates the session.
    pub fn place(&mut self, worker: usize, id: ExpertId, blob: Vec<u8>) -> io::Result<()> {
        if self.failed || self.owners.contains_key(&id) || blob.is_empty() || blob.len() > MAX_BLOB
        {
            return Err(invalid(
                "failed session, duplicate expert or invalid weight size",
            ));
        }
        let peer = self
            .workers
            .get(worker)
            .ok_or_else(|| invalid("unknown worker"))?;
        self.failed = true;
        peer.tx
            .send((
                Request::Load {
                    id,
                    bytes: blob.len(),
                },
                blob,
            ))
            .map_err(|_| io::ErrorKind::BrokenPipe)?;
        match peer.reply(Instant::now() + self.timeout)? {
            Reply::Loaded { id: loaded, width } if loaded == id && width > 0 => {
                self.owners.insert(id, (worker, width));
                self.failed = false;
                Ok(())
            }
            _ => Err(invalid("worker failed to acknowledge expert")),
        }
    }

    /// Apply the routes from one gate to its contiguous input rows. A failed
    /// worker aborts the batch. Never renormalize an incomplete selection.
    pub fn forward(&mut self, routes: &[RoutedToken], hidden: &[f32]) -> io::Result<Vec<f32>> {
        if self.failed
            || routes.is_empty()
            || hidden.is_empty()
            || !hidden.len().is_multiple_of(routes.len())
            || !hidden.iter().all(|v| v.is_finite())
        {
            return Err(invalid("failed session or invalid expert input"));
        }
        let d = hidden.len() / routes.len();
        let width = u32::try_from(d).map_err(invalid)?;
        let mut batches = BTreeMap::<usize, Batch>::new();
        let mut layer = None;
        for (i, route) in routes.iter().enumerate() {
            if route.token_index as usize != i || route.slots.is_empty() {
                return Err(invalid("invalid token order or empty route"));
            }
            let mut seen = BTreeSet::new();
            for slot in &route.slots {
                if !slot.weight.is_finite()
                    || !seen.insert(slot.expert)
                    || *layer.get_or_insert(slot.expert.layer) != slot.expert.layer
                {
                    return Err(invalid("invalid weight, duplicate slot or mixed layers"));
                }
                let &(peer, expected) = self
                    .owners
                    .get(&slot.expert)
                    .ok_or_else(|| invalid(format!("unplaced expert {:?}", slot.expert)))?;
                if width != expected {
                    return Err(invalid("expert input width mismatch"));
                }
                let batch = batches.entry(peer).or_default();
                if batch
                    .routes
                    .last()
                    .is_none_or(|r| r.token_index != route.token_index)
                {
                    batch.width = width;
                    batch.hidden.extend_from_slice(&hidden[i * d..(i + 1) * d]);
                    batch.routes.push(RoutedToken {
                        token_index: route.token_index,
                        slots: vec![],
                    });
                }
                batch.routes.last_mut().unwrap().slots.push(*slot);
            }
        }
        self.failed = true;
        let deadline = Instant::now() + self.timeout;
        let mut pending = Vec::new();
        for (peer, batch) in batches {
            let ids: Vec<_> = batch
                .routes
                .iter()
                .map(|r| r.token_index as usize)
                .collect();
            self.workers[peer]
                .tx
                .send((Request::Run(batch), vec![]))
                .map_err(|_| io::ErrorKind::BrokenPipe)?;
            pending.push((peer, ids));
        }
        let mut result = vec![0.0; hidden.len()];
        for (peer, ids) in pending {
            let Reply::Partial(values) = self.workers[peer].reply(deadline)? else {
                return Err(invalid("unexpected worker reply"));
            };
            if values.len() != ids.len() * d {
                return Err(invalid("invalid partial shape"));
            }
            for (i, row) in ids.into_iter().zip(values.chunks_exact(d)) {
                for (out, v) in result[i * d..(i + 1) * d].iter_mut().zip(row) {
                    *out += v;
                }
            }
        }
        if !result.iter().all(|x| x.is_finite()) {
            return Err(invalid("non-finite expert result"));
        }
        self.failed = false;
        Ok(result)
    }
}
