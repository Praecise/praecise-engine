//! Bounded framing. Large KV, context and image blobs never go through JSON.
use super::{Device, Engine, Receipt, Task};
use anyhow::{Context, Result, ensure};
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

pub(crate) const MAX_HEADER: usize = 4 * 1024 * 1024;
pub(crate) const MAX_BODY: usize = 512 * 1024 * 1024;
pub(crate) const VERSION: u32 = 2;

/// The worker sends this before it receives any user input.
#[allow(missing_docs)]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hello {
    pub model: String,
    pub revision: String,
    pub engine: Engine,
    pub device: Device,
    pub resident_bytes: u64,
    pub context: u32,
    pub public_key: Option<String>,
    pub available_bytes: u64,
}
/// The typed boundary between workers.
#[allow(missing_docs)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Whole,
    Prefill,
    Decode,
    Encode,
    Denoise,
    Render,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Call {
    pub phase: Phase,
    pub task: Task,
    pub challenge: String,
    pub previous: String,
    pub sign: bool,
    pub limit: usize,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Reply {
    pub ok: bool,
    pub piece: bool,
    pub value: serde_json::Value,
    pub compute_us: u64,
    pub receipt: Option<Receipt>,
    pub available_bytes: u64,
}

/// Metadata and an optional binary result, such as a PPM image or an MP4.
#[derive(Default)]
pub struct Output {
    /// Result fields or the media description.
    pub value: serde_json::Value,
    /// Opaque bytes handed to the next stage or the caller.
    pub bytes: Vec<u8>,
}
impl std::fmt::Debug for Output {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Output")
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}
pub(crate) fn write<T: Serialize>(w: &mut impl Write, header: &T, body: &[u8]) -> Result<()> {
    let h = serde_json::to_vec(header)?;
    ensure!(
        h.len() <= MAX_HEADER && body.len() <= MAX_BODY,
        "frame too large"
    );
    w.write_all(b"PRCW")?;
    for n in [VERSION, h.len() as u32, body.len() as u32] {
        w.write_all(&n.to_le_bytes())?;
    }
    w.write_all(&h)?;
    w.write_all(body)?;
    w.flush()?;
    Ok(())
}
pub(crate) fn read<T: DeserializeOwned>(
    r: &mut impl Read,
    limit: usize,
) -> Result<Option<(T, Vec<u8>)>> {
    let mut magic = [0; 4];
    if r.read(&mut magic[..1])? == 0 {
        return Ok(None);
    }
    r.read_exact(&mut magic[1..])?;
    ensure!(&magic == b"PRCW", "bad worker preamble");
    let mut num = || -> Result<u32> {
        let mut b = [0; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    ensure!(num()? == VERSION, "incompatible worker");
    let (h, b) = (num()? as usize, num()? as usize);
    ensure!(
        h <= MAX_HEADER && b <= limit.min(MAX_BODY),
        "frame exceeds limit"
    );
    let mut header = vec![0; h];
    r.read_exact(&mut header)?;
    let head = serde_json::from_slice(&header).context("invalid worker header")?;
    let mut body = Vec::new();
    body.try_reserve_exact(b)?;
    body.resize(b, 0);
    r.read_exact(&mut body)?;
    Ok(Some((head, body)))
}

pub(crate) fn memory() -> u64 {
    let Ok(mut sys) = sysinfo::System::new() else {
        return 0;
    };
    sys.refresh_memory();
    sys.available_memory()
}

/// Process a stream of sequential jobs, keeping the model resident until EOF.
/// Only the worker's own stderr receives diagnostics.
///
/// # Errors
/// Rejects invalid framing or a failed write. Task errors leave the stream usable.
pub fn serve(
    input: impl Read,
    output: impl Write,
    hello: &Hello,
    handle: impl FnMut(Phase, Task, Vec<u8>, &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<Output>,
) -> Result<()> {
    serve_keyed(input, output, hello, None, handle)
}
pub(crate) fn serve_keyed(
    mut input: impl Read,
    mut output: impl Write,
    hello: &Hello,
    key: Option<&Ed25519KeyPair>,
    mut handle: impl FnMut(Phase, Task, Vec<u8>, &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<Output>,
) -> Result<()> {
    let mut advertised = hello.clone();
    advertised.public_key = key.map(|k| hex::encode(k.public_key().as_ref()));
    write(&mut output, &advertised, &[])?;
    while let Some((call, body)) = read::<Call>(&mut input, MAX_BODY)? {
        let start = std::time::Instant::now();
        ensure!(!call.sign || key.is_some(), "missing worker identity");
        let mut receipt = if call.sign {
            Some(Receipt::begin(
                hello,
                call.phase,
                &call.task,
                &body,
                call.challenge,
                call.previous,
            )?)
        } else {
            None
        };
        let mut streamed = Sha256::new();
        let mut remaining = call.limit.min(MAX_BODY);
        let reply = (|| {
            call.task.validate()?;
            ensure!(
                call.task.supports(hello.engine, call.phase),
                "unsupported job"
            );
            ensure!(
                matches!(call.phase, Phase::Decode | Phase::Denoise | Phase::Render)
                    == !body.is_empty()
                    || matches!(
                        (&call.task, call.phase),
                        (Task::Image { .. } | Task::Mesh { .. }, Phase::Whole)
                    ),
                "unexpected payload"
            );
            handle(call.phase, call.task, body, &mut |part| {
                if !part.is_empty() {
                    remaining = remaining
                        .checked_sub(part.len())
                        .context("transfer limit exceeded")?;
                    streamed.update(part);
                    write(
                        &mut output,
                        &Reply {
                            ok: true,
                            piece: true,
                            receipt: None,
                            available_bytes: 0,
                            value: serde_json::Value::Null,
                            compute_us: 0,
                        },
                        part,
                    )?;
                }
                Ok(())
            })
        })();
        let us = start.elapsed().as_micros() as u64;
        let available_bytes = memory();
        let reply = reply.and_then(|out| {
            ensure!(out.bytes.len() <= remaining, "transfer limit exceeded");
            Ok(out)
        });
        match reply {
            Ok(out) => {
                if let Some(r) = &mut receipt {
                    r.finish(&out.value, &out.bytes, streamed, us)?;
                    r.sign(key.context("missing signing key")?)?;
                }
                write(
                    &mut output,
                    &Reply {
                        ok: true,
                        piece: false,
                        value: out.value,
                        compute_us: us,
                        receipt,
                        available_bytes,
                    },
                    &out.bytes,
                )?;
            }
            Err(e) => {
                eprintln!("worker rejected job: {e}");
                write(
                    &mut output,
                    &Reply {
                        ok: false,
                        piece: false,
                        receipt: None,
                        available_bytes,
                        value: serde_json::Value::Null,
                        compute_us: us,
                    },
                    &[],
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_frames_reject_oversize_mismatch_and_truncation() -> Result<()> {
        let mut buf = Vec::new();
        write(&mut buf, &123, b"abc")?;
        assert_eq!(read::<u32>(&mut &buf[..], 3)?, Some((123, b"abc".to_vec())));
        assert!(read::<u32>(&mut &buf[..], 2).is_err());
        for len in 1..buf.len() {
            assert!(read::<u32>(&mut &buf[..len], 3).is_err());
        }
        buf[4] = 0;
        assert!(read::<u32>(&mut &buf[..], 3).is_err());
        Ok(())
    }
}
