//! Pull one independent input when a caller becomes free. Output lines
//! carry a zero-based index so a slow request cannot block faster replies.
use super::{completed, failure};
use anyhow::{Context, Result, ensure};
use praecise_cluster::{Cluster, Request, Task};
use std::io::{self, BufRead, Read, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_LINE: u64 = 4 * 1024 * 1024;

pub(super) fn serve(cluster: &Cluster, n: usize, hash_media: bool) -> Result<()> {
    let source = Mutex::new(0_u64);
    let failed = AtomicBool::new(false);
    let stopped = AtomicBool::new(false);
    std::thread::scope(|scope| -> Result<()> {
        let mut threads = Vec::new();
        for _ in 0..n {
            threads.push(scope.spawn(|| -> Result<()> {
                loop {
                    let mut line = Vec::new();
                    let index = {
                        let mut input =
                            source.lock().map_err(|_| anyhow::anyhow!("input failed"))?;
                        if stopped.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        let read = io::stdin()
                            .lock()
                            .take(MAX_LINE + 1)
                            .read_until(b'\n', &mut line);
                        if read.is_err() || line.len() as u64 > MAX_LINE {
                            stopped.store(true, Ordering::Release);
                            read?;
                            anyhow::bail!("job too large");
                        }
                        if line.is_empty() {
                            return Ok(());
                        }
                        *input += 1;
                        *input - 1
                    };
                    let run = (|| {
                        let r: Request = serde_json::from_slice(&line).context("invalid job")?;
                        ensure!(
                            hash_media
                                || !matches!(
                                    r.task,
                                    Task::Image { .. } | Task::Mesh { .. } | Task::Video { .. }
                                ),
                            "parallel media jobs require --hash-media"
                        );
                        completed(&cluster.run(&r, Vec::new())?, None, hash_media)
                    })();
                    if run.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    let mut reply = run.unwrap_or_else(|e| failure(&e));
                    reply["index"] = index.into();
                    let mut sink = io::stdout().lock();
                    if let Err(e) = writeln!(sink, "{reply}").and_then(|()| sink.flush()) {
                        stopped.store(true, Ordering::Release);
                        return Err(e.into());
                    }
                }
            }));
        }
        for thread in threads {
            thread
                .join()
                .map_err(|_| anyhow::anyhow!("parallel caller failed"))??;
        }
        Ok(())
    })?;
    ensure!(!failed.load(Ordering::Acquire), "one or more jobs failed");
    Ok(())
}
