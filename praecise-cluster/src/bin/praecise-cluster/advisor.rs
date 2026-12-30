//! Bounded, single-turn interface for an external admission controller.
//! Exposes neither worker topology nor raw receipts to gateway clients.
use anyhow::{Context, Result, ensure};
use praecise_cluster::{Cluster, Policy, Request, Task};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, Read, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    version: u8,
    model: String,
    prompt: String,
    max_tokens: u32,
    deadline_ms: u32,
    allowed_nodes: Vec<String>,
    require_signed: bool,
    remote: bool,
    quote_only: bool,
}

impl Call {
    fn request(self) -> Result<Request> {
        ensure!(
            self.version == 1 && !self.allowed_nodes.is_empty() && self.allowed_nodes.len() <= 128,
            "invalid advisor scope"
        );
        ensure!(
            !self.remote || self.require_signed,
            "remote execution requires signed results"
        );
        ensure!(
            (1..=4096).contains(&self.max_tokens) && (1..=80000).contains(&self.deadline_ms),
            "invalid advisor limits"
        );
        ensure!(
            !self.prompt.trim().is_empty()
                && !self.prompt.contains("<|im_start|>")
                && !self.prompt.contains("<|im_end|>"),
            "invalid chat content"
        );
        Ok(Request {
            model: self.model,
            route: Vec::new(),
            remote: self.remote,
            max_transfer_bytes: None,
            policy: Policy {
                allowed_nodes: Some(self.allowed_nodes),
                require_signed: self.require_signed,
                deadline_ms: Some(self.deadline_ms),
                ..Policy::default()
            },
            task: Task::Text {
                prompt: self.prompt,
                tokens: self.max_tokens,
                chat: true,
            },
        })
    }
}

fn respond(cluster: &Cluster, line: &[u8]) -> Result<Value> {
    let c: Call = serde_json::from_slice(line)?;
    let dry = c.quote_only;
    let req = c.request()?;
    if dry {
        let q = cluster.quote(&req)?;
        return Ok(json!({"version":1,"ok":true,"quote_only":true,"estimate_ms":q.elapsed_ms}));
    }
    let run = cluster.run(&req, vec![])?;
    let stage = run.stages.first().context("missing stage")?;
    let text = run.output.value["answer"]
        .as_str()
        .context("missing completion")?;
    ensure!(
        !text.trim().is_empty() && text.len() <= 256 * 1024,
        "invalid completion size"
    );
    Ok(json!({"version":1,"ok":true,"quote_only":false,"text":text,
        "device":stage.device,"signed":stage.receipt.is_some(),
        "elapsed_us":run.elapsed_us,"estimate_ms":run.quote.elapsed_ms}))
}

pub(super) fn serve(
    cluster: &Cluster,
    mut input: impl BufRead,
    mut output: impl Write,
) -> Result<()> {
    const LIMIT: u64 = 4 * 1024 * 1024;
    loop {
        let mut line = Vec::new();
        let size = input
            .by_ref()
            .take(LIMIT + 1)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            return Ok(());
        }
        ensure!(size as u64 <= LIMIT, "oversize advisor call");
        let value = respond(cluster, &line).unwrap_or_else(|_| json!({"version":1,"ok":false}));
        writeln!(output, "{value}")?;
        output.flush()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use praecise_cluster::Allow;

    #[test]
    fn rejects_scope_changes_and_redacts_a_dry_run() -> Result<()> {
        let plan = serde_json::from_value(json!({"timeout_seconds":10,"max_transfer_mib":8,
            "pools_mib":{"site":1024},"nodes":[{"name":"private","pool":"site",
            "model":"demo","engine":"gguf","device":"cpu","revision":"a".repeat(64),
            "program":"/bin/false","profile":"/profiles/test","peak_mib":200,"ms_per_unit":1}]}))?;
        let cluster = Cluster::open(plan, &Allow::default())?;
        let mut v = json!({"version":1,"quote_only":true,"model":"demo","max_tokens":5,"deadline_ms":1000,
            "remote":false,"allowed_nodes":["private"],"require_signed":false,"prompt":"private text"});
        let mut lines = format!("{v}\n");
        v["remote"] = json!(true);
        lines.push_str(&format!("{v}\n"));
        v["remote"] = json!(false);
        v["route"] = json!(["private"]);
        lines.push_str(&format!("{v}\n"));
        let mut out = vec![];
        serve(&cluster, lines.as_bytes(), &mut out)?;
        let text = String::from_utf8(out)?;
        assert!(!text.contains("private") && !text.contains("demo"));
        let replies = text
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(replies.len(), 3);
        assert!(replies[0]["estimate_ms"].is_number());
        assert_eq!(replies[1]["ok"], false);
        assert_eq!(replies[2]["ok"], false);
        assert!(!cluster.telemetry()[0].warm);
        Ok(())
    }
}
