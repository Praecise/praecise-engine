//! Capacity and decode cost for a two-machine llama.cpp layer pipeline.
//! Run before creating stage identities or opening any connection.

use super::{LayerRange, PipelineError};

/// A measured cost for a block at the target context and concurrency.
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub struct BlockCost {
    /// Resident weights and cache bytes on this host.
    pub bytes: u64,
    /// Time to decode one token through this block.
    pub micros: u64,
}

/// Budget left after reserving the OS, scratch, input embedding or output head.
#[derive(Debug, serde::Deserialize)]
pub struct Host {
    /// Available for blocks alone.
    pub budget: u64,
    /// Block costs in model order. The hosts may have different costs.
    pub blocks: Vec<BlockCost>,
}

/// Measurements for the current uncompressed float32 protocol.
#[derive(Debug, serde::Deserialize)]
pub struct Pair {
    /// GGUF general.architecture.
    pub architecture: String,
    /// Count of extra next-token prediction blocks.
    pub nextn: u32,
    /// Hidden width.
    pub width: u32,
    /// Output logits per position.
    pub vocab: u32,
    /// Measured sustained bidirectional link rate in bytes/s per direction.
    /// Use the slower direction for an asymmetric link.
    pub bytes_per_second: u64,
    /// Round trip latency in microseconds, excluding bulk data transfer.
    pub rtt_micros: u64,
    /// Input stage followed by output stage.
    pub hosts: [Host; 2],
}

/// A feasible partition. Excludes fixed costs such as sampling and the head.
#[derive(Debug)]
pub struct Placement {
    /// Supply these ranges to the corresponding stage specs.
    pub ranges: [LayerRange; 2],
    /// Required block memory on each host.
    pub bytes: [u64; 2],
    /// Sum of both stages' block times per generated token.
    pub compute_micros: u128,
    /// Hidden row plus logits reply and one round trip. Excludes framing.
    pub link_micros: u128,
}

impl Pair {
    /// Minimise serial decode latency over legal non-empty cuts. This does
    /// not optimise throughput for multiple simultaneous sequences.
    ///
    /// # Errors
    /// Unsupported graph, inconsistent measurements or no feasible cut.
    pub fn plan(&self) -> Result<Placement, PipelineError> {
        // Keep in sync with llm_arch_supports_stages and apply_stage.
        if self.nextn != 0
            || !matches!(
                self.architecture.as_str(),
                "llama" | "qwen2" | "qwen3" | "qwen3moe"
            )
        {
            return Err(PipelineError::Plan(
                "this graph cannot be split by the pinned llama.cpp backend; use whole-model placement".into(),
            ));
        }
        let [a, b] = &self.hosts;
        let n = a.blocks.len();
        if n < 2
            || n > u32::MAX as usize
            || n != b.blocks.len()
            || self.width == 0
            || self.vocab == 0
            || self.bytes_per_second == 0
            || a.blocks
                .iter()
                .chain(&b.blocks)
                .any(|x| x.bytes == 0 || x.micros == 0)
        {
            return Err(PipelineError::Plan(
                "invalid block profile, model shape or link rate".into(),
            ));
        }
        let payload = 4 * (u128::from(self.width) + u128::from(self.vocab));
        let link_micros = u128::from(self.rtt_micros)
            + (payload * 1_000_000).div_ceil(u128::from(self.bytes_per_second));
        let mut left = 0u128;
        let mut right: u128 = b.blocks.iter().map(|x| u128::from(x.bytes)).sum();
        let mut time: u128 = b.blocks.iter().map(|x| u128::from(x.micros)).sum();
        let mut best: Option<Placement> = None;
        for cut in 1..n {
            let x = a.blocks[cut - 1];
            let y = b.blocks[cut - 1];
            left += u128::from(x.bytes);
            right -= u128::from(y.bytes);
            time = time - u128::from(y.micros) + u128::from(x.micros);
            if left <= u128::from(a.budget)
                && right <= u128::from(b.budget)
                && best.as_ref().is_none_or(|p| time < p.compute_micros)
            {
                let cut = cut as u32;
                best = Some(Placement {
                    ranges: [
                        LayerRange { begin: 0, end: cut },
                        LayerRange {
                            begin: cut,
                            end: n as u32,
                        },
                    ],
                    bytes: [left as u64, right as u64],
                    compute_micros: time,
                    link_micros,
                });
            }
        }
        best.ok_or_else(|| PipelineError::Plan("no contiguous split fits both budgets".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> Pair {
        let host = |micros| Host {
            budget: 30,
            blocks: vec![BlockCost { bytes: 10, micros }; 4],
        };
        Pair {
            architecture: "qwen3".into(),
            nextn: 0,
            width: 4096,
            vocab: 128_000,
            bytes_per_second: 125_000_000,
            rtt_micros: 200,
            hosts: [host(10), host(2)],
        }
    }

    #[test]
    fn logits_dominate_decode_and_fast_host_gets_three_blocks() {
        let mut p = pair();
        let best = p.plan().unwrap();
        assert_eq!(best.bytes, [10, 30]);
        assert_eq!(best.compute_micros, 16);
        assert_eq!(best.link_micros, 4428);
        p.hosts[1].blocks[1].bytes = 11;
        assert_eq!(p.plan().unwrap().ranges[0].end, 2);
        p.hosts[0].budget = 10;
        assert!(p.plan().is_err());
    }

    #[test]
    fn unsupported_graphs_and_invalid_links_are_rejected() {
        let mut p = pair();
        p.bytes_per_second = 0;
        assert!(p.plan().is_err());
        p.bytes_per_second = 1;
        p.nextn = 1;
        assert!(p.plan().is_err());
        p.nextn = 0;
        for arch in ["qwen4exp", "muse-glimmer", "minicpm5_moe", "mistral4"] {
            p.architecture = arch.into();
            assert!(p.plan().is_err());
        }
    }
}
