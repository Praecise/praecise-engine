# Hardware probe and fit

Placement is driven by what a node measures, not by a table of devices.

## The probe

`praecise_hardware::probe::probe(&ProbeOptions, &dyn LinkMeter) -> Capability`
returns one record:

- accelerators present (the existing `detect::Machine`);
- memory kind: `host-only`, `discrete` or `unified`. Apple silicon is unified;
  an NVIDIA GPU is discrete when `nvidia-smi` reports dedicated memory and
  unified when it reports none (GB10); AMD reads the amdgpu sysfs total.
  `PRAECISE_UNIFIED_MEMORY=1` and `PRAECISE_ACCELERATOR_MEMORY_GIB` override;
- host memory: `MemTotal`, `MemAvailable`, and usable memory, which is
  available minus a configurable reserve (default 2 GiB);
- SSD on a given directory: sequential read GB/s (1 MiB blocks) and random
  read IOPS at 4, 16, 64 and 256 KB, single thread. One test file, at most
  2 GiB (default 1 GiB), removed afterwards. Reads use `O_DIRECT` on Linux
  (x86_64, aarch64) where the filesystem accepts it; the record says whether
  they did, and without it the figures include the page cache;
- link to a peer: bandwidth and one-byte round trip, through the `LinkMeter`
  trait. `TcpEcho` is the implementation (the peer runs
  `probe::serve_echo_once`); tests use a fake;
- the time of the probe.

A disk or link test that fails leaves its field `null`. Nothing is predicted.

`cargo run -p praecise-hardware --example probe -- --dir DIR [--peer HOST:PORT]
[--reserve-gib N]` prints the record as JSON.

## Fit

`praecise_host::fit::fit(&Capability, &ModelSummary, &FitParams) -> Vec<Fit>`
is pure. `ModelSummary` is the part of a catalog entry placement needs: files
per quant (bytes), `min_ram_gb`, active and total parameters, `is_moe`, and
whether ds4 serves it. Each `Fit` names the quant, the backend (`ds4`, or the
first ggml backend of the accelerator, `cpu` without one), an outcome and the
reason with the numbers compared.

Outcomes: `Fits` (weights, KV and headroom fit the weight pool: accelerator
memory on a discrete card, else usable host memory); `StreamsFromSsd` (MoE
only: the active share of the file stays resident and experts stream through
an expert cache whose size `BudgetManager::split` grants); `DoesNotFit`. A
catalog `min_ram_gb` above usable host memory is always `DoesNotFit`.

Assumptions, all in `FitParams` and stated in the reasons: KV 1 GiB, headroom
1 GiB, minimum expert cache 2 GiB, and a streaming floor of 1 GB/s measured
sequential read. The resident share of a streamed MoE is the active/total
parameter ratio of the file size, an estimate, not the tensor layout. These
are gates on the probe, not speed claims; tokens per second are measured on
the target device.

## Status

Built and unit tested against described machines (16 GB discrete GPU, 121 GB
unified, 8 GB Pi-class). Not measured on target devices: the Spark and Pi
figures in the tests are hand-written, not probed.

## Measured on a Spark (5 Dec 2026)

`probe` and `fit` (example `praecise-host/examples/fit_measure.rs`) were run on an NVIDIA GB10 DGX Spark (memory kind `unified`, 121.7 GiB total, one `nvidia:gpu`, storage tested on the NVMe holding the models: direct I/O sequential read 7.55 GB/s, 4 KiB random 3484 IOPS). Model files come from the Hugging Face file listings at the pinned revisions; `min_ram_gb` was left 0 and active/total parameters are the catalog figures (Inkling 3.4B/26.4B, Qwen4 3B/35B).

| state of the Spark | usable host memory | Inkling IQ4_NL (16.4 GiB) | Qwen4-35B-A3B UD-Q4_K_M (32.8 GiB) |
|---|---|---|---|
| Ergo service running | 28.4 GiB | Fits (Q8_0 25.9 GiB also fits, BF16 streams) | StreamsFromSsd, 23.6 GiB expert cache, 2.8 GiB resident |
| Ergo stopped | 89.4 GiB | Fits (BF16 48.6 GiB also fits) | Fits (Q8_0 55.9 GiB also fits; BF16 105 GiB streams) |

The probe tells the truth about a shared node: the answer for the same model changes with what else is resident. Fit gives a placement class, not a speed. No model was loaded under the Qwen4 file: it was not downloaded.
