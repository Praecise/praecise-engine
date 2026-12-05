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
