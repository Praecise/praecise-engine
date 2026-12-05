//! A measured capability record of this machine.
//!
//! Detection ([`crate::detect`]) says which accelerators are present. The
//! probe adds what a placement decision needs and a table cannot know: how
//! much memory is usable now, whether accelerator memory is the host's, how
//! fast the SSD reads on a given directory, and how fast a peer link moves
//! bytes. Nothing here predicts tokens per second; it reports what was read
//! or measured, with the time of the probe.
//!
//! The record is plain data so a node can advertise it and a planner can be
//! tested against a described machine on any build host.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::detect::{Kind, Machine};
use crate::vendor::Vendor;

const GIB: u64 = 1 << 30;
const MIB: usize = 1 << 20;
/// The most the disk test ever writes.
pub const MAX_TEST_BYTES: u64 = 2 * GIB;
/// Random-read block sizes measured, in bytes: 4 KB to 256 KB.
pub const RANDOM_BLOCKS: [usize; 4] = [4 << 10, 16 << 10, 64 << 10, 256 << 10];
/// Direct I/O wants buffers and offsets aligned to this.
const ALIGN: usize = 4096;

/// Whether accelerator memory is its own or the host's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    /// No accelerator: the CPU uses host memory.
    HostOnly,
    /// The accelerator has its own memory (a discrete card).
    Discrete,
    /// The accelerator draws on host memory (Apple silicon, GB10, an APU).
    Unified,
}

impl MemoryKind {
    /// Stable lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostOnly => "host-only",
            Self::Discrete => "discrete",
            Self::Unified => "unified",
        }
    }
}

/// Host memory, from the operating system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMemory {
    /// Installed and visible to the OS, bytes.
    pub total_bytes: u64,
    /// Available now without swapping (`MemAvailable`), bytes.
    pub available_bytes: u64,
}

/// What the disk test read on one directory.
#[derive(Clone, Debug, PartialEq)]
pub struct StorageProbe {
    /// The directory tested.
    pub dir: PathBuf,
    /// Whether reads bypassed the page cache (`O_DIRECT`). When `false` the
    /// figures include the cache and are an upper bound.
    pub direct: bool,
    /// Size of the test file, bytes (never above [`MAX_TEST_BYTES`]).
    pub test_bytes: u64,
    /// Sequential read, GB/s (1e9 bytes per second), 1 MiB blocks.
    pub seq_read_gbs: f64,
    /// Random reads: `(block bytes, reads per second)`, one thread.
    pub random_iops: Vec<(usize, f64)>,
}

/// What the link test measured to one peer.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkProbe {
    /// The peer address measured.
    pub peer: String,
    /// Bytes per second one way, from an echo of the whole payload.
    pub bandwidth_gbs: f64,
    /// Round trip of a one-byte echo, microseconds.
    pub rtt_us: f64,
}

/// The capability record of one node.
#[derive(Clone, Debug, PartialEq)]
pub struct Capability {
    /// The accelerators present.
    pub machine: Machine,
    /// Whose memory the accelerator uses.
    pub memory_kind: MemoryKind,
    /// Accelerator memory, bytes, when known (discrete cards only; for
    /// unified memory the host pool is the memory).
    pub accelerator_bytes: Option<u64>,
    /// The host's memory.
    pub host: HostMemory,
    /// Host memory a model may use: available minus the reserve, bytes.
    pub usable_host_bytes: u64,
    /// The reserve held back, bytes.
    pub reserve_bytes: u64,
    /// The disk test, when a directory was given and could be tested.
    pub storage: Option<StorageProbe>,
    /// The link test, when a peer was given and answered.
    pub link: Option<LinkProbe>,
    /// When the probe ran, seconds since the Unix epoch.
    pub probed_at_unix: u64,
}

impl Capability {
    /// The pool resident weights draw on: accelerator memory for a discrete
    /// card, otherwise usable host memory.
    #[must_use]
    pub fn weight_pool_bytes(&self) -> u64 {
        match (self.memory_kind, self.accelerator_bytes) {
            (MemoryKind::Discrete, Some(b)) => b,
            _ => self.usable_host_bytes,
        }
    }

    /// The record as JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::from("{");
        let accels: Vec<String> = self.machine.accelerators().iter().map(|a| format!("\"{a}\"")).collect();
        let _ = write!(s, "\"accelerators\":[{}],", accels.join(","));
        let _ = write!(s, "\"memory_kind\":\"{}\",", self.memory_kind.as_str());
        let _ = write!(s, "\"accelerator_bytes\":{},", opt(self.accelerator_bytes));
        let _ = write!(
            s,
            "\"host_total_bytes\":{},\"host_available_bytes\":{},\"reserve_bytes\":{},\"usable_host_bytes\":{},",
            self.host.total_bytes, self.host.available_bytes, self.reserve_bytes, self.usable_host_bytes
        );
        match &self.storage {
            None => s.push_str("\"storage\":null,"),
            Some(st) => {
                let rand: Vec<String> =
                    st.random_iops.iter().map(|(b, i)| format!("{{\"block_bytes\":{b},\"iops\":{i:.0}}}")).collect();
                let _ = write!(
                    s,
                    "\"storage\":{{\"dir\":{:?},\"direct_io\":{},\"test_bytes\":{},\"seq_read_gbs\":{:.3},\"random_read\":[{}]}},",
                    st.dir.display().to_string(),
                    st.direct,
                    st.test_bytes,
                    st.seq_read_gbs,
                    rand.join(",")
                );
            }
        }
        match &self.link {
            None => s.push_str("\"link\":null,"),
            Some(l) => {
                let _ = write!(
                    s,
                    "\"link\":{{\"peer\":{:?},\"bandwidth_gbs\":{:.3},\"rtt_us\":{:.0}}},",
                    l.peer, l.bandwidth_gbs, l.rtt_us
                );
            }
        }
        let _ = write!(s, "\"probed_at_unix\":{}}}", self.probed_at_unix);
        s
    }
}

fn opt(v: Option<u64>) -> String {
    v.map_or_else(|| "null".into(), |v| v.to_string())
}

/// A peer link measurement, behind a trait so tests use a fake.
pub trait LinkMeter {
    /// Measure the link to `peer` (`host:port`).
    ///
    /// # Errors
    /// When the peer cannot be reached or does not echo.
    fn measure(&self, peer: &str) -> Result<LinkProbe, String>;
}

/// Measures by sending a payload to a TCP echo server and reading it back.
#[derive(Clone, Copy, Debug)]
pub struct TcpEcho {
    /// Payload size, bytes.
    pub payload_bytes: usize,
}

impl Default for TcpEcho {
    fn default() -> Self {
        Self { payload_bytes: 64 * MIB }
    }
}

impl LinkMeter for TcpEcho {
    fn measure(&self, peer: &str) -> Result<LinkProbe, String> {
        let mut c = TcpStream::connect(peer).map_err(|e| e.to_string())?;
        c.set_nodelay(true).map_err(|e| e.to_string())?;
        let mut one = [0u8; 1];
        let t = Instant::now();
        c.write_all(&[7]).map_err(|e| e.to_string())?;
        c.read_exact(&mut one).map_err(|e| e.to_string())?;
        let rtt_us = t.elapsed().as_secs_f64() * 1e6;
        // Send and receive concurrently so neither side's buffer stalls.
        let mut rx = c.try_clone().map_err(|e| e.to_string())?;
        let n = self.payload_bytes;
        let t = Instant::now();
        let reader = std::thread::spawn(move || {
            let mut buf = vec![0u8; MIB];
            let mut got = 0usize;
            while got < n {
                match rx.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(k) => got += k,
                }
            }
            got
        });
        let block = vec![0x5a_u8; MIB];
        let mut sent = 0usize;
        while sent < n {
            let k = block.len().min(n - sent);
            c.write_all(&block[..k]).map_err(|e| e.to_string())?;
            sent += k;
        }
        let got = reader.join().map_err(|_| "reader panicked".to_string())?;
        if got < n {
            return Err(format!("peer echoed {got} of {n} bytes"));
        }
        let secs = t.elapsed().as_secs_f64().max(1e-9);
        #[allow(clippy::cast_precision_loss)]
        Ok(LinkProbe { peer: peer.to_string(), bandwidth_gbs: n as f64 / secs / 1e9, rtt_us })
    }
}

/// Serve the echo [`TcpEcho`] measures: accept one connection on `listener`
/// and send back every byte until it closes. A node runs this on a port it
/// chooses; tests run it on loopback.
///
/// # Errors
/// On a socket error.
pub fn serve_echo_once(listener: &TcpListener) -> std::io::Result<()> {
    let (mut s, _) = listener.accept()?;
    s.set_nodelay(true)?;
    let mut buf = vec![0u8; MIB];
    loop {
        let k = s.read(&mut buf)?;
        if k == 0 {
            return Ok(());
        }
        s.write_all(&buf[..k])?;
    }
}

/// Settings for [`probe`].
#[derive(Clone, Debug)]
pub struct ProbeOptions {
    /// Host memory kept back from the usable figure, bytes.
    pub reserve_bytes: u64,
    /// Directory to test the SSD on; `None` skips the disk test.
    pub storage_dir: Option<PathBuf>,
    /// Test file size, bytes; clamped to [`MAX_TEST_BYTES`].
    pub test_bytes: u64,
    /// Random reads per block size.
    pub random_reads: u32,
    /// Peer `host:port` for the link test; `None` skips it.
    pub peer: Option<String>,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self { reserve_bytes: 2 * GIB, storage_dir: None, test_bytes: GIB, random_reads: 500, peer: None }
    }
}

/// Probe this machine. The disk test writes one file of at most
/// [`MAX_TEST_BYTES`] in `storage_dir` and removes it; a failed disk or link
/// test leaves that field `None` rather than failing the probe.
#[must_use]
pub fn probe(opts: &ProbeOptions, link: &dyn LinkMeter) -> Capability {
    let machine = Machine::from_env_or_detect().unwrap_or_else(|_| Machine::detect());
    let host = host_memory().unwrap_or(HostMemory { total_bytes: 0, available_bytes: 0 });
    let (memory_kind, accelerator_bytes) = accelerator_memory(&machine);
    let storage = opts.storage_dir.as_deref().and_then(|d| probe_storage(d, opts.test_bytes, opts.random_reads).ok());
    let link = opts.peer.as_deref().and_then(|p| link.measure(p).ok());
    Capability {
        machine,
        memory_kind,
        accelerator_bytes,
        usable_host_bytes: host.available_bytes.saturating_sub(opts.reserve_bytes),
        reserve_bytes: opts.reserve_bytes,
        host,
        storage,
        link,
        probed_at_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
    }
}

/// `MemTotal` and `MemAvailable` from `/proc/meminfo` text.
#[must_use]
pub fn parse_meminfo(text: &str) -> Option<HostMemory> {
    let field = |name: &str| {
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(name)?.strip_prefix(':')?;
            rest.trim().trim_end_matches("kB").trim().parse::<u64>().ok().map(|k| k * 1024)
        })
    };
    Some(HostMemory { total_bytes: field("MemTotal")?, available_bytes: field("MemAvailable")? })
}

fn host_memory() -> Option<HostMemory> {
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// Memory kind and discrete memory size. Unified for Apple silicon and for an
/// NVIDIA device whose driver reports no dedicated memory (GB10); discrete
/// memory is read from `nvidia-smi` or the amdgpu sysfs total. Overridable
/// with `PRAECISE_ACCELERATOR_MEMORY_GIB` (discrete, size) or
/// `PRAECISE_UNIFIED_MEMORY=1`.
fn accelerator_memory(machine: &Machine) -> (MemoryKind, Option<u64>) {
    if std::env::var("PRAECISE_UNIFIED_MEMORY").is_ok_and(|v| v == "1") {
        return (MemoryKind::Unified, None);
    }
    if let Some(g) = std::env::var("PRAECISE_ACCELERATOR_MEMORY_GIB").ok().and_then(|v| v.parse::<u64>().ok()) {
        return (MemoryKind::Discrete, Some(g * GIB));
    }
    let gpu = |v: Vendor| machine.has_kind(v, Kind::Gpu);
    if gpu(Vendor::Apple) {
        return (MemoryKind::Unified, None);
    }
    if gpu(Vendor::Nvidia) {
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            let mibs: Vec<u64> = text.lines().filter_map(|l| l.trim().parse::<u64>().ok()).collect();
            return match mibs.iter().max() {
                Some(m) => (MemoryKind::Discrete, Some(m * (1 << 20))),
                None => (MemoryKind::Unified, None),
            };
        }
        return (MemoryKind::Discrete, None);
    }
    if gpu(Vendor::Amd) {
        let total = (0..8).find_map(|i| {
            std::fs::read_to_string(format!("/sys/class/drm/card{i}/device/mem_info_vram_total"))
                .ok()
                .and_then(|t| t.trim().parse::<u64>().ok())
        });
        return (MemoryKind::Discrete, total);
    }
    if machine.is_cpu_only() { (MemoryKind::HostOnly, None) } else { (MemoryKind::Discrete, None) }
}

/// Read-test one directory: write a test file, read it back sequentially and
/// at random, remove it.
///
/// # Errors
/// When the file cannot be created, written or read.
pub fn probe_storage(dir: &Path, test_bytes: u64, random_reads: u32) -> std::io::Result<StorageProbe> {
    let size = (test_bytes.min(MAX_TEST_BYTES) / MIB as u64).max(1) * MIB as u64;
    let path = dir.join(format!("praecise-probe-{}.tmp", std::process::id()));
    let result = run_storage(&path, size, random_reads, dir);
    let _ = std::fs::remove_file(&path);
    result
}

fn run_storage(path: &Path, size: u64, random_reads: u32, dir: &Path) -> std::io::Result<StorageProbe> {
    {
        let mut f = std::fs::File::create(path)?;
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        let mut block = vec![0u8; MIB];
        for _ in 0..size / MIB as u64 {
            for w in block.as_chunks_mut::<8>().0 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *w = x.to_le_bytes();
            }
            f.write_all(&block)?;
        }
        f.sync_all()?;
    }
    let (file, direct) = open_for_read(path)?;
    // An aligned window inside an over-allocated buffer: safe code, no
    // allocator tricks.
    let mut backing = vec![0u8; MIB + ALIGN];
    let off = (ALIGN - backing.as_ptr() as usize % ALIGN) % ALIGN;
    let buf = &mut backing[off..off + MIB];
    let t = Instant::now();
    let mut pos = 0u64;
    while pos < size {
        let n = read_at(&file, &mut buf[..], pos)?;
        if n == 0 {
            break;
        }
        pos += n as u64;
    }
    #[allow(clippy::cast_precision_loss)]
    let seq_read_gbs = pos as f64 / t.elapsed().as_secs_f64().max(1e-9) / 1e9;
    let mut random_iops = Vec::new();
    let mut x = 0x2545_f491_4f6c_dd1d_u64;
    for &bs in &RANDOM_BLOCKS {
        let slots = size / bs as u64;
        let t = Instant::now();
        for _ in 0..random_reads {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            read_at(&file, &mut buf[..bs], (x % slots) * bs as u64)?;
        }
        random_iops.push((bs, f64::from(random_reads) / t.elapsed().as_secs_f64().max(1e-9)));
    }
    Ok(StorageProbe { dir: dir.to_path_buf(), direct, test_bytes: size, seq_read_gbs, random_iops })
}

#[cfg(unix)]
fn read_at(f: &std::fs::File, buf: &mut [u8], pos: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, pos)
}

#[cfg(not(unix))]
fn read_at(f: &std::fs::File, buf: &mut [u8], pos: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, pos)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_DIRECT: i32 = 0o40000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o200000;

/// Open for reading with `O_DIRECT` where the platform and filesystem allow,
/// otherwise buffered.
fn open_for_read(path: &Path) -> std::io::Result<(std::fs::File, bool)> {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if let Ok(f) = std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
            // tmpfs accepts the flag at open on some kernels and fails the
            // read; a one-block read tells.
            let mut backing = vec![0u8; 2 * ALIGN];
            let off = (ALIGN - backing.as_ptr() as usize % ALIGN) % ALIGN;
            if read_at(&f, &mut backing[off..off + ALIGN], 0).is_ok() {
                return Ok((f, true));
            }
        }
    }
    Ok((std::fs::File::open(path)?, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeLink;
    impl LinkMeter for FakeLink {
        fn measure(&self, peer: &str) -> Result<LinkProbe, String> {
            Ok(LinkProbe { peer: peer.into(), bandwidth_gbs: 1.25, rtt_us: 300.0 })
        }
    }

    #[test]
    fn meminfo_parses() {
        let m = parse_meminfo("MemTotal:  1000 kB\nMemFree: 5 kB\nMemAvailable:   600 kB\n").unwrap();
        assert_eq!((m.total_bytes, m.available_bytes), (1_024_000, 614_400));
        assert!(parse_meminfo("nothing").is_none());
    }

    #[test]
    fn fake_link_is_used_and_reserve_subtracts() {
        let opts = ProbeOptions { peer: Some("10.0.0.2:9".into()), ..ProbeOptions::default() };
        let c = probe(&opts, &FakeLink);
        assert_eq!(c.link.as_ref().unwrap().peer, "10.0.0.2:9");
        assert_eq!(c.usable_host_bytes, c.host.available_bytes.saturating_sub(opts.reserve_bytes));
        assert!(c.to_json().contains("\"bandwidth_gbs\":1.250"));
    }

    #[test]
    fn tcp_echo_measures_loopback() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = std::thread::spawn(move || serve_echo_once(&l));
        let r = TcpEcho { payload_bytes: 8 * MIB }.measure(&addr).unwrap();
        assert!(r.bandwidth_gbs > 0.0 && r.rtt_us > 0.0);
        h.join().unwrap().unwrap();
    }

    #[test]
    fn storage_probe_stays_small_and_cleans_up() {
        let dir = std::env::temp_dir();
        let s = probe_storage(&dir, 8 * MIB as u64, 50).unwrap();
        assert_eq!(s.test_bytes, 8 * MIB as u64);
        assert!(s.seq_read_gbs > 0.0);
        assert_eq!(s.random_iops.len(), RANDOM_BLOCKS.len());
        let left = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("praecise-probe-"))
            .count();
        assert_eq!(left, 0);
    }
}
