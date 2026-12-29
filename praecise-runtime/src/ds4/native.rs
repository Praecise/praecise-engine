//! The linked ds4 library as a [`ModelBackend`].

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use ds4_sys as sys;

use super::engine::Ds4Engine;
pub use super::native_stage::Ds4Stage;
use super::plan::{DEFAULT_CONTEXT, MemoryPlan, ds4_needs};
use super::stage::StageRunner;
use crate::backend::Backend;
use crate::kv_migration::{KvBlob, ModelFingerprint};
use crate::model_backend::{
    BackendBudget, BackendCaps, BackendStats, LayerRange, MemoryNeeds, ModelBackend, ModelSpec, Prefill, PrefixError,
    SampleParams, SeqId,
};
use super::probe::{Layout, probe_file};
use super::{Ds4Error, Result};

/// How to open a ds4 model.
#[derive(Debug, Clone)]
pub struct OpenOptions {
    /// Context size of the session.
    pub context_size: u32,
    /// The memory split, from the budget the node granted ds4.
    pub memory: MemoryPlan,
    /// Run on the CUDA backend (needs the `ds4-cuda` feature).
    pub cuda: bool,
    /// Use native Metal. Clear both GPU switches to force CPU.
    #[cfg(feature = "ds4-metal")]
    pub metal: bool,
    /// CPU threads; `0` lets ds4 choose.
    pub threads: u32,
}

impl OpenOptions {
    /// Force the CPU even in a GPU build.
    pub fn use_cpu(&mut self) {
        self.cuda = false;
        #[cfg(feature = "ds4-metal")]
        {
            self.metal = false;
        }
    }

    /// Requested device for diagnostics.
    #[must_use]
    pub fn backend_name(&self) -> &'static str {
        #[cfg(feature = "ds4-metal")]
        if self.metal {
            return "metal";
        }
        if self.cuda { "cuda" } else { "cpu" }
    }

    /// GPU when the build has it, `memory` as planned, the default context.
    #[must_use]
    pub fn new(memory: MemoryPlan) -> Self {
        Self {
            context_size: DEFAULT_CONTEXT,
            memory,
            cuda: cfg!(feature = "ds4-cuda"),
            #[cfg(feature = "ds4-metal")]
            metal: true,
            threads: 0,
        }
    }
}

/// A ds4 model and its one session.
#[derive(Debug)]
pub struct NativeCore {
    engine: *mut sys::ds4_engine,
    session: *mut sys::ds4_session,
    stats: BackendStats,
    /// Identity of the weights, for the prefix store; see
    /// [`NativeCore::with_model_fingerprint`].
    fingerprint: Option<ModelFingerprint>,
}

// SAFETY: the pointers are owned by this value and used only through `&mut
// self` or `&self` methods that ds4 documents as single-threaded per engine;
// `Ds4Engine` serialises every call behind a mutex.
unsafe impl Send for NativeCore {}

/// Set when ds4 gave up on an open by calling `exit()` (which the shim turns
/// into an error return). ds4 keeps a process-wide instance lock it does not
/// release on that path, so no further open in this process can succeed.
static FAILED_OPEN: AtomicBool = AtomicBool::new(false);

/// Open the ds4 model at `path` as an engine.
///
/// The header is probed first: a file that is not an Ergo file in the ds4
/// layout is refused here, before ds4 sees it. ds4 reads the file with SSD
/// streaming on: the routed experts stay on disk and the cache of
/// `options.memory` holds the hot ones.
///
/// ds4 holds a lock (`DS4_LOCK_FILE`, default `/tmp/ds4.lock`) for the life
/// of the process, so it refuses to open beside another ds4 process, and
/// beside a second engine of this process.
///
/// # Errors
/// When the file is unreadable or not a ds4-layout file, when ds4 refuses it
/// or the options (it reports the reason on its stderr), or when the session
/// cannot be created. An open ds4 abandoned with `exit()` fails every later
/// open of the process; restart the host.
pub fn open(path: &Path, options: &OpenOptions) -> Result<Ds4Engine<NativeCore>> {
    let (engine, session) = open_raw(path, options, None)?;
    Ok(Ds4Engine::new(NativeCore { engine, session, stats: BackendStats::default(), fingerprint: None }))
}

/// Open the model and its session: all layers, or the stage `range`
/// (inclusive). Shared by [`open`] and [`Ds4Stage`]; the failed-open flag and
/// the ds4 process lock are the same for both.
pub(super) fn open_raw(
    path: &Path,
    options: &OpenOptions,
    range: Option<(u32, u32)>,
) -> Result<(*mut sys::ds4_engine, *mut sys::ds4_session)> {
    if FAILED_OPEN.load(Ordering::Relaxed) {
        return Err(Ds4Error::Engine(
            "an earlier ds4 open failed in this process; restart the host".into(),
        ));
    }
    let probe = probe_file(path)?;
    if probe.layout() != Layout::Ds4 {
        return Err(Ds4Error::Engine(format!(
            "{} is not an Ergo file in the ds4 layout",
            path.display()
        )));
    }
    // SAFETY: a plain call returning a constant.
    let abi = unsafe { sys::pd4_abi_version() };
    if abi != sys::SHIM_ABI_VERSION {
        return Err(Ds4Error::Engine(format!(
            "shim ABI {abi}, expected {}",
            sys::SHIM_ABI_VERSION
        )));
    }
    if options.cuda && !cfg!(feature = "ds4-cuda") {
        return Err(Ds4Error::Engine(
            "the CUDA backend needs the `ds4-cuda` feature".into(),
        ));
    }
    let c_path = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| Ds4Error::Engine("the model path holds a NUL".into()))?;
    let ctx = c_int::try_from(options.context_size)
        .map_err(|_| Ds4Error::Engine("context size".into()))?;
    let params = sys::pd4_open_params {
        cuda: c_int::from(options.cuda),
        context_size: ctx,
        n_threads: c_int::try_from(options.threads).unwrap_or(0),
        ssd_streaming: 1,
        cache_experts: 0,
        cache_bytes: options.memory.cache_bytes,
        gpu_vram_bytes: options.memory.gpu_vram_bytes,
        layer_range: c_int::from(range.is_some()),
        layer_lo: range.map_or(0, |r| r.0),
        layer_hi: range.map_or(0, |r| r.1),
    };
    let mut engine = std::ptr::null_mut();
    let open = sys::pd4_open;
    #[cfg(feature = "ds4-metal")]
    let open = if options.metal { sys::pd4_open_metal } else { open };
    // SAFETY: `c_path` and `params` outlive the call; `engine` is an out slot.
    let rc = unsafe { open(c_path.as_ptr(), &raw const params, &raw mut engine) };
    if rc != 0 || engine.is_null() {
        if rc == -2 {
            FAILED_OPEN.store(true, Ordering::Relaxed);
        }
        return Err(Ds4Error::Engine(format!(
            "could not open {} (code {rc})",
            path.display()
        )));
    }
    let mut session = std::ptr::null_mut();
    // SAFETY: `engine` is open; `session` is an out slot.
    let rc = unsafe { sys::pd4_session_create(&raw mut session, engine, ctx) };
    if rc != 0 || session.is_null() {
        // SAFETY: `engine` was opened above and is not used again.
        unsafe { sys::ds4_engine_close(engine) };
        if rc == -2 {
            FAILED_OPEN.store(true, Ordering::Relaxed);
        }
        return Err(Ds4Error::Engine(format!(
            "could not create a session of {ctx} tokens (code {rc})"
        )));
    }
    Ok((engine, session))
}

impl NativeCore {
    /// Give the weights' identity (the digest the host fetched them by, or
    /// [`ModelFingerprint::of_file`]) so the prefix store can save and restore
    /// this session; without it both are unsupported.
    #[must_use]
    pub fn with_model_fingerprint(mut self, model: ModelFingerprint) -> Self {
        self.fingerprint = Some(model);
        self
    }

    /// The tokens the session's checkpoint holds.
    fn held_tokens(&self) -> Vec<i32> {
        // SAFETY: the session is live; the list it returns is its own and is
        // copied before any other call.
        unsafe {
            let t = sys::ds4_session_tokens(self.session);
            if t.is_null() || (*t).v.is_null() {
                return Vec::new();
            }
            std::slice::from_raw_parts((*t).v, usize::try_from((*t).len).unwrap_or(0)).to_vec()
        }
    }

    /// ds4's own session payload, through an anonymous file.
    fn payload_out(&mut self) -> std::result::Result<Vec<u8>, String> {
        let mut err = [0 as c_char; 512];
        // SAFETY: `fp` is a fresh anonymous file closed before return; the
        // session is live; `buf` is sized to what was written.
        unsafe {
            let fp = libc::tmpfile();
            if fp.is_null() {
                return Err("no temporary file for the session payload".into());
            }
            let rc = sys::ds4_session_save_payload(self.session, fp.cast(), err.as_mut_ptr(), err.len());
            let len = if rc == 0 && libc::fflush(fp) == 0 { libc::ftell(fp) } else { -1 };
            let mut buf = vec![0u8; usize::try_from(len).unwrap_or(0)];
            let ok = len >= 0 && {
                libc::rewind(fp);
                libc::fread(buf.as_mut_ptr().cast(), 1, buf.len(), fp) == buf.len()
            };
            libc::fclose(fp);
            if rc != 0 || !ok {
                return Err(format!("saving the session payload: {}", message(&err)));
            }
            Ok(buf)
        }
    }

    /// Load ds4's session payload from `payload`.
    fn payload_in(&mut self, payload: &[u8]) -> std::result::Result<(), String> {
        let mut err = [0 as c_char; 512];
        // SAFETY: as `payload_out`; the file holds exactly `payload`.
        unsafe {
            let fp = libc::tmpfile();
            if fp.is_null() {
                return Err("no temporary file for the session payload".into());
            }
            let wrote = libc::fwrite(payload.as_ptr().cast(), 1, payload.len(), fp) == payload.len();
            libc::rewind(fp);
            let rc = if wrote {
                sys::ds4_session_load_payload(self.session, fp.cast(), payload.len() as u64, err.as_mut_ptr(), err.len())
            } else {
                1
            };
            libc::fclose(fp);
            if rc != 0 {
                sys::ds4_session_invalidate(self.session);
                return Err(format!("loading the session payload: {}", message(&err)));
            }
            Ok(())
        }
    }
}

impl Drop for NativeCore {
    fn drop(&mut self) {
        // SAFETY: both were created by `open` and are freed once, session
        // first.
        unsafe {
            sys::ds4_session_free(self.session);
            sys::ds4_engine_close(self.engine);
        }
    }
}

unsafe extern "C" fn cancelled(ud: *mut c_void) -> bool {
    // SAFETY: `ud` is the `&AtomicBool` `prefill` registered, live until it
    // unregisters it.
    unsafe { &*ud.cast::<AtomicBool>() }.load(Ordering::Relaxed)
}

fn message(buf: &[c_char]) -> String {
    // SAFETY: ds4 NUL-terminates what it writes; the buffer starts zeroed.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn options_of(spec: &ModelSpec, budget: &BackendBudget) -> OpenOptions {
    OpenOptions {
        context_size: spec.context_size,
        memory: MemoryPlan::from(budget),
        cuda: spec.accelerated && cfg!(feature = "ds4-cuda"),
        #[cfg(feature = "ds4-metal")]
        metal: spec.accelerated,
        threads: spec.threads,
    }
}

impl NativeCore {
    fn one_sequence(seq: SeqId) -> Result<()> {
        if seq == 0 {
            Ok(())
        } else {
            Err(Ds4Error::Engine(format!("ds4 holds one sequence; sequence {seq} does not exist")))
        }
    }
}

impl ModelBackend for NativeCore {
    type Error = Ds4Error;

    fn kind() -> Backend {
        Backend::Ds4
    }

    fn needs(spec: &ModelSpec) -> Result<MemoryNeeds> {
        let probe = probe_file(&spec.path)?;
        if probe.layout() != Layout::Ds4 {
            return Err(Ds4Error::Engine(format!(
                "{} is not an Ergo file in the ds4 layout",
                spec.path.display()
            )));
        }
        Ok(ds4_needs(None))
    }

    fn load(spec: &ModelSpec, budget: &BackendBudget) -> Result<Self> {
        let (engine, session) = open_raw(&spec.path, &options_of(spec, budget), None)?;
        Ok(NativeCore { engine, session, stats: BackendStats::default(), fingerprint: None })
    }

    fn load_stage(
        spec: &ModelSpec,
        budget: &BackendBudget,
        range: LayerRange,
    ) -> Result<Option<Box<dyn StageRunner>>> {
        let stage = Ds4Stage::open_with(&spec.path, range.lo, range.hi, &options_of(spec, budget))?;
        Ok(Some(Box::new(stage)))
    }

    fn capabilities(&self) -> BackendCaps {
        // SAFETY: the session is live.
        let ctx = unsafe { sys::ds4_session_ctx(self.session) };
        BackendCaps { max_sequences: 1, context_size: u32::try_from(ctx).unwrap_or(0), stages: true }
    }

    fn encode_chat(&mut self, system: Option<&str>, prompt: &str) -> Result<Vec<i32>> {
        let system = system
            .map(CString::new)
            .transpose()
            .map_err(|_| Ds4Error::Engine("the system prompt holds a NUL".into()))?;
        let prompt =
            CString::new(prompt).map_err(|_| Ds4Error::Engine("the prompt holds a NUL".into()))?;
        let mut tokens = sys::ds4_tokens::empty();
        // SAFETY: strings outlive the call; `tokens` is freed below.
        unsafe {
            sys::ds4_encode_chat_prompt(
                self.engine,
                system.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                prompt.as_ptr(),
                sys::DS4_THINK_NONE,
                &raw mut tokens,
            );
        }
        let out = if tokens.v.is_null() || tokens.len < 0 {
            Vec::new()
        } else {
            // SAFETY: ds4 filled `len` ints at `v`.
            unsafe {
                std::slice::from_raw_parts(tokens.v, usize::try_from(tokens.len).unwrap_or(0))
            }
            .to_vec()
        };
        // SAFETY: `tokens` came from ds4.
        unsafe { sys::ds4_tokens_free(&raw mut tokens) };
        if out.is_empty() {
            return Err(Ds4Error::Engine("the prompt rendered to no tokens".into()));
        }
        Ok(out)
    }

    fn prefill(&mut self, seq: SeqId, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill> {
        Self::one_sequence(seq)?;
        let started = std::time::Instant::now();
        let mut v = tokens.to_vec();
        let list = sys::ds4_tokens {
            v: v.as_mut_ptr(),
            len: c_int::try_from(v.len()).map_err(|_| Ds4Error::Engine("prompt length".into()))?,
            cap: c_int::try_from(v.len()).map_err(|_| Ds4Error::Engine("prompt length".into()))?,
        };
        let mut err = [0 as c_char; 512];
        // SAFETY: `cancel` outlives the sync and is unregistered right after;
        // `list` points at `v`, which is alive and not freed by ds4 (sync only
        // reads it).
        let rc = unsafe {
            sys::ds4_session_set_cancel(
                self.session,
                Some(cancelled),
                std::ptr::from_ref(cancel).cast_mut().cast(),
            );
            let rc =
                sys::ds4_session_sync(self.session, &raw const list, err.as_mut_ptr(), err.len());
            sys::ds4_session_set_cancel(self.session, None, std::ptr::null_mut());
            rc
        };
        self.stats.record_prefill(tokens.len(), started.elapsed().as_secs_f64());
        match rc {
            0 => Ok(Prefill::Done),
            sys::DS4_SESSION_SYNC_INTERRUPTED => Ok(Prefill::Cancelled),
            _ => Err(Ds4Error::Engine(format!(
                "prefill failed: {}",
                message(&err)
            ))),
        }
    }

    fn sample(&mut self, _seq: SeqId, params: &SampleParams, rng: &mut u64) -> i32 {
        // SAFETY: the session is live; `rng` is a valid slot.
        unsafe { sys::ds4_session_sample(self.session, params.temperature, 0, params.top_p, params.min_p, rng) }
    }

    fn decode(&mut self, batch: &[(SeqId, i32)]) -> Result<()> {
        let &[(seq, token)] = batch else {
            return Err(Ds4Error::Engine(format!("ds4 decodes one sequence at a time, not {}", batch.len())));
        };
        Self::one_sequence(seq)?;
        let started = std::time::Instant::now();
        let mut err = [0 as c_char; 512];
        // SAFETY: the session is live; `err` is a writable buffer.
        let rc = unsafe { sys::ds4_session_eval(self.session, token, err.as_mut_ptr(), err.len()) };
        self.stats.record_decode(1, started.elapsed().as_secs_f64());
        if rc == 0 {
            Ok(())
        } else {
            Err(Ds4Error::Engine(format!(
                "decode failed: {}",
                message(&err)
            )))
        }
    }

    fn is_stop(&self, token: i32) -> bool {
        // SAFETY: the engine is live.
        unsafe { sys::ds4_token_is_stop_for_think_mode(self.engine, token, sys::DS4_THINK_NONE) }
    }

    fn token_bytes(&self, token: i32) -> Vec<u8> {
        let mut len = 0usize;
        // SAFETY: the engine is live; the buffer is malloc()ed by ds4 and
        // freed here once.
        unsafe {
            let p = sys::ds4_token_text(self.engine, token, &raw mut len);
            if p.is_null() {
                return Vec::new();
            }
            let bytes = std::slice::from_raw_parts(p.cast::<u8>(), len).to_vec();
            libc::free(p.cast());
            bytes
        }
    }

    fn position(&self, _seq: SeqId) -> usize {
        // SAFETY: the session is live.
        usize::try_from(unsafe { sys::ds4_session_pos(self.session) }).unwrap_or(0)
    }

    fn model_digest(&self) -> Option<[u8; 32]> {
        self.fingerprint.map(|m| m.0)
    }

    /// Wraps ds4's own session payload (`ds4_session_save_payload`) in the
    /// KV blob; the payload is ds4's format and is not interpreted here.
    fn save_prefix(&mut self, seq: SeqId, tokens: &[i32]) -> std::result::Result<Vec<u8>, PrefixError<Ds4Error>> {
        Self::one_sequence(seq).map_err(PrefixError::Backend)?;
        let model = self.fingerprint.ok_or(PrefixError::Unsupported)?;
        if self.held_tokens() != tokens {
            return Err(PrefixError::Blob("the session does not hold exactly the tokens to save".into()));
        }
        let payload = self.payload_out().map_err(|e| PrefixError::Backend(Ds4Error::Engine(e)))?;
        Ok(KvBlob { model, prev_digest: [0; 32], base_pos: 0, tokens: tokens.to_vec(), payload }.encode())
    }

    fn restore_prefix(&mut self, seq: SeqId, blob: &[u8]) -> std::result::Result<Vec<i32>, PrefixError<Ds4Error>> {
        Self::one_sequence(seq).map_err(PrefixError::Backend)?;
        let model = self.fingerprint.ok_or(PrefixError::Unsupported)?;
        let b = KvBlob::decode(blob).map_err(|e| PrefixError::Blob(e.to_string()))?;
        if b.model != model {
            return Err(PrefixError::Blob("blob is from other weights".into()));
        }
        self.payload_in(&b.payload).map_err(PrefixError::Blob)?;
        if self.held_tokens() != b.tokens {
            // ds4 restored a different history than the blob names
            // SAFETY: the session is live.
            unsafe { sys::ds4_session_invalidate(self.session) };
            return Err(PrefixError::Blob("the restored session holds other tokens than the blob names".into()));
        }
        Ok(b.tokens)
    }

    fn prefill_suffix(
        &mut self,
        seq: SeqId,
        tokens: &[i32],
        cancel: &AtomicBool,
    ) -> std::result::Result<Prefill, PrefixError<Ds4Error>> {
        // ds4's sync takes the whole prompt and reuses the common prefix
        // with the checkpoint, so only the new tokens are prefilled.
        let mut whole = self.held_tokens();
        whole.extend_from_slice(tokens);
        self.prefill(seq, &whole, cancel).map_err(PrefixError::Backend)
    }

    fn stats(&self) -> BackendStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ds4::plan::GIB;

    fn options() -> OpenOptions {
        let mut options = OpenOptions::new(MemoryPlan { gpu_vram_bytes: 80 * GIB, cache_bytes: 36 * GIB + GIB / 2 });
        options.use_cpu();
        options
    }

    #[test]
    #[cfg(feature = "ds4-metal")]
    fn metal_is_the_default_and_cpu_is_explicit() {
        let opts = OpenOptions::new(MemoryPlan { gpu_vram_bytes: 80 * GIB, cache_bytes: 36 * GIB + GIB / 2 });
        assert_eq!(opts.backend_name(), "metal");
        assert_eq!(options().backend_name(), "cpu");
    }

    fn gguf(arch: &str, ds4_layout: bool) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(u64::from(1 + u8::from(ds4_layout)).to_le_bytes());
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, arch);
        if ds4_layout {
            string(&mut b, "ergo.attention.global_period");
            b.extend(4u32.to_le_bytes());
            b.extend(4u32.to_le_bytes());
        }
        b
    }

    fn tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("praecise-ds4-native-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("m.gguf");
        std::fs::write(&f, bytes).unwrap();
        f
    }

    #[test]
    fn the_shim_abi_matches() {
        // SAFETY: a plain call returning a constant.
        assert_eq!(unsafe { sys::pd4_abi_version() }, sys::SHIM_ABI_VERSION);
    }

    #[test]
    fn a_missing_file_is_refused_before_ds4_sees_it() {
        let err = open(Path::new("/nonexistent/ergo.gguf"), &options()).unwrap_err();
        assert!(matches!(err, Ds4Error::Io(_)), "{err}");
    }

    #[test]
    fn a_file_that_is_not_the_ds4_layout_is_refused_before_ds4_sees_it() {
        for (name, bytes) in [
            ("llama", gguf("llama", false)),
            ("upstream", gguf("ergo", false)),
            ("junk", b"nope".to_vec()),
        ] {
            let f = tmp(name, &bytes);
            assert!(open(&f, &options()).is_err(), "{name}");
        }
    }

    /// The one test that reaches ds4: a ds4-layout header with no model
    /// behind it. ds4 gives up with exit(); the process lives, the open is an
    /// error, and later opens say why they cannot work.
    #[test]
    fn ds4_giving_up_is_an_error_not_the_end_of_the_process() {
        let f = tmp("rejected", &gguf("ergo", true));
        let first = open(&f, &options()).unwrap_err();
        assert!(matches!(first, Ds4Error::Engine(_)), "{first}");
        let second = open(&f, &options()).unwrap_err().to_string();
        assert!(second.contains("earlier ds4 open failed"), "{second}");
    }
}
