//! Raw bindings to the subset of ds4 the Praecise engine drives.
//!
//! ds4 (antirez/ds4, MIT) is vendored as the `ds4/` submodule and built by
//! `build.rs`. Only opaque handles and plain functions cross this boundary;
//! the engine options are filled in C (`src/shim.c`), so no struct of ds4 is
//! mirrored here except the token vector, which is three plain fields.
#![allow(non_camel_case_types, missing_docs, missing_debug_implementations)]

use std::ffi::{c_char, c_int, c_void};

/// `ds4_engine`: a model opened for serving.
#[repr(C)]
pub struct ds4_engine {
    _p: [u8; 0],
}

/// `ds4_session`: one decoding state (KV cache and position).
#[repr(C)]
pub struct ds4_session {
    _p: [u8; 0],
}

/// `ds4_tokens`.
#[repr(C)]
#[derive(Debug)]
pub struct ds4_tokens {
    pub v: *mut c_int,
    pub len: c_int,
    pub cap: c_int,
}

impl ds4_tokens {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            v: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }
}

/// `ds4_think_mode::DS4_THINK_NONE`.
pub const DS4_THINK_NONE: c_int = 0;
/// `DS4_SESSION_SYNC_INTERRUPTED`: the cancel callback stopped the prefill.
pub const DS4_SESSION_SYNC_INTERRUPTED: c_int = 2;
/// Version of the shim ABI this crate was written against.
pub const SHIM_ABI_VERSION: c_int = 2;

/// Mirror of `pd4_open_params` in `src/shim.c`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct pd4_open_params {
    pub cuda: c_int,
    pub context_size: c_int,
    pub n_threads: c_int,
    pub ssd_streaming: c_int,
    pub cache_experts: u32,
    pub cache_bytes: u64,
    pub gpu_vram_bytes: u64,
    /// 1: open only layers `layer_lo..=layer_hi` (an Ergo stage).
    pub layer_range: c_int,
    pub layer_lo: u32,
    pub layer_hi: u32,
}

/// Mirror of `pd4_stage_info` in `src/shim.c`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct pd4_stage_info {
    pub n_layer: u32,
    pub lo: u32,
    pub hi: u32,
    pub hidden: u32,
    pub vocab: u32,
    pub n_swa: u32,
    pub has_embedding: c_int,
    pub has_head: c_int,
}

pub type ds4_cancel_fn = unsafe extern "C" fn(ud: *mut c_void) -> bool;

unsafe extern "C" {
    pub fn pd4_abi_version() -> c_int;
    /// Returns -2 when ds4 called exit() (the process is intact; the reason is
    /// on stderr).
    pub fn pd4_session_create(
        out: *mut *mut ds4_session,
        e: *mut ds4_engine,
        ctx_size: c_int,
    ) -> c_int;
    pub fn pd4_open(
        model_path: *const c_char,
        params: *const pd4_open_params,
        out: *mut *mut ds4_engine,
    ) -> c_int;

    #[cfg(feature = "metal")]
    pub fn pd4_open_metal(
        model_path: *const c_char,
        params: *const pd4_open_params,
        out: *mut *mut ds4_engine,
    ) -> c_int;

    pub fn ds4_engine_close(e: *mut ds4_engine);
    pub fn ds4_engine_is_ergo(e: *mut ds4_engine) -> bool;
    pub fn ds4_session_free(s: *mut ds4_session);
    pub fn ds4_session_set_cancel(s: *mut ds4_session, f: Option<ds4_cancel_fn>, ud: *mut c_void);
    pub fn ds4_session_sync(
        s: *mut ds4_session,
        prompt: *const ds4_tokens,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    pub fn ds4_session_sample(
        s: *mut ds4_session,
        temperature: f32,
        top_k: c_int,
        top_p: f32,
        min_p: f32,
        rng: *mut u64,
    ) -> c_int;
    pub fn ds4_session_eval(
        s: *mut ds4_session,
        token: c_int,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    pub fn ds4_session_pos(s: *mut ds4_session) -> c_int;
    pub fn ds4_session_ctx(s: *mut ds4_session) -> c_int;
    /// Tokens the session's checkpoint holds; owned by the session.
    pub fn ds4_session_tokens(s: *mut ds4_session) -> *const ds4_tokens;
    pub fn ds4_session_invalidate(s: *mut ds4_session);
    /// Write the session state to `fp` (a C `FILE *`).
    pub fn ds4_session_save_payload(s: *mut ds4_session, fp: *mut c_void, err: *mut c_char, errlen: usize) -> c_int;
    /// Read `payload_bytes` of session state from `fp` (a C `FILE *`).
    pub fn ds4_session_load_payload(
        s: *mut ds4_session,
        fp: *mut c_void,
        payload_bytes: u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_encode_chat_prompt(
        e: *mut ds4_engine,
        system: *const c_char,
        prompt: *const c_char,
        think_mode: c_int,
        out: *mut ds4_tokens,
    );
    pub fn ds4_tokens_free(tv: *mut ds4_tokens);
    /// Returns a malloc()ed buffer of `*len` bytes; free it with `free`.
    pub fn ds4_token_text(e: *mut ds4_engine, token: c_int, len: *mut usize) -> *mut c_char;
    pub fn ds4_token_is_stop_for_think_mode(e: *mut ds4_engine, token: c_int, mode: c_int) -> bool;

    /// Layer-range stage API (`src/shim.c`, over the `ds4_stage_*` functions
    /// of the ds4 patch). Hidden states are f32, `n_tokens * hidden` floats.
    /// All return 0 on success; a message is written to `err`.
    pub fn pd4_stage_info_get(e: *mut ds4_engine, out: *mut pd4_stage_info) -> c_int;
    pub fn pd4_stage_embed(
        s: *mut ds4_session,
        tokens: *const c_int,
        n: u32,
        out: *mut f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    pub fn pd4_stage_forward(
        s: *mut ds4_session,
        pos0: u32,
        n: u32,
        hidden_in: *const f32,
        hidden_out: *mut f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    pub fn pd4_stage_logits(
        s: *mut ds4_session,
        row: *const f32,
        logits: *mut f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    pub fn pd4_stage_rewind(
        s: *mut ds4_session,
        pos: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    pub fn pd4_stage_max_tokens(s: *mut ds4_session) -> u32;
    pub fn pd4_stage_pos(s: *mut ds4_session) -> u32;
    pub fn pd4_stage_reset(s: *mut ds4_session);
}
