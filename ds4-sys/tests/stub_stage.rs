//! The CPU build carries the stub stage functions of the patch: they refuse
//! with a message instead of failing to link.
#![cfg(not(any(feature = "cuda", feature = "metal")))]

use std::ffi::{CStr, c_char};

#[test]
fn the_cpu_stub_refuses_with_a_message() {
    let mut err = [0 as c_char; 256];
    let tokens = [1_i32];
    let mut out = [0f32; 8];
    // SAFETY: the stub ignores the null session; the buffers are valid.
    let rc = unsafe {
        ds4_sys::pd4_stage_embed(
            std::ptr::null_mut(),
            tokens.as_ptr(),
            1,
            out.as_mut_ptr(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert_ne!(rc, 0);
    // SAFETY: the stub NUL-terminates what it writes.
    let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
    assert!(msg.contains("GPU build"), "{msg}");
    assert_eq!(
        unsafe { ds4_sys::pd4_stage_max_tokens(std::ptr::null_mut()) },
        0
    );
}
