//! Run in its own process because ds4 has global device state.
#![cfg(feature = "metal")]

use std::ffi::{c_int, c_void};

unsafe extern "C" {
    fn ds4_gpu_init() -> c_int;
    fn ds4_gpu_cleanup();
    fn ds4_gpu_tensor_alloc(bytes: u64) -> *mut c_void;
    fn ds4_gpu_tensor_free(tensor: *mut c_void);
    fn ds4_gpu_tensor_write(t: *mut c_void, offset: u64, data: *const f32, bytes: u64) -> c_int;
    fn ds4_gpu_tensor_read(t: *const c_void, offset: u64, data: *mut f32, bytes: u64) -> c_int;
    fn ds4_gpu_add_tensor(out: *mut c_void, a: *const c_void, b: *const c_void, n: u32) -> c_int;
}

#[test]
#[ignore = "requires a usable Metal device"]
fn embedded_metal_dispatch() {
    // SAFETY: the three buffers are live for the complete synchronous operation.
    // The test process owns the backend and exits on any failed assertion.
    unsafe {
        assert_eq!(ds4_sys::pd4_abi_version(), ds4_sys::SHIM_ABI_VERSION);
        assert_ne!(ds4_gpu_init(), 0, "could not initialize DS4 Metal");
        let input = std::array::from_fn::<_, 513, _>(|i| i as f32 - 256.0);
        let mut output = [0f32; 513];
        let bytes = size_of_val(&input) as u64;
        let [a, b, out] = std::array::from_fn(|_| ds4_gpu_tensor_alloc(bytes));
        for t in [a, b, out] {
            assert!(!t.is_null());
        }
        for t in [a, b] {
            assert_ne!(ds4_gpu_tensor_write(t, 0, input.as_ptr(), bytes), 0);
        }
        assert_ne!(ds4_gpu_add_tensor(out, a, b, input.len() as u32), 0);
        assert_ne!(ds4_gpu_tensor_read(out, 0, output.as_mut_ptr(), bytes), 0);
        for t in [a, b, out] {
            ds4_gpu_tensor_free(t);
        }
        ds4_gpu_cleanup();
        assert_eq!(output, input.map(|v| 2.0 * v));
    }
}
