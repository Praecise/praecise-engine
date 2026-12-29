//! cudarc / cuBLAS expert-compute backend (NVIDIA).
//!
//! The NVIDIA half of the hybrid GPU path: `Y = X · Wᵀ` runs as a single
//! cuBLAS SGEMM. Grouped-GEMM is inherent — the whole token batch is one GEMM
//! against one uploaded weight. Quantized weights are dequantized on the host
//! and uploaded dense.
//!
//! Compiled only under the `cuda` feature. [`CudaCompute::try_new`] returns `None`
//! when the CUDA device does not initialise, which `ComputeBackend::select`
//! reports as an error on an NVIDIA machine.
//!
//! ## Column-major mapping
//! cuBLAS is column-major. Host arrays are row-major. A row-major `A: [r, c]`
//! is bit-identical to a column-major `Aᵀ: [c, r]`. We want row-major
//! `Y[n,m] = X[n,k] · W[m,k]ᵀ`. Reading everything as its column-major
//! transpose, this is `Yᵀ[m,n] = W[k,m]?`… — concretely we call
//! `sgemm(op_a = T on W, op_b = N on X)` producing the column-major
//! `[m, n]` result whose row-major reading is exactly `Y[n, m]`.

use ndarray::{Array2, ArrayView2};
use parking_lot::Mutex;

use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{CudaContext, CudaStream};

use crate::compute::{ExpertCompute, Weight};

/// A CUDA device + cuBLAS handle.
pub struct CudaCompute {
    stream: std::sync::Arc<CudaStream>,
    blas: CudaBlas,
    /// cuBLAS handle is not `Sync` for concurrent submission; serialize.
    lock: Mutex<crate::device_cache::DeviceCache<cudarc::driver::CudaSlice<f32>>>,
}

// SAFETY: all device/handle access is serialized through `lock`; the raw
// handles are only touched while that mutex is held.
unsafe impl Send for CudaCompute {}
unsafe impl Sync for CudaCompute {}

impl CudaCompute {
    /// Try to initialize CUDA device 0 and a cuBLAS handle. Returns `None`
    /// when no device is present or driver init fails.
    pub fn try_new() -> Option<Self> {
        let ctx = CudaContext::new(0).ok()?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).ok()?;
        Some(Self {
            stream,
            blas,
            lock: Mutex::new(crate::device_cache::DeviceCache::from_env()),
        })
    }

    fn run(&self, x: ArrayView2<'_, f32>, w: &Weight<'_>, key: Option<u64>) -> Array2<f32> {
        let mut cache = self.lock.lock();
        let (m, k) = w.dim();
        let n = x.nrows();
        debug_assert_eq!(x.ncols(), k);

        let x_contig = x.as_standard_layout();
        let x_contig = x_contig.as_slice().expect("standard layout");

        let x_dev = self.stream.clone_htod(x_contig).expect("htod x");
        let w_dev = cache.get(key, w, |data| self.stream.clone_htod(data).expect("htod w"));
        let mut y_dev = self.stream.alloc_zeros::<f32>(n * m).expect("alloc y");

        // Column-major view: X row-major [n,k] == col-major [k,n];
        // W row-major [m,k] == col-major [k,m]. We compute
        //   C[m,n] (col-major) = op(W)·op(X)
        // with op(W)=T (k,m -> m,k), op(X)=N (k,n). Leading dims are the
        // col-major strides: lda(W)=k, ldb(X)=k, ldc=m. The col-major C[m,n]
        // read row-major is Y[n,m] = X·Wᵀ.
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: m as i32,
            n: n as i32,
            k: k as i32,
            alpha: 1.0f32,
            lda: k as i32,
            ldb: k as i32,
            beta: 0.0f32,
            ldc: m as i32,
        };
        // SAFETY: buffers are sized n*k, m*k, n*m as the config requires.
        unsafe {
            self.blas
                .gemm(cfg, w_dev.as_ref(), &x_dev, &mut y_dev)
                .expect("cublas sgemm");
        }

        let out = self.stream.clone_dtoh(&y_dev).expect("dtoh y");
        Array2::from_shape_vec((n, m), out).expect("shape matches n*m")
    }
}

impl ExpertCompute for CudaCompute {
    fn matmul_xt(&self, x: ArrayView2<'_, f32>, w: &Weight<'_>) -> Array2<f32> {
        self.run(x, w, None)
    }

    fn expert_matmul(
        &self,
        x: ArrayView2<'_, f32>,
        projection: crate::exec::ExpertProjection<'_>,
    ) -> Array2<f32> {
        self.run(x, &projection.weight, Some(projection.key))
    }

    fn tag(&self) -> &'static str {
        "cuda"
    }
}
