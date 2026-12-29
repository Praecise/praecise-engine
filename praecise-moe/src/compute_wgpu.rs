//! wgpu WGSL expert-compute backend (cross-vendor GPU).
//!
//! The cross-vendor half of the hybrid GPU path: a WGSL compute shader runs
//! `Y = X · Wᵀ` on whatever adapter wgpu finds (Vulkan / Metal / DX12).
//! Each workgroup reduces four output columns over contiguous input lanes.
//! A single submission computes the fused first projection(s) and activation,
//! then the down projection. Only the final FFN result goes back to the CPU.
//! Packed GGUF projections can be read in place, without a host FP32 copy.
//!
//! Compiled only under the `wgpu` feature. [`WgpuCompute::try_new`] returns `None`
//! when no adapter is available, which `ComputeBackend::select` reports as an
//! error on a machine with a GPU.

use ndarray::{Array2, ArrayView2};
use parking_lot::Mutex;
use std::collections::HashMap;

use crate::compute::{ExpertCompute, Weight};
use crate::exec::{ExpertFfn, ExpertProjection};

/// A wgpu device + queue + the compiled matmul pipeline.
pub struct WgpuCompute {
    device: wgpu::Device,
    queue: wgpu::Queue,
    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: Mutex<HashMap<[u32; 3], wgpu::ComputePipeline>>,
    packed: bool,
    bind_layout: wgpu::BindGroupLayout,
    /// wgpu submission is not `Sync`-friendly to interleave; serialize calls.
    lock: Mutex<crate::device_cache::DeviceCache<wgpu::Buffer>>,
}

const WGSL: &str = include_str!("expert.wgsl");

impl WgpuCompute {
    /// Try to acquire a wgpu adapter/device and compile the pipeline.
    /// Returns `None` when no adapter exists (headless CPU-only host).
    pub fn try_new() -> Option<Self> {
        pollster::block_on(Self::try_new_async())
    }

    async fn try_new_async() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .ok()?;
        if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("moe-expert"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits {
                    max_buffer_size: adapter.limits().max_buffer_size,
                    max_storage_buffer_binding_size: adapter
                        .limits()
                        .max_storage_buffer_binding_size,
                    ..wgpu::Limits::downlevel_defaults()
                },
                memory_hints: wgpu::MemoryHints::Performance,
                experimental_features: wgpu::ExperimentalFeatures::default(),
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await
            .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("moe-matmul-xt"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("moe-matmul-bind"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("moe-matmul-pl"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        Some(Self {
            device,
            queue,
            shader,
            pipeline_layout,
            pipelines: Mutex::new(HashMap::new()),
            packed: std::env::var("PRAECISE_MOE_PACKED").as_deref() != Ok("0"),
            bind_layout,
            lock: Mutex::new(crate::device_cache::DeviceCache::from_env()),
        })
    }

    fn run(
        &self,
        x: ArrayView2<'_, f32>,
        w: &Weight<'_>,
        key: Option<u64>,
        gate: Option<ExpertProjection<'_>>,
        down: Option<ExpertProjection<'_>>,
    ) -> Array2<f32> {
        use wgpu::util::DeviceExt;
        let mut cache = self.lock.lock();
        let n = x.nrows();
        let m = down
            .as_ref()
            .map_or_else(|| w.dim().0, |p| p.weight.dim().0);
        if n == 0 || m == 0 || x.ncols() == 0 {
            return Array2::zeros((n, m));
        }
        let upload = |data: &[f32]| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe-input"),
                    contents: bytemuck::cast_slice(data),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let x_buf = upload(x.as_standard_layout().as_slice().expect("standard layout"));
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("moe-enc"),
            });
        let mut dispatch = |input: &wgpu::Buffer,
                            weight: &Weight<'_>,
                            id: Option<u64>,
                            gate: Option<ExpertProjection<'_>>,
                            mode: u32| {
            let (cols, k) = weight.dim();
            let mut bind_weight = |id, weight: &Weight<'_>| {
                if self.packed
                    && let Weight::Quant(q) = weight
                {
                    let bytes = q.block_bytes();
                    let format = match q.kind() {
                        crate::QuantKind::Q4K => 4u32,
                        crate::QuantKind::Q6K => 6,
                        crate::QuantKind::Q8_0 => 8,
                    };
                    let buffer =
                        cache.get_or_upload(id, bytes.len().next_multiple_of(4) as u64, || {
                            self.device
                                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                    label: Some("moe-packed"),
                                    contents: bytes,
                                    usage: wgpu::BufferUsages::STORAGE,
                                })
                        });
                    return (format, buffer);
                }
                (0, cache.get(id, weight, upload))
            };
            let (format, projection) = bind_weight(id, weight);
            let (gate_format, gate_buf) = gate
                .map(|g| bind_weight(Some(g.key), &g.weight))
                .unwrap_or_else(|| (0, projection.clone()));
            let dims = [k as u32, cols as u32];
            let dims_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("moe-dims"),
                    contents: bytemuck::cast_slice(&dims),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let out = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe-product"),
                size: (n * cols * size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let buffers = [&dims_buf, input, &projection, &out, &gate_buf];
            let entries = std::array::from_fn::<_, 5, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            });
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-bind"),
                layout: &self.bind_layout,
                entries: &entries,
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-pass"),
                timestamp_writes: None,
            });
            let mut pipelines = self.pipelines.lock();
            let pipeline = pipelines
                .entry([format, gate_format, mode])
                .or_insert_with(|| {
                    self.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("moe-matmul-pipeline"),
                            layout: Some(&self.pipeline_layout),
                            module: &self.shader,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[
                                    ("up_kind", f64::from(format)),
                                    ("gate_kind", f64::from(gate_format)),
                                    ("activation", f64::from(mode)),
                                ],
                                ..Default::default()
                            },
                            cache: None,
                        })
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(n as u32, (cols as u32).div_ceil(4), 1);
            out
        };
        let mode = if gate.is_some() {
            1
        } else if down.is_some() {
            2
        } else {
            0
        };
        let hidden = dispatch(&x_buf, w, key, gate, mode);
        let y_buf = match down {
            Some(p) => dispatch(&hidden, &p.weight, Some(p.key), None, 0),
            None => hidden,
        };
        let out_len = y_buf.size();
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("y-read"),
            size: out_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&y_buf, 0, &read_buf, 0, out_len);
        self.queue.submit(Some(enc.finish()));

        let slice = read_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("wgpu device lost while reading back the product");
        let data = slice
            .get_mapped_range()
            .expect("the read-back buffer is mapped after the wait");
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        read_buf.unmap();

        Array2::from_shape_vec((n, m), out).expect("shape matches n*m")
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl ExpertCompute for WgpuCompute {
    fn matmul_xt(&self, x: ArrayView2<'_, f32>, w: &Weight<'_>) -> Array2<f32> {
        self.run(x, w, None, None, None)
    }

    fn expert_matmul(
        &self,
        x: ArrayView2<'_, f32>,
        projection: crate::exec::ExpertProjection<'_>,
    ) -> Array2<f32> {
        self.run(x, &projection.weight, Some(projection.key), None, None)
    }

    fn expert_ffn(&self, x: ArrayView2<'_, f32>, ffn: &ExpertFfn) -> Array2<f32> {
        let (gate, up, down) = ffn.projections();
        self.run(x, &up.weight, Some(up.key), gate, Some(down))
    }

    fn tag(&self) -> &'static str {
        "wgpu"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QuantKind, QuantMatrix};

    #[test]
    #[ignore = "requires a physical GPU"]
    fn packed_matmul_matches_dequantized_with_tail_rows() {
        let gpu = WgpuCompute::try_new().expect("wgpu adapter");
        for (kind, k) in [
            (QuantKind::Q4K, 512),
            (QuantKind::Q6K, 768),
            (QuantKind::Q8_0, 96),
        ] {
            let src = Array2::from_shape_fn((7, k), |(i, j)| ((i * 11 + j * 17) as f32).sin());
            let q = QuantMatrix::quantize(kind, 7, k, src.as_slice().unwrap()).unwrap();
            let dense = Array2::from_shape_vec((7, k), q.dequantize()).unwrap();
            let x = Array2::from_shape_fn((k, 3), |(j, i)| (j as f32 * 0.1 + i as f32).cos());
            let reference = x.t().dot(&dense.t());
            let out = gpu.matmul_xt(x.t(), &Weight::Quant(&q));
            for (a, b) in out.iter().zip(reference.iter()) {
                assert!(
                    (a - b).abs() < 2e-4 + b.abs() * 1e-5,
                    "{kind:?}: {a} versus {b}"
                );
            }
        }
    }
}
