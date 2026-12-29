use praecise_moe::{shard::ExpertPool, *};
use safetensors::{Dtype, serialize, tensor::TensorView};
use std::process::Command;
use std::time::Duration;

fn blob(scale: f32) -> Vec<u8> {
    let identity = [1f32, 0., 0., 1.].map(f32::to_le_bytes).concat();
    let up = [scale, 0., 0., scale].map(f32::to_le_bytes).concat();
    let view = |data| TensorView::new(Dtype::F32, vec![2, 2], data).unwrap();
    serialize(
        [
            (TENSOR_GATE_PROJ, view(&identity)),
            (TENSOR_UP_PROJ, view(&up)),
            (TENSOR_DOWN_PROJ, view(&identity)),
        ],
        None,
    )
    .unwrap()
}

fn worker(budget: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_praecise-experts"));
    cmd.args(["cpu", budget]);
    cmd
}

#[test]
fn two_processes_match_local_routed_ffns_across_batches() {
    let mut pool = ExpertPool::start(
        &mut [worker("1024"), worker("1024")],
        Duration::from_secs(10),
    )
    .unwrap();
    let mut experts = vec![];
    for i in 0..3 {
        let bytes = blob((i + 1) as f32);
        experts.push(ExpertFfn::from_safetensors(&bytes).unwrap());
        pool.place((i % 2) as usize, ExpertId::new(4, i), bytes)
            .unwrap();
    }
    assert!(pool.place(0, ExpertId::new(4, 0), blob(9.)).is_err());
    let router = [1f32, 0., 0., 1., -1., -1.].map(f32::to_le_bytes).concat();
    let gate = GatingNetwork::from_safetensors(
        &serialize(
            [(
                TENSOR_ROUTER,
                TensorView::new(Dtype::F32, vec![3, 2], &router).unwrap(),
            )],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let x = ndarray::array![[1f32, 2.], [-1., -3.], [4., -5.]];
    for k in 1..=3 {
        let routes = gate.route_batch(4, x.view(), k);
        let got = pool.forward(&routes, x.as_slice().unwrap()).unwrap();
        let mut want = vec![0f32; x.len()];
        for (i, row) in routes.iter().enumerate() {
            for slot in &row.slots {
                let out =
                    experts[slot.expert.expert as usize].forward(x.view(), &CpuCompute::detect());
                for j in 0..2 {
                    want[i * 2 + j] += slot.weight * out[[i, j]];
                }
            }
        }
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }
    let mut invalid = gate.route_batch(4, x.view(), 1);
    invalid[1].slots[0].expert.expert = 77;
    assert!(pool.forward(&invalid, x.as_slice().unwrap()).is_err());
}

#[test]
fn a_worker_refuses_to_silently_evict_an_assigned_expert() {
    let mut pool = ExpertPool::start(&mut [worker("64")], Duration::from_secs(10)).unwrap();
    pool.place(0, ExpertId::new(0, 0), blob(1.)).unwrap();
    assert!(pool.place(0, ExpertId::new(0, 1), blob(1.)).is_err());
    assert!(pool.place(0, ExpertId::new(0, 2), blob(1.)).is_err());
}

#[test]
fn cli_streams_two_batches_through_a_shared_gate() {
    use std::{fs, io::Write, process::Stdio};
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("route-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let router = [1f32, 0., 0., 1.].map(f32::to_le_bytes).concat();
    let gate = serialize(
        [(
            TENSOR_ROUTER,
            TensorView::new(Dtype::F32, vec![2, 2], &router).unwrap(),
        )],
        None,
    )
    .unwrap();
    fs::write(root.join("gate"), gate).unwrap();
    fs::write(root.join("a"), blob(1.)).unwrap();
    fs::write(root.join("b"), blob(2.)).unwrap();
    fs::write(
        root.join("plan.json"),
        r#"{
      "workers":[{"device":"cpu","budget":1024},{"device":"cpu","budget":1024}],
      "layers":[{"layer":0,"gate":"gate","top_k":1,"experts":[[0,"a"],[1,"b"]]}]
    }"#,
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_praecise-route"))
        .arg(root.join("plan.json"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"{\"layer\":0,\"hidden\":[1,0]}\n{\"layer\":0,\"hidden\":[0,1]}\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert!(out.status.success());
    let rows: Vec<Vec<f32>> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert!((rows[0][0] - 0.7310586).abs() < 1e-6);
    assert!((rows[1][1] - 1.4621172).abs() < 1e-6);
}

/// Synthetic throughput benchmark. Includes the worker protocol and gather, excludes
/// model load, routing and the application-facing JSON command line.
#[test]
#[ignore = "timing: run with --release and --nocapture"]
fn benchmark_worker_count() {
    use std::time::Instant;
    let device = std::env::var("PRAECISE_BENCH_DEVICE").unwrap_or_else(|_| "cpu".into());
    let d = 512;
    let ff = 1024;
    let weights: Vec<u8> = (0..ff * d)
        .flat_map(|i| (((i % 101) as f32 - 50.) / 2048.).to_le_bytes())
        .collect();
    let matrix = |r, c| TensorView::new(Dtype::F32, vec![r, c], &weights).unwrap();
    let ffn = serialize(
        [
            (TENSOR_GATE_PROJ, matrix(ff, d)),
            (TENSOR_UP_PROJ, matrix(ff, d)),
            (TENSOR_DOWN_PROJ, matrix(d, ff)),
        ],
        None,
    )
    .unwrap();
    let expert = ExpertFfn::from_safetensors(&ffn).unwrap();
    let be = CpuCompute::detect();
    for n in [1, 16] {
        let x = ndarray::Array2::from_shape_fn((n, d), |(i, j)| ((i + j) % 13) as f32 / 13.);
        let routes: Vec<_> = (0..n)
            .map(|i| RoutedToken {
                token_index: i as u32,
                slots: (0..4)
                    .map(|e| RoutedSlot {
                        expert: ExpertId::new(0, e),
                        weight: 0.25,
                    })
                    .collect(),
            })
            .collect();
        let reference = expert.forward(x.view(), &be);
        for count in [1, 2] {
            let mut workers: Vec<_> = (0..count)
                .map(|_| {
                    let mut cmd = Command::new(env!("CARGO_BIN_EXE_praecise-experts"));
                    cmd.args([&device, "67108864"]);
                    cmd
                })
                .collect();
            let mut pool = ExpertPool::start(&mut workers, Duration::from_secs(30)).unwrap();
            for id in 0..4 {
                pool.place(id % count, ExpertId::new(0, id as u32), ffn.clone())
                    .unwrap();
            }
            let mut times = vec![];
            for run in 0..55 {
                let t = Instant::now();
                let out = pool.forward(&routes, x.as_slice().unwrap()).unwrap();
                let micros = t.elapsed().as_micros();
                assert!(
                    out.iter()
                        .zip(reference.iter())
                        .all(|(a, b)| (a - b).abs() < 1e-5)
                );
                if run >= 5 {
                    times.push(micros);
                }
            }
            times.sort_unstable();
            eprintln!(
                "{device} rows={n} workers={count} p50={}us p95={}us",
                times[24], times[47]
            );
        }
    }
}
