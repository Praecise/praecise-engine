#!/usr/bin/env python3
"""Check one exported MiniCPM5 layer against independent GGUF math, then time it."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from gguf import GGUFReader, dequantize


def reference(model, layer, hidden):
    """Use gguf-py on the original tensors, independently of the export."""
    tensors = {t.name: t for t in model.tensors}
    prefix = f"blk.{layer}."
    top_k = model.fields["minicpm5_moe.expert_used_count"].contents()
    scale = model.fields["minicpm5_moe.expert_weights_scale"].contents()
    router = tensors[prefix + "ffn_gate_inp.weight"].data
    bias = tensors[prefix + "exp_probs_b.bias"].data
    scores = 1 / (1 + np.exp(-(router @ hidden)))
    ids = np.argsort(-(scores + bias), kind="stable")[:top_k]
    weights = scale * scores[ids] / scores[ids].sum()
    result = np.zeros_like(hidden)

    def project(kind, x, idx):
        suffix = "shexp" if idx is None else "exps"
        t = tensors[prefix + f"ffn_{kind}_{suffix}.weight"]
        data = t.data if idx is None else t.data[idx]
        return dequantize(data, t.tensor_type) @ x

    slots = list(zip(ids, weights))
    if model.fields["minicpm5_moe.expert_shared_count"].contents():
        slots.append((None, 1.0))
    for idx, weight in slots:
        gate = project("gate", hidden, idx)
        up = project("up", hidden, idx)
        result += weight * project("down", up * (gate / (1 + np.exp(-gate))), idx)
    return result


def benchmark(args):
    model = GGUFReader(args.gguf)
    width = model.fields["minicpm5_moe.embedding_length"].contents()
    rng = np.random.default_rng(42)
    rows = rng.standard_normal((args.rows, width), dtype=np.float32)
    expected = np.stack([reference(model, args.layer, x) for x in rows])
    request = json.dumps({"layer": args.layer, "hidden": rows.flatten().tolist()}) + "\n"
    for plan in args.plans:
        timings, errors = [], []
        with subprocess.Popen([args.router, plan], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True) as proc:
            for i in range(5 + args.samples):
                start = time.perf_counter_ns()
                proc.stdin.write(request)
                proc.stdin.flush()
                line = proc.stdout.readline()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if not line:
                    raise RuntimeError(f"controller closed during {plan}")
                output = np.asarray(json.loads(line), dtype=np.float32).reshape(expected.shape)
                error = np.linalg.norm(output - expected) / max(np.linalg.norm(expected), 1e-10)
                if not np.isfinite(error) or error > 2e-4:
                    raise ValueError(f"{plan} relative L2 error {error}")
                errors.append(error)
                if i >= 5:
                    timings.append(elapsed)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"controller failed during {plan}")
        p95 = sorted(timings)[math.ceil(.95 * len(timings)) - 1]
        print(f"{plan} rows={args.rows} p50={statistics.median(timings):.3f}ms "
              f"p95={p95:.3f}ms max_relative_L2={max(errors):.3g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("plans", type=Path, nargs="+")
    parser.add_argument("--router", type=Path, default=Path("target/release/praecise-route"))
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--samples", type=int, default=50)
    args = parser.parse_args()
    if min(args.rows, args.samples) < 1:
        parser.error("rows and samples must be positive")
    benchmark(args)
