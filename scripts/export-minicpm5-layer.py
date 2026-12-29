#!/usr/bin/env python3
"""Export a normalized, sigmoid-routed MiniCPM5 MoE FFN from a local GGUF.

Use gguf-py from the pinned llama.cpp submodule. The caller supplies hidden
rows after FFN input normalization. Attention and residuals stay on the host.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from safetensors.numpy import save_file


def export(source, layer, output, workers):
    model = GGUFReader(source)
    if sys.byteorder != "little" or model.byte_order != "I":
        raise ValueError("expected little-endian GGUF on a little-endian host")
    arch = model.fields["general.architecture"].contents()
    if arch != "minicpm5_moe":
        raise ValueError("expected minicpm5_moe")

    def field(name):
        return model.fields[f"{arch}.{name}"].contents()

    count = field("expert_count")
    top_k = field("expert_used_count")
    shared = field("expert_shared_count")
    size = field("embedding_length")
    scale = field("expert_weights_scale")
    if not (field("leading_dense_block_count") <= layer < field("block_count")):
        raise ValueError("expected a routed block index")
    if not (field("expert_gating_func") == 2 and field("expert_weights_norm")
            and 0 < top_k <= count and shared >= 0 and math.isfinite(scale)
            and scale > 0 and size > 0):
        raise ValueError("unsupported gating semantics or dimensions")
    if not isinstance(workers, list) or not workers:
        raise ValueError("expected a nonempty worker list")

    tensors = {t.name: t for t in model.tensors}
    prefix = f"blk.{layer}."

    def dense(name, shape):
        t = tensors[prefix + name]
        if t.tensor_type.name != "F32" or t.data.shape != shape:
            raise ValueError(f"expected F32 {name} of shape {shape}")
        return t.data

    router = {
        "router.weight": dense("ffn_gate_inp.weight", (count, size)),
        "router.bias": dense("exp_probs_b.bias", (count,)),
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_file(router, output / "gate.safetensors",
              metadata={"shared_experts": str(shared), "routed_scaling_factor": str(scale)})
    experts = []
    for idx in range(count + int(shared > 0)):
        suffix = "shexp" if idx == count else "exps"
        data, meta = {}, {}
        width = int(tensors[prefix + f"ffn_up_{suffix}.weight"].shape[1])
        for part in ["gate", "up", "down"]:
            key = f"{part}_proj.weight"
            t = tensors[prefix + f"ffn_{part}_{suffix}.weight"]
            rows, cols = (size, width) if part == "down" else (width, size)
            shape = (cols, rows) if idx == count else (cols, rows, count)
            if tuple(t.shape) != shape or t.tensor_type.name not in {"Q4_K", "Q6_K", "Q8_0"}:
                raise ValueError(f"unsupported projection {t.name} {t.shape} {t.tensor_type}")
            # GGUF stores all rows for one expert contiguously, in GGML
            # block order. Preserve the compressed bytes on disk and on wire.
            raw = t.data if idx == count else t.data[idx]
            data[key] = raw.view(np.uint8).reshape(-1)
            meta[key + ".quant"] = t.tensor_type.name.lower()
            meta[key + ".shape"] = f"{rows},{cols}"
        filename = f"expert-{idx}.safetensors"
        save_file(data, output / filename, metadata=meta)
        experts.append([idx % len(workers), filename])
    spec = {"layer": layer, "gate": "gate.safetensors", "top_k": top_k, "experts": experts}
    manifest = {"workers": workers, "layers": [spec]}
    (output / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Layer {layer} takes rows of {size} floats, top-{top_k} of {count}, "
          f"{shared} shared, {len(workers)} worker(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("output", type=Path, help="new directory for this layer")
    parser.add_argument("--workers", type=Path, help="trusted JSON array of worker definitions")
    args = parser.parse_args()
    defaults = [{"device": "cpu", "budget": 1 << 30}]
    export(args.gguf, args.layer, args.output,
           json.loads(args.workers.read_text()) if args.workers else defaults)
