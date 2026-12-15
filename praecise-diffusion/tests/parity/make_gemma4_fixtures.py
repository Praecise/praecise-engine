"""Build a small random Gemma 4 text encoder and its reference hidden states.

LTX-2.5's prompt encoder is a 12B Gemma 4, so this suite checks the native
encoder against the reference one on a random checkpoint with the released
layout at tiny widths: sliding and full attention layers (the window shorter
than the prompt), full layers wider than sliding ones with a single key head
whose projection also gives the values, proportional rotation of a quarter of
the full layers' pairs, and learned layer scalars. The checkpoint is written
as the released file is: decoder tensors under `model.`, the configuration in
the `gemma_config` header entry. Prompts are left-padded as the pipeline pads
them, and only the prompt positions are kept. Weights are rounded to bfloat16
first.

Usage: python make_gemma4_fixtures.py <out_dir>
"""

import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

LAYERS = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"]
TEXT = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=len(LAYERS),
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    global_head_dim=16,
    num_global_key_value_heads=1,
    attention_k_eq_v=True,
    rms_norm_eps=1e-6,
    sliding_window=4,
    layer_types=LAYERS,
    rope_parameters={
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    hidden_activation="gelu_pytorch_tanh",
    hidden_size_per_layer_input=0,
    num_kv_shared_layers=0,
    enable_moe_block=False,
    use_double_wide_mlp=False,
    attention_bias=False,
    final_logit_softcapping=30.0,
    use_bidirectional_attention="vision",
    bos_token_id=2,
)
SEQ = 12
CASES = [("padded", 9), ("full", 12)]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(**TEXT, pad_token_id=0)
    cfg._attn_implementation = "eager"
    model = Gemma4TextModel(cfg).eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.08 * torch.randn(p.shape, generator=g))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
        for name, b in model.named_buffers():
            if name.endswith("layer_scalar"):
                b.copy_((0.5 + torch.rand(b.shape, generator=g)).to(torch.bfloat16).to(torch.float32))
    sd = {"model." + k: v.contiguous() for k, v in model.state_dict().items() if "rotary" not in k and "inv_freq" not in k}
    assert any(k.endswith("layer_scalar") for k in sd), "layer scalars are saved"
    assert not any(k.endswith("layers.2.self_attn.v_proj.weight") for k in sd), "full layers take values from keys"
    text = dict(TEXT, model_type="gemma4_unified_text")
    meta = {"gemma_config": json.dumps({"model_type": "gemma4_unified", "text_config": text})}
    save_file(sd, os.path.join(out, "encoder.safetensors"), metadata=meta)

    g = torch.Generator().manual_seed(2)
    cases = []
    for tag, n in CASES:
        ids = torch.zeros(1, SEQ, dtype=torch.int64)
        ids[0, SEQ - n:] = torch.randint(3, TEXT["vocab_size"], (n,), generator=g)
        mask = torch.zeros(1, SEQ, dtype=torch.int64)
        mask[0, SEQ - n:] = 1
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        assert len(hs) == TEXT["num_hidden_layers"] + 1
        st = torch.stack(hs, dim=-1)[0, SEQ - n:]
        st.to(torch.float32).contiguous().numpy().astype("<f4").tofile(os.path.join(out, f"out_{tag}.bin"))
        cases.append({"tag": tag, "start": SEQ - n, "tokens": ids[0, SEQ - n:].tolist()})
    json.dump({"cases": cases}, open(os.path.join(out, "meta.json"), "w"))


if __name__ == "__main__":
    main()
