"""How far the reference's own bfloat16 run lands from its float32 run on the Gemma 4 fixtures."""
import json, os, sys
import numpy as np, torch
from safetensors.torch import load_file
from safetensors import safe_open
from transformers import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
d = sys.argv[1]
with safe_open(os.path.join(d, "encoder.safetensors"), "pt") as f:
    meta = f.metadata()
text = json.loads(meta["gemma_config"])["text_config"]
text.pop("model_type", None)
cfg = Gemma4TextConfig(**text, pad_token_id=0); cfg._attn_implementation = "eager"
m = Gemma4TextModel(cfg).eval()
sd = {k[len("model."):]: v for k, v in load_file(os.path.join(d, "encoder.safetensors")).items()}
print("missing/unexpected", m.load_state_dict(sd, strict=False))
m = m.to(torch.bfloat16)
meta = json.load(open(os.path.join(d, "meta.json")))
for c in meta["cases"]:
    n = len(c["tokens"]); S = c["start"] + n
    ids = torch.zeros(1, S, dtype=torch.int64); ids[0, c["start"]:] = torch.tensor(c["tokens"])
    mask = torch.zeros(1, S, dtype=torch.int64); mask[0, c["start"]:] = 1
    with torch.no_grad():
        hs = m(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    ours = torch.stack(hs, -1)[0, c["start"]:].float().numpy().ravel().astype(np.float64)
    ref = np.fromfile(os.path.join(d, f"out_{c['tag']}.bin"), "<f4").astype(np.float64)
    cos = ours @ ref / np.linalg.norm(ours) / np.linalg.norm(ref); rel = np.abs(ours - ref).max() / np.abs(ref).max()
    print(f"{c['tag']}: reference bf16 vs f32: cosine {cos:.6f}, max relative error {rel:.6f}")
