#!/usr/bin/env python3
"""Build a tiny random Wan checkpoint for inter-worker tests, entirely offline."""
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "praecise-diffusion/tests/parity"))

from diffusers import UniPCMultistepScheduler
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast
from make_wan_pipeline_fixtures import build


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: make-cluster-wan.py NEW_DIRECTORY")
    root = Path(sys.argv[1])
    root.mkdir()
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "A": 3, "small": 4, "red": 5, "boat": 6}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>")
    tok.save_pretrained(root / "tokenizer")
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction",
                                       use_flow_sigmas=True, flow_shift=5.0)
    scheduler.save_pretrained(root / "scheduler")
    build(str(root), str(root))


if __name__ == "__main__":
    main()
