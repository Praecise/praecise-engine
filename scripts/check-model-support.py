#!/usr/bin/env python3
"""Check the pinned converter and loader registrations offline. No model code runs."""
import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

FORK = Path(__file__).resolve().parents[1] / "llama-cpp-sys-2" / "llama.cpp"

# Publisher architecture from config.json and the expected GGUF graph. The
# two are independent checks. Conversion can depend on additional metadata.
REFERENCES = {
    "openbmb/MiniCPM5-1B": ("LlamaForCausalLM", "llama"),
    "openbmb/MiniCPM5-15B-A2.5B": ("MiniCPM5MoEForCausalLM", "minicpm5_moe"),
    "Qwen/Qwen4-35B-A3B": ("Qwen4MoeForConditionalGeneration", "qwen4exp"),
    "meta-models/Muse-Glimmer-1.5-30B": ("MuseGlimmerForConditionalGeneration", "muse-glimmer"),
    "mistralai/Ministral-3-3B-Instruct-2512": ("Mistral3ForConditionalGeneration", "mistral3"),
    "moonshotai/Kimi-K3.1-Pro": ("KimiK31ForConditionalGeneration", "kimi-k31"),
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": ("DeepseekV41ForCausalLM", "deepseek41"),
    "zai-org/GLM-5.3": ("GlmMoeDsaForCausalLM", "glm-dsa"),
    "zai-org/GLM-5.3-Flash": ("Glm5NextForConditionalGeneration", "glm5-next"),
    "MiniMaxAI/MiniMax-M3": ("MiniMaxM3SparseForConditionalGeneration", "minimax-m3"),
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": ("NemotronHForCausalLM", "nemotron_h_moe"),
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16": ("Gemma4ForConditionalGeneration", "gemma4"),
    "google/gemma-4-31B-it": ("Gemma4ForConditionalGeneration", "gemma4"),
    "openai/gpt-oss-20b": ("GptOssForCausalLM", "gpt-oss"),
}


def registries():
    conversion = FORK / "conversion"
    tree = ast.parse((conversion / "__init__.py").read_text())
    maps = {n.target.id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
            and n.target.id in {"TEXT_MODEL_MAP", "MMPROJ_MODEL_MAP"}}
    src = FORK / "src"
    names = dict(re.findall(r'\{\s*(LLM_ARCH_\w+),\s*"([^"]+)"', (src / "llama-arch.cpp").read_text()))
    model = (src / "llama-model.cpp").read_text()

    def cases(function):
        body = model.split(function + "(", 1)[1].split("\n}", 1)[0].split("default:", 1)[0]
        return {names[key] for key in re.findall(r"case (LLM_ARCH_\w+):", body) if key in names}

    def modules(key):
        return {a: m for a, m in maps[key].items() if (conversion / (m + ".py")).is_file()}

    graphs = cases("llama_model_mapping")
    stages = cases("llm_arch_supports_stages")
    if not stages or not stages <= graphs:
        raise ValueError("unrecognized llama.cpp registry layout")
    return modules("TEXT_MODEL_MAP"), modules("MMPROJ_MODEL_MAP"), graphs, stages


def inspect_gguf(path, graphs, stages):
    from gguf import GGUFReader

    reader = GGUFReader(path, "r")
    arch = reader.fields["general.architecture"].contents()

    def number(key):
        field = reader.fields.get(f"{arch}.{key}")
        return int(field.contents()) if field is not None else 0

    layers = number("block_count")
    nextn = number("nextn_predict_layers")
    return dict(graph=arch, graph_registered=arch in graphs, layers=layers,
                experts=number("expert_count"), active_experts=number("expert_used_count"),
                nextn=nextn, stage_candidate=arch in stages and nextn == 0 and layers >= 2,
                tensor_types_in_file=dict(Counter(t.tensor_type.name for t in reader.tensors)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", action="store_true", help="check the published architecture sample")
    parser.add_argument("--list", action="store_true", help="list all registered names")
    parser.add_argument("files", nargs="*", type=Path, help="local HF config.json or GGUF files")
    args = parser.parse_args()
    if not (args.files or args.frontier or args.list):
        parser.error("supply files, --frontier or --list")
    text, vision, graphs, stages = registries()
    result = {"scope": "source registrations only", "checks": []}

    def converters(name):
        return dict(architecture=name, text_converter=text.get(name), projector_converter=vision.get(name))

    if args.list:
        result.update(text=text, projectors=vision, graphs=sorted(graphs), stage_graphs=sorted(stages))
    if args.frontier:
        for model, (name, graph) in REFERENCES.items():
            result["checks"].append(dict(model=model, **converters(name), graph=graph,
                                         graph_registered=graph in graphs))
        # Mistral's native params.json format bypasses the HF class registry.
        module = FORK / "conversion" / "nemochonk.py"
        result["checks"].append(dict(model="Mistral 5 Nano / Flash preview", graph="nemochonk",
                                     text_converter="nemochonk" if module.is_file() else None,
                                     graph_registered="nemochonk" in graphs))
    for path in args.files:
        if path.suffix.lower() == ".gguf":
            result["checks"].append(dict(file=path.name, **inspect_gguf(path, graphs, stages)))
        else:
            names = json.loads(path.read_text()).get("architectures")
            if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
                parser.error(f"{path.name} needs a nonempty architectures array")
            for name in names:
                result["checks"].append(dict(file=path.name, **converters(name)))
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(any(not row.get("graph_registered", True) or
                   ("text_converter" in row and not row["text_converter"])
                   for row in result["checks"]))


if __name__ == "__main__":
    raise SystemExit(main())
