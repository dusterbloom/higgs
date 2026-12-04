"""Export the small canonical reference fixture in the MLX text checkpoint layout."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def export(source, dest):
    meta = json.loads((source / "mini.json").read_text())
    text = dict(meta["config"])
    # The source records constructor overrides. Materialize reference defaults.
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    text = Qwen4MoeTextConfig(**text).to_dict()
    weights = load_file(source / "mini-weights.safetensors")
    out = {}
    fold = ("hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
            "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight")
    for key, tensor in weights.items():
        if key.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes",
                         "block_inject_weight.weight")):
            continue
        if key.endswith("ple_embedding.ngram_embedding.weight"):
            prefix = key.removesuffix("ngram_embedding.weight")
            sizes = weights[prefix + "ngram_heads_vocab_sizes"].tolist()
            offsets = weights[prefix + "ngram_heads_offsets"].tolist()
            for h, (start, count) in enumerate(zip(offsets, sizes)):
                out[f"{prefix}ngram_embedding.{h}.weight"] = tensor[start:start + count].clone()
        elif key.endswith("experts.gate_up_proj"):
            gate, up = tensor.chunk(2, dim=1)
            prefix = key.removesuffix("experts.gate_up_proj") + "switch_mlp."
            out[prefix + "gate_proj.weight"] = gate.contiguous()
            out[prefix + "up_proj.weight"] = up.contiguous()
        elif key.endswith("experts.down_proj"):
            out[key.replace("experts.down_proj", "switch_mlp.down_proj.weight")] = tensor
        elif key.endswith("conv1d.weight"):
            out[key] = tensor.transpose(1, 2).contiguous()
        elif key.endswith(fold):
            out[key] = 1 + tensor
        elif key.endswith("input_mix_weight_down.weight"):
            inject = weights.get(key.replace("input_mix_weight_down", "block_inject_weight"))
            out[key] = torch.cat([tensor, inject]) if inject is not None else tensor
        else:
            out[key] = tensor
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": text}, indent=2))
    save_file(out, dest / "model.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.source, args.dest)
