#!/usr/bin/env python3
"""Logit parity: higgs `inkling2` vs mlx-lm PR #2086 on the same 4-bit weights.

Two gates, teacher-forced over the same token ids (prompt + mlx-lm greedy reply):

1. bf16 equivalence: higgs bf16 vs mlx-lm bf16 — greedy agreement and mean KL
   over the teacher-forced tail. Inkling's 48-visit looped core mixes many bf16
   roundings, so the gate tolerates measured noise, not zero.
2. f32 exactness: with every float parameter cast to f32, higgs must reproduce
   the mlx-lm f32 oracle — any porting bug shows up here, free of bf16 noise.

    python scripts/inkling2_parity.py ref <model_dir> <work>
    cargo run --release -p higgs-models --example inkling2_logits -- <model_dir> <work>/ids.json <work>/higgs
    cargo run --release -p higgs-models --example inkling2_logits -- <model_dir> <work>/ids.json <work>/higgs_f32 f32
    python scripts/inkling2_parity.py compare <work>
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.sample_utils import make_sampler

PROMPTS = {
    "capital": "The capital of France is",
    "reason": (
        "A looped transformer re-runs its middle layers. In two sentences, "
        "explain why that can improve reasoning per token:"
    ),
    "numbers": "2 3 5 7 11 13 17 19 23 29 31 37 41 43 47 53 59 61",
}

TOK_PER_REPLY = 16
TAIL = 12


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def dump(name, ids, model, out_dir, tag):
    """Teacher-forced logits: oneshot (prefill path) + stepped (decode path)."""
    inputs = mx.array(ids)[None]

    logits = model(inputs)
    oneshot = np.array(logits[0].astype(mx.float32))

    cache = model.make_cache()
    head = max(1, len(ids) - TAIL)
    first = max(1, head // 2)
    model(inputs[:, :first], cache=cache)
    model(inputs[:, first:head], cache=cache)
    stepped_rows = []
    for i in range(head, len(ids)):
        stepped_rows.append(np.array(model(inputs[:, i : i + 1], cache=cache)[0, -1]))
    stepped = np.stack(stepped_rows)
    np.savez(
        Path(out_dir) / f"{tag}_{name}.npz",
        oneshot=oneshot.astype(np.float32),
        stepped=stepped.astype(np.float32),
    )
    return oneshot, stepped


def main():
    mode = sys.argv[1]
    if mode == "ref":
        model_dir, work = Path(sys.argv[2]), Path(sys.argv[3])
        work.mkdir(parents=True, exist_ok=True)
        model, tokenizer = load(str(model_dir))
        greedy = make_sampler(0.0)
        ids_map = {}
        for name, prompt in PROMPTS.items():
            text = prompt
            ids = tokenizer.encode(text)
            for _ in range(TOK_PER_REPLY):
                logits = model(mx.array(ids)[None])
                nxt = int(mx.argmax(logits[0, -1]).item())
                ids = ids + [nxt]
            ids_map[name] = ids
            print(f"{name}: {len(ids)} tokens")
        (work / "ids.json").write_text(json.dumps(ids_map))

        for name, ids in ids_map.items():
            dump(name, ids, model, work, "ref")
        model_f32 = tree_map(
            lambda v: v.astype(mx.float32) if v.dtype in (mx.bfloat16, mx.float16) else v,
            model.parameters(),
        )
        model.update(model_f32)
        mx.eval(model.parameters())
        for name, ids in ids_map.items():
            dump(name, ids, model, work, "ref_f32")
        print("ref fixtures written")

    elif mode == "compare":
        work = Path(sys.argv[2])
        gates = []
        for name in PROMPTS:
            ref = np.load(work / f"ref_{name}.npz")
            ref_f32 = np.load(work / f"ref_f32_{name}.npz")
            higgs = {
                k: np.array(mx.load(str(work / f"higgs/{name}.safetensors"))[k])
                for k in ("oneshot", "stepped")
            }
            higgs_f32 = {
                k: np.array(mx.load(str(work / f"higgs_f32/{name}.safetensors"))[k])
                for k in ("oneshot", "stepped")
            }

            ids = json.loads((work / "ids.json").read_text())[name]
            head = max(1, len(ids) - TAIL)
            assert higgs["stepped"].shape[0] == len(ids) - head, (
                higgs["stepped"].shape,
                len(ids) - head,
            )

            # bf16 gate: greedy agreement + KL over the teacher-forced tail.
            rs, hs = ref["stepped"], higgs["stepped"]
            agree = (rs.argmax(-1) == hs.argmax(-1)).mean()
            p, q = softmax(rs), softmax(hs)
            kl = (p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(-1).mean()
            print(f"{name}: bf16 greedy agree {agree:.3f}, KL {kl:.2e}")
            gates.append(("bf16 greedy", agree >= 0.8, f"{name} {agree:.3f}"))
            # The f32 oracle gate below carries fidelity; bf16 KL just bounds
            # inter-implementation rounding drift. Measured: 0.7e-3 .. 6.9e-3
            # across prompts (greedy agreement stays >= 0.917), so 1e-2.
            gates.append(("bf16 KL", kl <= 1e-2, f"{name} {kl:.2e}"))

            # f32 gate: oracle match on oneshot prefill rows.
            a, b = ref_f32["oneshot"], higgs_f32["oneshot"]
            assert a.shape == b.shape, (a.shape, b.shape)
            agree_f32 = (a.argmax(-1) == b.argmax(-1)).mean()
            maxdiff = np.abs(a - b).max()
            p, q = softmax(a), softmax(b)
            kl_f32 = (p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(-1).mean()
            print(
                f"{name}: f32 greedy agree {agree_f32:.3f}, KL {kl_f32:.2e}, "
                f"max|D| {maxdiff:.3e}"
            )
            gates.append(("f32 greedy", agree_f32 >= 0.95, f"{name} {agree_f32:.3f}"))
            gates.append(("f32 KL", kl_f32 <= 1e-4, f"{name} {kl_f32:.2e}"))

        failed = [g for g in gates if not g[1]]
        for label, ok, detail in gates:
            print(f"{'PASS' if ok else 'FAIL'}  {label:12s} {detail}")
        if failed:
            sys.exit(1)
        print("ALL PARITY GATES PASS")


if __name__ == "__main__":
    main()
