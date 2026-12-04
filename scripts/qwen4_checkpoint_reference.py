#!/usr/bin/env python3
"""Generate full-vocabulary greedy logits for the pinned Qwen4 3-bit MLX export.

Run the commands below in a separate virtual environment on Apple Silicon.

    export HIGGS_QWEN4_CHECKPOINT=/path/to/local/3bit-snapshot
    python -m pip install 'mlx==0.32.5' 'mlx-lm @ git+https://github.com/jundot/mlx-lm.git@7b35ab57159442082a64f0a8282ea61b4940cd17'
    python scripts/qwen4_checkpoint_reference.py --model "$HIGGS_QWEN4_CHECKPOINT" --case plain --tokens 8 --out /tmp/qwen4-plain
    python scripts/qwen4_checkpoint_reference.py --model "$HIGGS_QWEN4_CHECKPOINT" --case plain --tokens 8 --low-memory --out /tmp/qwen4-plain-bounded
    HIGGS_QWEN4_REFERENCE=/tmp/qwen4-plain.json cargo test --release -p higgs-models --test qwen4_checkpoint -- --ignored --nocapture

The JSON records the exact input and output IDs. Its sibling safetensors file
contains FP32 copies of the final-position reference logits for every step.
Run the Python and Rust commands successively to keep one checkpoint resident.
"""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time


MLX_LM_REV = '7b35ab57159442082a64f0a8282ea61b4940cd17'
CHECKPOINT_REV = '4516e87f30a760cf71d80a71b3f36fbdd866242a'
MLX_LM_SOURCE_SHA = 'f0be7d2123c32baa7408827b2c8aadfdd57a9c15a4666713006157c1f81a395a'
MANIFEST_HASHES = {
    'config.json': 'e7551a460f9366fbd5d82979ee526b128f782df7a529d1da90e1f0d0dc4fe649',
    'model.safetensors.index.json': '402330fa301d03cff0964b2eec05c3fadabc6596a97a5cbed7ee0f62c7f8eca5',
}
SHARD_SIZES = [5365394695, 5333279633, 5336583486, 5334282997, 2955321028]
TOKEN_CASES = Path(__file__).resolve().parents[1] / 'crates/higgs-models/tests/fixtures/qwen4/tokens.json'


@contextmanager
def low_memory_layer_schedule(mx, decoder_layer_type, tree_flatten):
    """Evaluate and release each layer while retaining its cache arrays."""
    original_call = decoder_layer_type.__call__

    def bounded_call(layer, *args, **kwargs):
        output = original_call(layer, *args, **kwargs)
        cache = kwargs['cache']
        arrays = [leaf for _, leaf in tree_flatten(cache.state) if isinstance(leaf, mx.array)]
        mx.eval(output, *arrays)
        layer.clear()
        return output

    decoder_layer_type.__call__ = bounded_call
    try:
        yield
    finally:
        decoder_layer_type.__call__ = original_call


def run_forward(model, x, cache, model_dir, load_model, reload_model):
    """Run one forward, optionally replacing weights while preserving cache."""
    if reload_model:
        model, _ = load_model(model_dir, lazy=True)
    return model, model(x, cache=cache)


def verify_artifacts(model_dir, mlx_lm_root):
    for name, digest in MANIFEST_HASHES.items():
        path = model_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'{path} does not match checkpoint {CHECKPOINT_REV}')
    for i, size in enumerate(SHARD_SIZES, 1):
        path = model_dir / f'model-{i:05d}-of-00005.safetensors'
        if path.stat().st_size != size:
            raise ValueError(f'{path} does not have the pinned size of {size} bytes')
    # setuptools-scm generates the version file during packaging. The other
    # Python sources are identical in the pinned checkout and installed wheel.
    tree = hashlib.sha256()
    for path in sorted(mlx_lm_root.rglob('*.py')):
        if path.name != '_version.py':
            tree.update(path.relative_to(mlx_lm_root).as_posix().encode() + b'\0' + path.read_bytes())
    if tree.hexdigest() != MLX_LM_SOURCE_SHA:
        raise ValueError(f'installed MLX-LM source differs from {MLX_LM_REV}')
    if importlib.metadata.version('mlx') != '0.32.5':
        raise ValueError('the quantized reference requires mlx==0.32.5')


def input_ids(args):
    if args.ids is not None:
        ids = json.loads(args.ids)
    else:
        cases = {case['name']: case for case in json.loads(TOKEN_CASES.read_text())['cases']}
        if args.case not in cases:
            raise ValueError(f'unknown tokenizer case {args.case!r}, available cases: {list(cases)}')
        ids = cases[args.case]['official_ids']
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError('expected a nonempty array of nonnegative input IDs')
    return ids


def generate(args):
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.utils import load_model

    verify_artifacts(args.model, Path(mlx_lm.__file__).resolve().parent)
    ids = input_ids(args)
    vocab = json.loads((args.model / 'config.json').read_text())['text_config']['vocab_size']
    if max(ids) >= vocab:
        raise ValueError(f'input contains a token outside the {vocab}-token vocabulary')
    schedule = nullcontext()
    if args.low_memory:
        from mlx.utils import tree_flatten
        from mlx_lm.models.qwen4_exp.layers import DecoderLayer

        mx.set_cache_limit(64 << 20)
        schedule = low_memory_layer_schedule(mx, DecoderLayer, tree_flatten)
    model, _ = load_model(args.model, lazy=True)
    if type(model).__module__ != 'mlx_lm.models.qwen4_exp.model':
        raise ValueError(f'unexpected model architecture {type(model)}')
    cache = model.make_cache()
    chunk = args.chunk or len(ids)
    start = time.perf_counter()
    forward_count = 0
    with schedule:
        for offset in range(0, len(ids), chunk):
            x = mx.array([ids[offset:offset + chunk]], dtype=mx.int32)
            model, logits = run_forward(
                model,
                x,
                cache,
                args.model,
                load_model,
                reload_model=args.low_memory and forward_count > 0,
            )
            forward_count += 1
            last = logits[:, -1, :]
            mx.eval(last)
        outputs, greedy = [], []
        for step in range(args.tokens):
            outputs.append(last[0].astype(mx.float32))
            greedy.append(last.argmax(axis=-1).item())
            if step + 1 < args.tokens:
                x = mx.array([[greedy[-1]]], dtype=mx.int32)
                model, logits = run_forward(
                    model, x, cache, args.model, load_model, reload_model=args.low_memory
                )
                last = logits[:, -1, :]
    all_logits = mx.stack(outputs)
    mx.eval(all_logits)
    if all_logits.shape != (args.tokens, vocab) or not mx.all(mx.isfinite(all_logits)).item():
        raise ValueError('unexpected shape or nonfinite reference logits')
    metadata = {
        'snapshot_revision': CHECKPOINT_REV, 'mlx_lm_revision': MLX_LM_REV,
        'mlx_version': importlib.metadata.version('mlx'), 'output_dtype': str(last.dtype),
        'output_vocab': vocab, 'prefill_chunk': chunk, 'prompt_ids': ids, 'greedy_ids': greedy,
        'case': args.case if args.ids is None else None, 'peak_metal_bytes': mx.get_peak_memory(),
        'wall_seconds': time.perf_counter() - start,
    }
    if args.low_memory:
        metadata['low_memory'] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(args.out.with_suffix('.safetensors')), {'last_logits': all_logits})
    args.out.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='local pinned MLX 3-bit checkpoint directory')
    parser.add_argument('--out', type=Path, required=True, help='output path stem for JSON and safetensors')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--case', default='plain', help='official token IDs for the named chat fixture (default: plain)')
    source.add_argument('--ids', help='JSON array of integer token IDs')
    parser.add_argument('--tokens', type=int, default=8, help='number of greedy output IDs')
    parser.add_argument('--chunk', type=int, default=0, help='prefill chunk length, zero for whole prompt')
    parser.add_argument(
        '--low-memory', action='store_true',
        help='evaluate and release one layer at a time, reloading lazy weights between forwards',
    )
    args = parser.parse_args()
    if args.tokens < 1 or args.chunk < 0:
        parser.error('tokens must be positive and chunk must be nonnegative')
    generate(args)


if __name__ == '__main__':
    main()
