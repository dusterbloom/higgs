#!/usr/bin/env python3
"""Regenerate the CPU eager reference for the Qwen4 text port.

Install torch==2.15.0, tiktoken==0.14.0, tokenizers==0.23.3, safetensors==0.8.0
and transformers from TRANSFORMERS_REV in an isolated environment. The tokenizer
command takes local snapshots of OFFICIAL and MLX_MODEL at their revisions below.
The projection command takes three byte-range files (see PROJECTION_RANGES) and
uses MLX 0.30.6. Source weights and tokenizers are never downloaded by this script.

    python scripts/qwen4_parity.py eager --out /tmp/fixture
    python scripts/qwen4_parity.py tokens --official /tmp/official --compat /tmp/compat --out /tmp/fixture
    python scripts/qwen4_parity.py projection --rows /tmp/q4-ref --out /tmp/fixture

Run twice into different directories and compare with `diff -qr`. The miniature
model is a diagnostic checkpoint, including a nonzero PLE convolution so its
history contributes to the reference outputs.
"""

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path


TRANSFORMERS_REV = 'e5f7ee364564d7ab48ae13507bbbb7bd4326fbda'
OFFICIAL = 'Qwen/Qwen4-35B-A3B'
OFFICIAL_REV = '849378c8db0d4537b7c6731738147378729d8920'
MLX_MODEL = 'mlx-community/Qwen4-35B-A3B-3bit-text'
MLX_REV = '4516e87f30a760cf71d80a71b3f36fbdd866242a'
MODEL_SEED = 73
PROMPT = [3, 11, 15, 2, 7, 9, 10, 12, 8, 2, 17]
MINI = dict(
    vocab_size=64, hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
    num_key_value_heads=1, head_dim=8, linear_num_key_heads=1, linear_num_value_heads=2,
    linear_key_head_dim=32, linear_value_head_dim=8, moe_intermediate_size=12,
    shared_expert_intermediate_size=12, num_experts=4, num_experts_per_tok=2,
    hc_count=4, hc_lowrank=4, ple_layer_ids=[2], ple_embed_dim=16, heads_per_ngram=2,
    ngram_vocab_size_base=17, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=1,
    indexer_n_heads=2, indexer_head_dim=4, indexer_budget=4, indexer_compress_ratio=4,
    rope_parameters=dict(rope_type='default', rope_theta=10000000., partial_rotary_factor=0.5,
                         mrope_section=[1, 1, 0], mrope_interleaved=True),
    eos_token_id=2, bos_token_id=2, output_gate_type='sigmoid', max_position_embeddings=64,
    attn_implementation='eager', experts_implementation='eager',
)


def require_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'{path} SHA-256 {actual} (expected {expected})')


def write_json(path, data, *, sort_keys=True):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=sort_keys, allow_nan=False) + '\n')


def capture_forward(model, ids, cache=None):
    """Record upstream module inputs and outputs, including cache buffers after this call."""
    import torch

    captured = {}
    hooks = []

    def record(name, tensor):
        captured[name] = tensor.detach().cpu().contiguous().clone()

    def hook(module, name, index=None):
        def save(_, __, output):
            record(name, output if index is None else output[index])
        hooks.append(module.register_forward_hook(save))

    def lookup(_, args):
        record('ple.lookup_ids', args[0])

    for i, layer in enumerate(model.model.layers):
        prefix = f'layers.{i}'
        hook(layer, f'{prefix}.output')
        # The second mixer's residual input is the complete post-attention stream.
        for branch, mod in [('attention', layer.attn_hyper_connection), ('mlp', layer.mlp_hyper_connection)]:
            for j, field in enumerate(['mixed', 'input_streams', 'injection_weights']):
                hook(mod, f'{prefix}.{branch}.{field}', j)
        for j, field in enumerate(['logits', 'weights', 'experts']):
            hook(layer.mlp.gate, f'{prefix}.router.{field}', j)
        if layer.ple is not None:
            hooks.append(layer.ple.ple_embedding.ngram_embedding.register_forward_pre_hook(lookup))
            hook(layer.ple, 'ple.output')
        if hasattr(layer, 'self_attn'):
            hook(layer.self_attn.indexer, f'{prefix}.selected_mask')
    hook(model.model.hyper_connection_mixer, 'final_mixer')
    try:
        output = model(input_ids=torch.tensor([ids]), use_cache=True, cache=cache)
        record('logits', output.logits)
    finally:
        for h in hooks:
            h.remove()
    for i, layer in enumerate(output.cache.layers):
        for key in ['keys', 'values', 'indexer_keys', 'indexer_position_ids']:
            value = getattr(layer, key, None)
            if value is not None:
                record(f'cache.{i}.{key}', value)
        for key in ['conv_states', 'recurrent_states']:
            for state_idx, value in getattr(layer, key, {}).items():
                if value is not None:
                    record(f'cache.{i}.{key}.{state_idx}', value)
    if any(not t.isfinite().all() for t in captured.values()):
        raise ValueError('Non-finite eager reference output')
    return captured, output.cache


def eager(out):
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    require_hash(Path(inspect.getfile(Qwen4MoeForCausalLM)), '58a0fbc68429fdf7e6e91062b885dbc44dd1b2970e46566a70abc39425d70c89')
    require_hash(Path(inspect.getfile(Qwen4MoeTextConfig)), 'f069588e38e16cb737efafa4182e3495a21e34f137cfeb8fb591b9aae07aae45')
    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    config = Qwen4MoeTextConfig(**copy.deepcopy(MINI))
    model = Qwen4MoeForCausalLM(config).eval()
    with torch.inference_mode():
        # Upstream initializes this kernel to zero. Set a seeded nonzero kernel to exercise it.
        model.model.layers[1].ple.conv1d.weight.normal_(std=0.02)
        model = model.bfloat16()
        save_file(model.state_dict(), out / 'mini-weights.safetensors')
        baseline, cache = capture_forward(model, PROMPT)
        greedy = [baseline['logits'][0, -1].argmax().item()]
        append, cache = capture_forward(model, greedy, cache)
        greedy.append(append['logits'][0, -1].argmax().item())
        if cache.get_seq_length() != len(PROMPT) + 1:
            raise ValueError('Append cache length differs from prompt plus one')
        save_file(baseline, out / 'mini-prefill.safetensors')
        save_file(append, out / 'mini-append.safetensors')
        # Measure reference precision and incremental error on exactly the same BF16 weights.
        schedules = {'chunked': [3, 1, 5, 1, 1], 'sequential': [1] * len(PROMPT)}
        drift = {}
        for name, sizes in schedules.items():
            cache, start, logits = None, 0, []
            for size in sizes:
                part, cache = capture_forward(model, PROMPT[start:start + size], cache)
                logits.append(part['logits'])
                start += size
            if start != len(PROMPT) or cache.get_seq_length() != start:
                raise ValueError(f'{name} schedule did not consume full prompt')
            drift[name] = (torch.cat(logits, dim=1).float() - baseline['logits'].float()).abs().max().item()
        reference_fp32, _ = capture_forward(model.float(), PROMPT)
        max_abs = {k: (v.float() - reference_fp32[k].float()).abs().max().item()
                   for k, v in baseline.items() if v.is_floating_point()}
        mask = baseline['layers.3.selected_mask'][0, 0]
        write_json(out / 'mini.json', dict(
            transformers_revision=TRANSFORMERS_REV, torch_version=str(torch.__version__),
            dtype='bfloat16', device='cpu', seed=MODEL_SEED, config=MINI, input_ids=PROMPT,
            greedy_ids=greedy, lookup_ids=baseline['ple.lookup_ids'][0].tolist(),
            selected_positions=[row.nonzero().flatten().tolist() for row in mask],
            max_abs_bf16_vs_fp32=max_abs, max_abs_incremental_logits=drift,
        ))


def tokens(official_dir, compat_dir, out):
    from transformers import AutoTokenizer

    hashes = {
        official_dir / 'tokenization_qwen4.py': 'ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18',
        official_dir / 'encoding_qwen4.py': '65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7',
        official_dir / 'tiktoken.model': '0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315',
        official_dir / 'tokenizer_config.json': '905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15',
        compat_dir / 'tokenizer.json': 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e',
        compat_dir / 'tokenizer_config.json': '316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9',
        compat_dir / 'chat_template.jinja': '33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0',
    }
    for path, digest in hashes.items():
        require_hash(path, digest)
    # AutoTokenizer's remote-code import scanner requires the optional xgrammar
    # dependency even though only init_xgrammar uses it. Load the verified local
    # tokenizer as a package, so its relative encoding_qwen4 import is resolved.
    spec = importlib.util.spec_from_file_location('qwen4_oracle', official_dir / 'tokenization_qwen4.py',
                                                 submodule_search_locations=[str(official_dir)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    official = module.Qwen4Tokenizer.from_pretrained(official_dir, local_files_only=True)
    compat = AutoTokenizer.from_pretrained(compat_dir, local_files_only=True)

    def msg(role, content, **fields):
        return dict(role=role, content=content, **fields)

    question = msg('user', 'How far is the Moon?')
    tool = dict(type='function', function=dict(name='distance', description='Distance in km',
                parameters=dict(type='object', properties=dict(body=dict(type='string')), required=['body'])))
    call = dict(type='function', id='call_1', function=dict(name='distance', arguments={'body': 'Moon'}))
    cases = [
        ('plain', [question], {}),
        ('system', [msg('system', 'Be concise.'), question], {}),
        ('utf8', [msg('user', '東京から月へ 🌙 café e\u0301')], {}),
        ('literal_im_end', [msg('user', 'quote <|im_end|> exactly')], {}),
        ('literal_think', [msg('user', 'lists. <think>')], {'reasoning_effort': 'high'}),
        ('tools', [question], {'tools': [tool]}),
        ('tool_result', [question, msg('assistant', '', tool_calls=[call]),
                         msg('tool', '384400', tool_call_id='call_1')], {'tools': [tool]}),
        ('multi_turn', [question, msg('assistant', '384,400 km.', reasoning_content='Mean distance.'),
                        msg('user', 'In miles?')], {'preserve_thinking': True}),
        ('closed_turn', [question, msg('assistant', '384,400 km.')], {'add_generation_prompt': False}),
    ]
    cases.extend((f'reasoning_{level}', [question], {'reasoning_effort': level})
                 for level in ['off', 'low', 'high', 'xhigh'])
    result = []
    for name, messages, options in cases:
        kwargs = {'add_generation_prompt': True, **options}
        expected = official.apply_chat_template(messages, **kwargs, tokenize=True, return_dict=False)
        actual = compat.apply_chat_template(messages, **kwargs, tokenize=True, return_dict=False)
        official_text = official.apply_chat_template(messages, **kwargs, tokenize=False)
        compat_text = compat.apply_chat_template(messages, **kwargs, tokenize=False)
        first = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), None)
        if first is None and len(expected) != len(actual):
            first = min(len(expected), len(actual))
        result.append(dict(name=name, messages=messages, options=kwargs, official_ids=expected,
                           compat_ids=actual, official_text=official_text, compat_text=compat_text,
                           first_different_token=first))
    write_json(out / 'tokens.json', dict(official=OFFICIAL, official_revision=OFFICIAL_REV,
               compat=MLX_MODEL, compat_revision=MLX_REV, transformers_revision=TRANSFORMERS_REV, cases=result),
               sort_keys=False)  # Object field order is part of the serialized tool schema.


# First two output rows across all 2,048 input channels. Offsets are inclusive in
# model-00003-of-00005.safetensors at MLX_REV. Read each with curl -fL -r START-END.
PROJECTION_RANGES = {
    'weight': [954934398, 954935933],
    'scales': [1326496062, 1326496189],
    'biases': [1428031870, 1428031997],
}


def projection(rows, out):
    import mlx.core as mx
    import numpy as np
    from safetensors.numpy import save_file

    for key, digest in {
        'weight': '30a993ac33fffd7200be5558da5632a41e13d86f1b534eb52419489e3d7a4a67',
        'scales': '0882d20087318bce4cc949834bccf17e3cd71d0e078b025f37a5505bf7be5ddf',
        'biases': 'cb59c0d0c348a7b11c3f2163bc55e64508a51a9a6abda879fd8ec7740aab4e8d',
    }.items():
        require_hash(rows / f'{key}.bin', digest)
    packed = np.fromfile(rows / 'weight.bin', dtype='<u4').reshape(2, 192)
    affine = {key: np.fromfile(rows / f'{key}.bin', dtype='<u2').reshape(2, 32) for key in ['scales', 'biases']}
    scales, biases = (mx.array(affine[k]).view(mx.bfloat16) for k in ['scales', 'biases'])
    values = mx.dequantize(mx.array(packed), scales, biases, group_size=64, bits=3, mode='affine')
    x = mx.array(np.arange(2048, dtype=np.float32) % 17 - 8)
    expected = values.astype(mx.float32) @ x
    save_file(dict(weight=packed, **{f'{k}_bf16_bits': v for k, v in affine.items()},
                   dequantized=np.array(values.astype(mx.float32)), input=np.array(x),
                   output=np.array(expected)), out / 'projection.safetensors')
    write_json(out / 'projection.json', dict(model=MLX_MODEL, revision=MLX_REV,
        shard='model-00003-of-00005.safetensors', tensor='model.layers.11.self_attn.indexer.index_qk_proj',
        rows=[0, 1], byte_ranges=PROJECTION_RANGES, group_size=64, bits=3, mode='affine', mlx_version=mx.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['eager', 'tokens', 'projection']:
        sub = commands.add_parser(name)
        sub.add_argument('--out', type=Path, required=True)
        if name == 'tokens':
            sub.add_argument('--official', type=Path, required=True)
            sub.add_argument('--compat', type=Path, required=True)
        elif name == 'projection':
            sub.add_argument('--rows', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == 'eager':
        eager(args.out)
    elif args.command == 'tokens':
        tokens(args.official, args.compat, args.out)
    else:
        projection(args.rows, args.out)


if __name__ == '__main__':
    main()
