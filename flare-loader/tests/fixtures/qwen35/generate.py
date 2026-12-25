"""Redistributable deterministic Qwen3.5 GGUF, generated without ML packages.

Usage: python3 generate.py [/path/to/dense.gguf]
The optional second file holds the same weights dequantized to F32, for a
reference free of activation-quantization noise. It is not committed: the Rust
test rebuilds it from hybrid.gguf and checks its SHA-256.
"""
import hashlib
import random
import struct
import sys
from pathlib import Path

root = Path(__file__).parent
pack = struct.pack


def string(s):
    b = s.encode()
    return pack('<Q', len(b)) + b


# Qwen3.5 conventions at toy size: three Gated DeltaNet layers, then one gated
# full-attention layer, then one MTP block that text generation must ignore.
# Two key heads serve four value heads (larger Qwen3.5 models do this; 0.8B and
# 2B have equal counts), a quarter of each 32-wide attention head is rotary,
# and the output head is tied to the embedding.
EMBD, FF, VOCAB, HEADS, KV_HEADS, HEAD_DIM = 64, 96, 128, 4, 2, 32
STATE, K_HEADS, V_HEADS, KERNEL = 32, 2, 4, 4
INNER = STATE * V_HEADS
CONV = 2 * STATE * K_HEADS + INNER
metadata = {
    'general.architecture': 'qwen35', 'qwen35.context_length': 256,
    'qwen35.embedding_length': EMBD, 'qwen35.block_count': 5,
    'qwen35.nextn_predict_layers': 1,
    'qwen35.feed_forward_length': FF, 'qwen35.attention.head_count': HEADS,
    'qwen35.attention.head_count_kv': KV_HEADS,
    'qwen35.attention.key_length': HEAD_DIM, 'qwen35.attention.value_length': HEAD_DIM,
    'qwen35.attention.layer_norm_rms_epsilon': 1e-6,
    'qwen35.rope.dimension_count': 8, 'qwen35.rope.dimension_sections': [2, 1, 1, 0],
    'qwen35.rope.freq_base': 10000000.0,
    'qwen35.full_attention_interval': 4,
    'qwen35.ssm.conv_kernel': KERNEL, 'qwen35.ssm.state_size': STATE,
    'qwen35.ssm.group_count': K_HEADS, 'qwen35.ssm.time_step_rank': V_HEADS,
    'qwen35.ssm.inner_size': INNER,
    'qwen35.vocab_size': VOCAB, 'tokenizer.ggml.model': 'none',
}
rng = random.Random(35)
tensors = []


def plain(name, dims, low, high):
    count = 1
    for d in dims:
        count *= d
    values = [rng.uniform(low, high) for _ in range(count)]
    tensors.append((name, dims, 0, pack(f'<{count}f', *values)))


def quant(name, cols, rows, scale=0.006):
    data = b''.join(pack('<e32b', scale, *[rng.randrange(-12, 13) for _ in range(32)])
                    for _ in range(rows * cols // 32))
    tensors.append((name, [cols, rows], 8, data))


def norm(name, size):
    plain(name, [size], .9, 1.1)


def ffn(prefix):
    norm(f'{prefix}.post_attention_norm.weight', EMBD)
    quant(f'{prefix}.ffn_gate.weight', EMBD, FF)
    quant(f'{prefix}.ffn_up.weight', EMBD, FF)
    quant(f'{prefix}.ffn_down.weight', FF, EMBD)


def attention(prefix):
    norm(f'{prefix}.attn_norm.weight', EMBD)
    quant(f'{prefix}.attn_q.weight', EMBD, 2 * HEADS * HEAD_DIM, .02)
    quant(f'{prefix}.attn_k.weight', EMBD, KV_HEADS * HEAD_DIM)
    quant(f'{prefix}.attn_v.weight', EMBD, KV_HEADS * HEAD_DIM)
    quant(f'{prefix}.attn_output.weight', HEADS * HEAD_DIM, EMBD, .02)
    norm(f'{prefix}.attn_q_norm.weight', HEAD_DIM)
    norm(f'{prefix}.attn_k_norm.weight', HEAD_DIM)
    ffn(prefix)


quant('token_embd.weight', EMBD, VOCAB, .02)
for layer in range(3):
    prefix = f'blk.{layer}'
    norm(f'{prefix}.attn_norm.weight', EMBD)
    quant(f'{prefix}.attn_qkv.weight', EMBD, CONV, .02)
    quant(f'{prefix}.attn_gate.weight', EMBD, INNER)
    plain(f'{prefix}.ssm_conv1d.weight', [KERNEL, CONV], -.8, .8)
    # ssm_a is -exp(A_log); with ssm_dt it makes the state decay slowly.
    plain(f'{prefix}.ssm_a', [V_HEADS], -4, -1)
    plain(f'{prefix}.ssm_dt.bias', [V_HEADS], -6, -3)
    quant(f'{prefix}.ssm_alpha.weight', EMBD, V_HEADS)
    quant(f'{prefix}.ssm_beta.weight', EMBD, V_HEADS, .02)
    norm(f'{prefix}.ssm_norm.weight', STATE)
    quant(f'{prefix}.ssm_out.weight', INNER, EMBD, .02)
    ffn(prefix)
attention('blk.3')
attention('blk.4')
quant('blk.4.nextn.eh_proj.weight', 2 * EMBD, EMBD)
for kind in ['enorm', 'hnorm', 'shared_head_norm']:
    norm(f'blk.4.nextn.{kind}.weight', EMBD)
norm('output_norm.weight', EMBD)


def dequantize(data):
    out = []
    for at in range(0, len(data), 34):
        block = struct.unpack_from('<e32b', data, at)
        out += [block[0] * q for q in block[1:]]
    return pack(f'<{len(out)}f', *out)


def build(entries):
    header = b'GGUF' + pack('<IQQ', 3, len(entries), len(metadata))
    for key, value in metadata.items():
        header += string(key)
        if isinstance(value, str):
            header += pack('<I', 8) + string(value)
        elif isinstance(value, list):
            header += pack('<IIQ', 9, 5, len(value)) + pack(f'<{len(value)}i', *value)
        elif isinstance(value, float):
            header += pack('<If', 6, value)
        else:
            header += pack('<II', 4, value)
    body = b''
    for name, dims, kind, data in entries:
        body += bytes(-len(body) % 32)
        header += string(name) + pack('<I', len(dims)) + pack(f'<{len(dims)}Q', *dims)
        header += pack('<IQ', kind, len(body))
        body += data
    return header + bytes(-len(header) % 32) + body


model = build(tensors)
(root / 'hybrid.gguf').write_bytes(model)
print('hybrid', len(model), hashlib.sha256(model).hexdigest())
dense = build([(n, d, 0, dequantize(data) if k == 8 else data) for n, d, k, data in tensors])
print('dense', len(dense), hashlib.sha256(dense).hexdigest())
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_bytes(dense)
