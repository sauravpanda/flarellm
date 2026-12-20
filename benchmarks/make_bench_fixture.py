"""Write a deterministic synthetic Llama Q8_0 GGUF for CI performance checks.

Usage: python3 benchmarks/make_bench_fixture.py out.gguf

No downloads and no trained weights: the values only need to be nonzero and
reproducible, because the regression check measures speed, not output. The
shape (4 layers, 256 hidden, 768 FFN, 4 query / 2 KV heads of 64, 4096
vocabulary, 2048 context) is large enough that per-token work dominates timer
and dispatch noise, and small (about 9 MB) so CI generates it in seconds.
Layer matrices and the output projection are Q8_0 like the real benchmark
models; embeddings and norms are F32.
"""
import struct
import sys
from pathlib import Path

LAYERS, DIM, FFN, HEADS, KV_HEADS, HEAD_DIM, VOCAB, CONTEXT = 4, 256, 768, 4, 2, 64, 4096, 2048
pack = struct.pack


def string(value):
    data = value.encode()
    return pack('<Q', len(data)) + data


def q8_0(rows, cols, seed):
    # One Q8_0 block: f16 scale + 32 int8 values.
    assert cols % 32 == 0
    quants = bytes(((i * 13 + seed) % 15 - 7) & 0xFF for i in range(rows * cols))
    scale = pack('<e', 0.004)
    return b''.join(scale + quants[b * 32:(b + 1) * 32] for b in range(rows * cols // 32))


def f32(count, seed, value=None):
    if value is not None:
        return pack(f'<{count}f', *([value] * count))
    return pack(f'<{count}f', *[(((i * 13 + seed) % 37) - 18) * 0.01 for i in range(count)])


metadata = {
    'general.architecture': 'llama',
    'llama.context_length': CONTEXT,
    'llama.embedding_length': DIM,
    'llama.block_count': LAYERS,
    'llama.feed_forward_length': FFN,
    'llama.attention.head_count': HEADS,
    'llama.attention.head_count_kv': KV_HEADS,
    'llama.rope.dimension_count': HEAD_DIM,
}
tensors = []


def add(name, dims, kind, data):
    tensors.append((name, dims, kind, data))


# GGUF dims are [columns, rows].
add('token_embd.weight', [DIM, VOCAB], 0, f32(DIM * VOCAB, 1))
for layer in range(LAYERS):
    add(f'blk.{layer}.attn_norm.weight', [DIM], 0, f32(DIM, 0, 1.0))
    add(f'blk.{layer}.ffn_norm.weight', [DIM], 0, f32(DIM, 0, 1.0))
    shapes = {
        'attn_q': (HEADS * HEAD_DIM, DIM), 'attn_k': (KV_HEADS * HEAD_DIM, DIM),
        'attn_v': (KV_HEADS * HEAD_DIM, DIM), 'attn_output': (DIM, HEADS * HEAD_DIM),
        'ffn_gate': (FFN, DIM), 'ffn_up': (FFN, DIM), 'ffn_down': (DIM, FFN),
    }
    for name, (rows, cols) in shapes.items():
        add(f'blk.{layer}.{name}.weight', [cols, rows], 8, q8_0(rows, cols, layer * 31 + len(name)))
add('output_norm.weight', [DIM], 0, f32(DIM, 0, 1.0))
add('output.weight', [DIM, VOCAB], 8, q8_0(VOCAB, DIM, 5))

header = b'GGUF' + pack('<IQQ', 3, len(tensors), len(metadata))
for key, value in metadata.items():
    header += string(key) + pack('<I', 8 if isinstance(value, str) else 4)
    header += string(value) if isinstance(value, str) else pack('<I', value)
body = b''
for name, dims, kind, data in tensors:
    body += bytes((-len(body)) % 32)
    header += string(name) + pack('<I', len(dims)) + pack('<' + 'Q' * len(dims), *dims) + pack('<IQ', kind, len(body))
    body += data
header += bytes((-len(header)) % 32)
Path(sys.argv[1]).write_bytes(header + body)
