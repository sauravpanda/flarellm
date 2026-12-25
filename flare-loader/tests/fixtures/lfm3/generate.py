"""Redistributable deterministic LFM3 GGUFs, generated without ML packages.

Writes f32.gguf (every matrix F32) and q8_0.gguf (the same matrices as Q8_0).
The weights are random: no Liquid AI weights, code or vocabulary are used.

With an output path, writes there the Q8_0 weights decoded to F32 instead: what
an engine computes that does not quantize activations (see export_reference.py).
"""
import hashlib
import random
import struct
import sys
from pathlib import Path

root = Path(__file__).parent
pack = struct.pack

VOCAB, DIM, FFN, HEADS, KV, HEAD_DIM, WINDOW, KERNEL = 128, 32, 64, 4, 2, 16, 8, 7
# c = short convolution, f = full attention, s = sliding-window attention.
LAYERS = 'ccfcscfs'


def string(s):
    b = s.encode()
    return pack('<Q', len(b)) + b


def value(v):
    if isinstance(v, list):
        kind, body = zip(*[value(x) for x in v])
        assert len(set(kind)) == 1
        return 9, pack('<IQ', kind[0], len(v)) + b''.join(body)
    if isinstance(v, bool):
        return 7, pack('<?', v)
    if isinstance(v, str):
        return 8, string(v)
    if isinstance(v, float):
        return 6, pack('<f', v)
    return 4, pack('<I', v)


# The key set the llama.cpp converter writes for LFM3.
metadata = {
    'general.architecture': 'lfm3',
    'lfm3.block_count': len(LAYERS),
    'lfm3.context_length': 256,
    'lfm3.embedding_length': DIM,
    'lfm3.feed_forward_length': FFN,
    'lfm3.attention.head_count': HEADS,
    'lfm3.attention.head_count_kv': [0 if k == 'c' else KV for k in LAYERS],
    'lfm3.rope.freq_base': 1000000.0,
    'lfm3.rope.freq_base_swa': 10000.0,
    'lfm3.attention.layer_norm_rms_epsilon': 1e-5,
    'lfm3.attention.key_length': HEAD_DIM,
    'lfm3.attention.value_length': HEAD_DIM,
    'lfm3.rope.dimension_count': HEAD_DIM,
    'lfm3.attention.sliding_window_pattern': [k == 's' for k in LAYERS],
    'lfm3.attention.sliding_window': WINDOW,
    'lfm3.shortconv.l_cache': KERNEL,
    'lfm3.vocab_size': VOCAB,
    'tokenizer.ggml.model': 'none',
}


def quantize_q8_0(values):
    out = b''
    for i in range(0, len(values), 32):
        block = values[i:i + 32]
        scale = max(abs(v) for v in block) / 127
        # Round-trip the scale through f16, the stored precision.
        stored = pack('<e', scale)
        inverse = 1 / scale if scale else 0
        out += stored + pack('<32b', *[max(-127, min(127, round(v * inverse))) for v in block])
    return out


def decode_q8_0(data):
    out = b''
    for i in range(0, len(data), 34):
        scale, *weights = struct.unpack('<e32b', data[i:i + 34])
        out += pack('<32f', *[scale * w for w in weights])
    return out


def build(quantized, decoded=False):
    rng = random.Random(1703)
    tensors = []

    def tensor(name, cols, rows=None, spread=None, matrix=False, center=1):
        dims = [cols] if rows is None else [cols, rows]
        if rows is None:
            values = [center * (1 + rng.uniform(-.2, .2)) for _ in range(cols)]
        else:
            values = [rng.uniform(-spread, spread) for _ in range(cols * rows)]
        if matrix and quantized:
            data = quantize_q8_0(values)
            tensors.append((name, dims, 0, decode_q8_0(data)) if decoded else (name, dims, 8, data))
        else:
            tensors.append((name, dims, 0, pack(f'<{len(values)}f', *values)))

    tensor('token_embd.weight', DIM, VOCAB, .5, matrix=True)
    tensor('output_norm.weight', DIM)
    # Partial rotary factor 0.5: the converter masks the trailing pairs with 1e30.
    pairs = HEAD_DIM // 2
    tensors.append(('rope_freqs.weight', [pairs], 0,
                    pack(f'<{pairs}f', *[1.0 if i < pairs // 2 else 1e30 for i in range(pairs)])))
    for i, kind in enumerate(LAYERS):
        for norm in ['attn_norm', 'ffn_norm']:
            tensor(f'blk.{i}.{norm}.weight', DIM)
        # Small residual branches, as in trained models: with weights near 1 this
        # random network turns the rounding of Q8_0 activations into large errors.
        for norm in ['post_attention_norm', 'post_ffw_norm']:
            tensor(f'blk.{i}.{norm}.weight', DIM, center=.15)
        for name, cols, rows in [('ffn_gate', DIM, FFN), ('ffn_up', DIM, FFN), ('ffn_down', FFN, DIM)]:
            tensor(f'blk.{i}.{name}.weight', cols, rows, .3, matrix=True)
        if kind == 'c':
            tensor(f'blk.{i}.shortconv.conv.weight', KERNEL, DIM, .6)
            tensor(f'blk.{i}.shortconv.in_proj.weight', DIM, 3 * DIM, .3, matrix=True)
            tensor(f'blk.{i}.shortconv.out_proj.weight', DIM, DIM, .3, matrix=True)
        else:
            for name, cols, rows in [('attn_q', DIM, HEADS * HEAD_DIM), ('attn_k', DIM, KV * HEAD_DIM),
                                     ('attn_v', DIM, KV * HEAD_DIM), ('attn_output', HEADS * HEAD_DIM, DIM),
                                     ('attn_gate', DIM, HEADS)]:
                tensor(f'blk.{i}.{name}.weight', cols, rows, .4, matrix=True)
            tensor(f'blk.{i}.attn_q_norm.weight', HEAD_DIM)
            tensor(f'blk.{i}.attn_k_norm.weight', HEAD_DIM)

    header = b'GGUF' + pack('<IQQ', 3, len(tensors), len(metadata))
    for key, v in metadata.items():
        kind, body = value(v)
        header += string(key) + pack('<I', kind) + body
    body = b''
    for name, dims, kind, data in tensors:
        body += bytes(-len(body) % 32)
        header += string(name) + pack('<I', len(dims)) + pack(f'<{len(dims)}Q', *dims) + pack('<IQ', kind, len(body))
        body += data
    return header + bytes(-len(header) % 32) + body


if len(sys.argv) > 1:
    Path(sys.argv[1]).write_bytes(build(True, decoded=True))
    sys.exit()
for filename, quantized in [('f32.gguf', False), ('q8_0.gguf', True)]:
    model = build(quantized)
    (root / filename).write_bytes(model)
    print(filename, len(model), hashlib.sha256(model).hexdigest())
