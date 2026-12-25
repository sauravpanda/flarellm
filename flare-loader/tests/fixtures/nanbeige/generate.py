"""Redistributable deterministic Nanbeige GGUFs, generated without ML packages.

`python3 generate.py` writes both. `decoded(name)` returns one with the same
weights as F32: what an engine computes that does not quantize activations
(see export_reference.py).
"""
import hashlib
import random
import struct
from pathlib import Path

root = Path(__file__).parent
pack = struct.pack
F32, Q8_0, Q4_K, Q5_K, Q6_K = 0, 8, 12, 13, 14


def string(s):
    b = s.encode()
    return pack('<Q', len(b)) + b


def noise(rng, count):
    return rng.getrandbits(8 * count).to_bytes(count, 'little')


def q8_0(rng, scale=1.0):
    return pack('<e32b', 0.006 * scale, *[rng.randrange(-12, 13) for _ in range(32)])


def six_bit(scales, mins):
    packed = [scales[j] | (scales[j + 4] >> 4) << 6 for j in range(4)]
    packed += [mins[j] | (mins[j + 4] >> 4) << 6 for j in range(4)]
    packed += [(scales[j + 4] & 15) | (mins[j + 4] & 15) << 4 for j in range(4)]
    return bytes(packed)


def q4_k(rng):
    """ggml block_q4_K: d, dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles."""
    scales = [rng.randrange(24, 64) for _ in range(8)]
    # dmin = 7.5 d, so a min close to its scale centres the sub-block on zero.
    mins = [min(63, max(0, s + rng.randrange(-4, 5))) for s in scales]
    d = rng.uniform(1.5e-4, 2.5e-4)
    return pack('<ee', d, 7.5 * d) + six_bit(scales, mins) + noise(rng, 128)


def q5_k(rng):
    """ggml block_q5_K: as Q4_K, with 32 bytes of high bits before the nibbles."""
    scales = [rng.randrange(24, 64) for _ in range(8)]
    mins = [min(63, max(0, s + rng.randrange(-4, 5))) for s in scales]
    d = rng.uniform(0.8e-4, 1.2e-4)
    return pack('<ee', d, 15.5 * d) + six_bit(scales, mins) + noise(rng, 160)


def q6_k(rng):
    """ggml block_q6_K: 128 bytes of low nibbles, 64 of high bits, 16 signed scales, d."""
    scales = [rng.choice((-1, 1)) * rng.randrange(48, 128) for _ in range(16)]
    return noise(rng, 192) + pack('<16b', *scales) + pack('<e', rng.uniform(3.1e-5, 4.5e-5))


def six_bit_values(packed):
    """Inverse of six_bit."""
    scales = [packed[j] & 63 for j in range(4)] + [packed[8 + j] & 15 | packed[j] >> 6 << 4 for j in range(4)]
    mins = [packed[4 + j] & 63 for j in range(4)] + [packed[8 + j] >> 4 | packed[4 + j] >> 6 << 4 for j in range(4)]
    return scales, mins


def decode(kind, block):
    """The weights of one block, as ggml's dequantize_row functions give them."""
    if kind == Q8_0:
        d, *q = struct.unpack('<e32b', block)
        return [d * v for v in q]
    if kind == Q6_K:
        q = []
        for half in range(2):
            low, high = block[64 * half:64 * (half + 1)], block[128 + 32 * half:160 + 32 * half]
            for part in range(4):
                nibbles = low[32 * (part % 2):32 * (part % 2 + 1)]
                q += [((n >> 4 * (part // 2)) & 15 | (h >> 2 * part & 3) << 4) - 32 for n, h in zip(nibbles, high)]
        *scales, d = struct.unpack('<16be', block[192:])
        return [d * scales[i // 16] * v for i, v in enumerate(q)]
    d, dmin = struct.unpack('<ee', block[:4])
    scales, mins = six_bit_values(block[4:16])
    high, low = (block[16:48], block[48:]) if kind == Q5_K else (bytes(32), block[16:])
    q = []
    for group in range(4):
        nibbles = low[32 * group:32 * (group + 1)]
        for part in range(2):
            q += [n >> 4 * part & 15 | (h >> (2 * group + part) & 1) << 4 for n, h in zip(nibbles, high)]
    return [d * scales[i // 32] * v - dmin * mins[i // 32] for i, v in enumerate(q)]


BLOCKS = {Q8_0: (32, q8_0), Q4_K: (256, q4_k), Q5_K: (256, q5_k), Q6_K: (256, q6_k)}


def build(seed, hidden, ffn, heads, kv_heads, head_dim, file_type, kind_of, as_f32=False):
    """`kind_of(tensor, layer)` picks the ggml type of a matrix; `as_f32` decodes it."""
    rng = random.Random(seed)
    vocab, layers = 128, 2
    # Nanbeige 4.3 conventions: two loops, a norm after each of them, a head
    # size that is not hidden / heads, and a very large RoPE base.
    metadata = {
        'general.architecture': 'nanbeige', 'general.file_type': file_type,
        'nanbeige.block_count': layers, 'nanbeige.context_length': 256,
        'nanbeige.embedding_length': hidden, 'nanbeige.feed_forward_length': ffn,
        'nanbeige.attention.head_count': heads, 'nanbeige.attention.head_count_kv': kv_heads,
        'nanbeige.attention.key_length': head_dim, 'nanbeige.attention.value_length': head_dim,
        'nanbeige.rope.dimension_count': head_dim, 'nanbeige.rope.freq_base': 120000000.0,
        'nanbeige.attention.layer_norm_rms_epsilon': 1e-5, 'nanbeige.vocab_size': vocab,
        'nanbeige.num_loops': 2, 'nanbeige.skip_loop_final_norm': False,
        'tokenizer.ggml.model': 'none',
    }
    tensors = []

    def tensor(tensor_name, cols, rows=None, kind=F32):
        dims = [cols] if rows is None else [cols, rows]
        if rows is None:
            data = pack(f'<{cols}f', *[1 + rng.uniform(-.1, .1) for _ in range(cols)])
        elif kind == F32:
            data = pack(f'<{cols * rows}f', *[rng.uniform(-.15, .15) for _ in range(cols * rows)])
        else:
            size, block = BLOCKS[kind]
            assert cols % size == 0
            blocks = [block(rng) for _ in range(rows * cols // size)]
            data = b''.join(blocks)
            if as_f32:
                data = b''.join(pack(f'<{size}f', *decode(kind, b)) for b in blocks)
                kind = F32
        # Q/K rows are in GGUF adjacent-pair (llama.cpp LlamaModel.permute) order.
        tensors.append((tensor_name, dims, kind, data))

    tensor('token_embd.weight', hidden, vocab, kind_of('token_embd', 0))
    for layer in range(layers):
        for norm in ['attn_norm', 'ffn_norm']:
            tensor(f'blk.{layer}.{norm}.weight', hidden)
        for matrix, cols, rows in [
                ('attn_q', hidden, heads * head_dim), ('attn_k', hidden, kv_heads * head_dim),
                ('attn_v', hidden, kv_heads * head_dim), ('attn_output', heads * head_dim, hidden),
                ('ffn_gate', hidden, ffn), ('ffn_up', hidden, ffn), ('ffn_down', ffn, hidden)]:
            tensor(f'blk.{layer}.{matrix}.weight', cols, rows, kind_of(matrix, layer))
    tensor('output_norm.weight', hidden)
    tensor('output.weight', hidden, vocab, kind_of('output', 0))

    header = b'GGUF' + pack('<IQQ', 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        if isinstance(value, bool):
            header += string(key) + pack('<I?', 7, value)
        elif isinstance(value, str):
            header += string(key) + pack('<I', 8) + string(value)
        elif isinstance(value, float):
            header += string(key) + pack('<If', 6, value)
        else:
            header += string(key) + pack('<II', 4, value)
    body = b''
    for tensor_name, dims, kind, data in tensors:
        body += bytes(-len(body) % 32)
        header += string(tensor_name) + pack('<I', len(dims)) + pack(f'<{len(dims)}Q', *dims)
        header += pack('<IQ', kind, len(body))
        body += data
    model = header + bytes(-len(header) % 32) + body
    return model


def q8(tensor, layer):
    return F32 if tensor in ('token_embd', 'output') else Q8_0


def q4_k_m(tensor, layer):
    """The type mix of the official Q4_K_M file: Q4_K, with Q5_K, Q6_K and Q8_0."""
    if tensor in ('token_embd', 'output'):
        return Q6_K
    if tensor == 'attn_output':
        return Q8_0  # 128 columns: too narrow for a K-quant block
    return {('attn_v', 0): Q6_K, ('ffn_down', 0): Q6_K, ('attn_k', 1): Q5_K,
            ('ffn_down', 1): Q5_K}.get((tensor, layer), Q4_K)


# 4 heads of 32, so 128 wide in attention over a 64 or 256 wide model.
FIXTURES = {
    'gqa.gguf': (64, 96, 4, 2, 32, 7, q8),
    'q4km.gguf': (256, 256, 4, 2, 32, 15, q4_k_m),
}
# Seeds picked by select_seeds.py, from llama.cpp's output alone.
SEEDS = {'gqa.gguf': 23, 'q4km.gguf': 139}


def decoded(fixture):
    return build(SEEDS[fixture], *FIXTURES[fixture], as_f32=True)


if __name__ == '__main__':
    for fixture, arguments in FIXTURES.items():
        model = build(SEEDS[fixture], *arguments)
        (root / fixture).write_bytes(model)
        print(fixture, len(model), hashlib.sha256(model).hexdigest())
