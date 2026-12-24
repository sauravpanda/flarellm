"""Redistributable deterministic Q4_K_M-style Llama GGUF, generated without ML packages."""
import hashlib
import math
import random
import struct
from pathlib import Path

root = Path(__file__).parent
pack = struct.pack
F32, Q4_K, Q6_K = 0, 12, 14
HIDDEN, FFN, VOCAB = 256, 256, 128

def string(s):
    b = s.encode()
    return pack('<Q', len(b)) + b

# 256 is the narrowest row that holds a whole K-quant super-block. general.file_type
# 15 is llama.cpp's LLAMA_FTYPE_MOSTLY_Q4_K_M.
metadata = {
    'general.architecture': 'llama', 'general.file_type': 15,
    'llama.context_length': 256, 'llama.embedding_length': HIDDEN,
    'llama.block_count': 2, 'llama.feed_forward_length': FFN,
    'llama.attention.head_count': 4, 'llama.attention.head_count_kv': 2,
    'llama.rope.dimension_count': 64, 'llama.rope.freq_base': 500000.0,
    'llama.attention.layer_norm_rms_epsilon': 1e-5,
    'llama.vocab_size': VOCAB, 'tokenizer.ggml.model': 'none',
}
rng = random.Random(172)

def noise(count):
    return rng.getrandbits(8 * count).to_bytes(count, 'little')

tensors = []

def q4_k_block():
    """ggml block_q4_K: d, dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles."""
    scales = [rng.randrange(24, 64) for _ in range(8)]
    # dmin = 7.5 d, so a min close to its scale centres the sub-block on zero.
    mins = [min(63, max(0, s + rng.randrange(-4, 5))) for s in scales]
    packed = [scales[j] | (scales[j + 4] >> 4) << 6 for j in range(4)]
    packed += [mins[j] | (mins[j + 4] >> 4) << 6 for j in range(4)]
    packed += [(scales[j + 4] & 15) | (mins[j + 4] & 15) << 4 for j in range(4)]
    d = rng.uniform(3e-4, 5e-4)
    return pack('<ee', d, 7.5 * d) + bytes(packed) + noise(128)

def q6_k_block():
    """ggml block_q6_K: 128 bytes of low nibbles, 64 of high bits, 16 signed scales, d."""
    scales = [rng.choice((-1, 1)) * rng.randrange(48, 128) for _ in range(16)]
    return noise(192) + pack('<16b', *scales) + pack('<e', rng.uniform(6.2e-5, 9e-5))

def tensor(name, kind, cols, rows=None):
    if kind == F32:
        data = pack('<%df' % cols, *[1 + rng.uniform(-.1, .1) for _ in range(cols)])
    else:
        block = q4_k_block if kind == Q4_K else q6_k_block
        data = b''.join(block() for _ in range(rows * cols // 256))
    # Q/K rows are GGUF adjacent-pair (llama.cpp LlamaModel.permute) order.
    tensors.append((name, [cols] if rows is None else [cols, rows], kind, data))

# llama.cpp's Q4_K_M keeps the tied embedding and the attn_v/ffn_down of some
# layers in Q6_K and stores everything else in Q4_K.
tensor('token_embd.weight', Q6_K, HIDDEN, VOCAB)
for layer in range(2):
    more_bits = Q6_K if layer == 0 else Q4_K
    for kind in ['attn_norm', 'ffn_norm']:
        tensor(f'blk.{layer}.{kind}.weight', F32, HIDDEN)
    for kind, quant, cols, rows in [
            ('attn_q', Q4_K, HIDDEN, 256), ('attn_k', Q4_K, HIDDEN, 128),
            ('attn_v', more_bits, HIDDEN, 128), ('attn_output', Q4_K, 256, HIDDEN),
            ('ffn_gate', Q4_K, HIDDEN, FFN), ('ffn_up', Q4_K, HIDDEN, FFN),
            ('ffn_down', more_bits, FFN, HIDDEN)]:
        tensor(f'blk.{layer}.{kind}.weight', quant, cols, rows)
tensor('output_norm.weight', F32, HIDDEN)

def rope_factors(half, base=500000.0, factor=32.0, low=1.0, high=4.0, context=64):
    """Llama 3 RoPE scaling, as llama.cpp's converter writes it for Llama 3.1/3.2.

    The real models use an original context of 8192. A context of 64 moves the
    scaled band to short wavelengths, so a few positions are enough to tell
    scaled from unscaled frequencies.
    """
    for i in range(half):
        wavelength = 2 * math.pi * base ** (i / half)
        if wavelength < context / high:
            yield 1.0
        elif wavelength > context / low:
            yield factor
        else:
            smooth = (context / wavelength - low) / (high - low)
            yield 1 / ((1 - smooth) / factor + smooth)

tensors.append(('rope_freqs.weight', [32], F32, pack('<32f', *rope_factors(32))))
header = b'GGUF' + pack('<IQQ', 3, len(tensors), len(metadata))
for key, value in metadata.items():
    kind = 8 if isinstance(value, str) else 6 if isinstance(value, float) else 4
    header += string(key) + pack('<I', kind)
    header += string(value) if kind == 8 else pack('<f' if kind == 6 else '<I', value)
body = b''
for name, dims, kind, data in tensors:
    body += bytes(-len(body) % 32)
    header += string(name) + pack('<I', len(dims)) + pack('<' + 'Q' * len(dims), *dims) + pack('<IQ', kind, len(body))
    body += data
model = header + bytes(-len(header) % 32) + body
(root / 'gqa.gguf').write_bytes(model)
print(hashlib.sha256(model).hexdigest())
