"""Redistributable deterministic Qwen2 GGUF with GQA, generated without ML packages."""
import hashlib
import random
import struct
from pathlib import Path

root = Path(__file__).parent
pack = struct.pack

def string(s):
    b = s.encode()
    return pack('<Q', len(b)) + b

# Qwen2/Qwen2.5 conventions: Q/K/V biases, split-half (NEOX) RoPE rows left in
# HF order by the converter, RoPE base 1e6, epsilon 1e-6 and a tied output head.
metadata = {
    'general.architecture': 'qwen2', 'qwen2.context_length': 256,
    'qwen2.embedding_length': 128, 'qwen2.block_count': 2,
    'qwen2.feed_forward_length': 192, 'qwen2.attention.head_count': 4,
    'qwen2.attention.head_count_kv': 2, 'qwen2.rope.freq_base': 1000000.0,
    'qwen2.attention.layer_norm_rms_epsilon': 1e-6,
    'qwen2.vocab_size': 128, 'tokenizer.ggml.model': 'none',
}
rng = random.Random(585)
tensors = []

def tensor(name, cols, rows=None, quant=False):
    dims = [cols] if rows is None else [cols, rows]
    if rows is None and name.endswith('.bias'):
        data = pack('<' + 'f' * cols, *[rng.uniform(-.5, .5) for _ in range(cols)])
    elif rows is None:
        data = pack('<' + 'f' * cols, *[1 + rng.uniform(-.1, .1) for _ in range(cols)])
    elif quant:
        data = b''.join(pack('<e32b', 0.009, *[rng.randrange(-16, 17) for _ in range(32)])
                        for _ in range(rows * cols // 32))
    else:
        data = pack('<' + 'f' * (cols * rows), *[rng.uniform(-.05, .05) for _ in range(cols * rows)])
    # Qwen2 GGUF keeps HF split-half rows, consumed directly by llama.cpp.
    tensors.append((name, dims, 8 if quant else 0, data))

tensor('token_embd.weight', 128, 128)
for layer in range(2):
    for kind in ['attn_norm', 'ffn_norm']:
        tensor(f'blk.{layer}.{kind}.weight', 128)
    for kind, cols, rows in [('attn_q',128,128), ('attn_k',128,64), ('attn_v',128,64),
                             ('attn_output',128,128), ('ffn_gate',128,192),
                             ('ffn_up',128,192), ('ffn_down',192,128)]:
        tensor(f'blk.{layer}.{kind}.weight', cols, rows, quant=True)
    for kind, rows in [('attn_q', 128), ('attn_k', 64), ('attn_v', 64)]:
        tensor(f'blk.{layer}.{kind}.bias', rows)
tensor('output_norm.weight', 128)
# No output.weight: tied token embedding, as in Qwen2.5-0.5B.
header = b'GGUF' + pack('<IQQ', 3, len(tensors), len(metadata))
for key, value in metadata.items():
    kind = 8 if isinstance(value, str) else 6 if isinstance(value, float) else 4
    header += string(key) + pack('<I', kind)
    header += string(value) if kind == 8 else pack('<f' if kind == 6 else '<I', value)
body = b''
for name, dims, kind, data in tensors:
    body += bytes(-len(body) % 32)
    header += string(name) + pack('<I',len(dims)) + pack('<'+'Q'*len(dims),*dims) + pack('<IQ',kind,len(body))
    body += data
model = header + bytes(-len(header) % 32) + body
(root / 'gqa.gguf').write_bytes(model)
print(hashlib.sha256(model).hexdigest())
