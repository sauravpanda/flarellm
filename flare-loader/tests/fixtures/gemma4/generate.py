"""Redistributable deterministic Gemma 4 (E2B layout) GGUF, generated without ML packages."""
import hashlib
import random
import struct
from pathlib import Path

root = Path(__file__).parent
pack = struct.pack

DIM, HEADS, PER_LAYER, VOCAB = 64, 2, 32, 128
HEAD_SLIDING, HEAD_GLOBAL = 32, 64
# Four layers write keys and values; the last two reuse layers 2 (sliding) and
# 3 (global), as E2B's layers 15..34 reuse layers 13 and 14.
SLIDING = [True, False, True, False, True, False]
SHARED = 2
FFN = [64 if i < len(SLIDING) - SHARED else 128 for i in range(len(SLIDING))]


def string(s):
    b = s.encode()
    return pack('<Q', len(b)) + b


metadata = {
    'general.architecture': 'gemma4', 'gemma4.block_count': len(SLIDING),
    'gemma4.context_length': 1024, 'gemma4.embedding_length': DIM,
    'gemma4.feed_forward_length': FFN, 'gemma4.attention.head_count': HEADS,
    'gemma4.attention.head_count_kv': 1, 'gemma4.rope.freq_base': 1000000.0,
    'gemma4.rope.freq_base_swa': 10000.0,
    'gemma4.attention.layer_norm_rms_epsilon': 1e-6,
    'gemma4.attention.key_length': HEAD_GLOBAL, 'gemma4.attention.value_length': HEAD_GLOBAL,
    'gemma4.attention.key_length_swa': HEAD_SLIDING,
    'gemma4.attention.value_length_swa': HEAD_SLIDING,
    'gemma4.rope.dimension_count': HEAD_GLOBAL, 'gemma4.rope.dimension_count_swa': HEAD_SLIDING,
    'gemma4.final_logit_softcapping': 30.0, 'gemma4.attention.sliding_window': 8,
    'gemma4.attention.shared_kv_layers': SHARED,
    'gemma4.embedding_length_per_layer_input': PER_LAYER,
    'gemma4.attention.sliding_window_pattern': SLIDING,
    'gemma4.vocab_size': VOCAB, 'tokenizer.ggml.model': 'none',
}
rng = random.Random(4)
tensors = []


def f32(name, values):
    tensors.append((name, [len(values)], 0, pack(f'<{len(values)}f', *values)))


def norm(name, size, center=1.0):
    f32(name, [center * (1 + rng.uniform(-.2, .2)) for _ in range(size)])


def matrix(name, cols, rows, kind, spread=.15):
    if kind == 'BF16':
        # Upper half of an f32, rounded toward zero.
        data = b''.join(pack('<f', rng.uniform(-spread, spread))[2:] for _ in range(cols * rows))
        ggml = 30
    elif kind == 'F32':
        data = pack(f'<{cols * rows}f', *[rng.uniform(-spread, spread) for _ in range(cols * rows)])
        ggml = 0
    elif kind == 'F16':
        data = pack(f'<{cols * rows}e', *[rng.uniform(-spread, spread) for _ in range(cols * rows)])
        ggml = 1
    elif kind == 'Q8_0':
        data = b''.join(pack('<e32b', spread / 127, *[rng.randrange(-127, 128) for _ in range(32)])
                        for _ in range(rows * cols // 32))
        ggml = 8
    else:
        data = b''.join(pack('<e', spread / 8) + bytes(rng.randrange(256) for _ in range(16))
                        for _ in range(rows * cols // 32))
        ggml = 2
    tensors.append((name, [cols, rows], ggml, data))


def value(v):
    if isinstance(v, list):
        kind = 7 if isinstance(v[0], bool) else 4
        return pack('<IIQ', 9, kind, len(v)) + pack(f"<{len(v)}{'?' if kind == 7 else 'I'}", *v)
    if isinstance(v, str):
        return pack('<I', 8) + string(v)
    return pack('<If', 6, v) if isinstance(v, float) else pack('<II', 4, v)


def write(filename, embedding, table, projection, layer):
    tensors.clear()
    matrix('token_embd.weight', DIM, VOCAB, embedding)
    matrix('per_layer_token_embd.weight', PER_LAYER * len(SLIDING), VOCAB, table)
    matrix('per_layer_model_proj.weight', DIM, PER_LAYER * len(SLIDING), projection)
    norm('per_layer_proj_norm.weight', PER_LAYER, .5)
    norm('output_norm.weight', DIM, 8)
    # Proportional RoPE: only the first quarter of the pairs rotates.
    f32('rope_freqs.weight', [1.0] * (HEAD_GLOBAL // 8) + [1e30] * (HEAD_GLOBAL // 2 - HEAD_GLOBAL // 8))
    for i, sliding in enumerate(SLIDING):
        head = HEAD_SLIDING if sliding else HEAD_GLOBAL

        def name(part):
            return f'blk.{i}.{part}.weight'

        norm(name('attn_norm'), DIM)
        norm(name('ffn_norm'), DIM)
        # Random layers amplify rounding differences. Small residual contributions
        # keep the reference well conditioned.
        for part in ['post_attention_norm', 'post_ffw_norm', 'post_norm']:
            norm(name(part), DIM, .3)
        norm(name('attn_q_norm'), head, .5)
        matrix(name('attn_q'), DIM, HEADS * head, layer)
        if i < len(SLIDING) - SHARED:
            norm(name('attn_k_norm'), head, .5)
            matrix(name('attn_k'), DIM, head, layer)
            matrix(name('attn_v'), DIM, head, layer)
        matrix(name('attn_output'), HEADS * head, DIM, layer)
        matrix(name('ffn_gate'), DIM, FFN[i], layer)
        matrix(name('ffn_up'), DIM, FFN[i], layer)
        matrix(name('ffn_down'), FFN[i], DIM, layer)
        matrix(name('inp_gate'), DIM, PER_LAYER, layer)
        matrix(name('proj'), PER_LAYER, DIM, layer)
        f32(name('layer_output_scale'), [rng.uniform(.6, .9)])

    header = b'GGUF' + pack('<IQQ', 3, len(tensors), len(metadata))
    for key, v in metadata.items():
        header += string(key) + value(v)
    body = b''
    for name, dims, kind, data in tensors:
        body += bytes(-len(body) % 32)
        header += string(name) + pack('<I', len(dims)) + pack(f'<{len(dims)}Q', *dims) + pack('<IQ', kind, len(body))
        body += data
    model = header + bytes(-len(header) % 32) + body
    (root / filename).write_bytes(model)
    print(filename, len(model), hashlib.sha256(model).hexdigest())


# llama.cpp rounds the inputs of F16 and BF16 matrices to 16 bits and those of Q8_0 and
# Q4_0 matrices to 8 bits, so only the F32 model can be compared closely. The
# other one has the formats of the official Q4_0 file.
write('e2b-f32.gguf', 'F32', 'F16', 'F32', 'F32')
write('e2b-q4_0.gguf', 'Q8_0', 'Q4_0', 'BF16', 'Q4_0')
