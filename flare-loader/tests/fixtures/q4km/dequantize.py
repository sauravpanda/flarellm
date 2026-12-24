"""Expand the Q4_K/Q6_K fixture to an F32 GGUF, independently of Flare and ggml code.

Usage: python3 dequantize.py input.gguf output.gguf
"""
import struct
import sys

F32, Q4_K, Q6_K = 0, 12, 14
SCALARS = {4: 'I', 6: 'f'}


def q4_k(block):
    """256 weights: d * scale * nibble - dmin * min, in eight 32-wide sub-blocks."""
    d, dmin = struct.unpack_from('<ee', block)
    c, q = block[4:16], block[16:144]
    scales = [c[j] & 63 for j in range(4)] + [(c[8 + j] & 15) | (c[j] >> 6) << 4 for j in range(4)]
    mins = [c[4 + j] & 63 for j in range(4)] + [(c[8 + j] >> 4) | (c[4 + j] >> 6) << 4 for j in range(4)]
    levels = []
    for start in range(0, 128, 32):
        part = q[start:start + 32]
        levels += [v & 15 for v in part] + [v >> 4 for v in part]
    return [d * scales[i // 32] * levels[i] - dmin * mins[i // 32] for i in range(256)]


def q6_k(block):
    """256 weights: d * scale * (6-bit level - 32), in sixteen 16-wide sub-blocks."""
    low, high = block[:128], block[128:192]
    scales = struct.unpack_from('<16b', block, 192)
    d = struct.unpack_from('<e', block, 208)[0]
    levels = []
    for half in range(2):
        for group in range(4):
            for i in range(32):
                nibble = low[half * 64 + (group & 1) * 32 + i] >> (4 if group >= 2 else 0) & 15
                levels.append((nibble | (high[half * 32 + i] >> 2 * group & 3) << 4) - 32)
    return [d * scales[i // 16] * levels[i] for i in range(256)]


def expand(data):
    offset = 8

    def read(kind):
        nonlocal offset
        value = struct.unpack_from('<' + kind, data, offset)[0]
        offset += struct.calcsize('<' + kind)
        return value

    def string():
        nonlocal offset
        size = read('Q')
        offset += size
        return struct.pack('<Q', size) + data[offset - size:offset]

    tensor_count, pair_count = read('Q'), read('Q')
    metadata = b''
    for _ in range(pair_count):
        key, kind = string(), read('I')
        value = string() if kind == 8 else struct.pack('<' + SCALARS[kind], read(SCALARS[kind]))
        if key.endswith(b'general.file_type'):
            value = struct.pack('<I', 0)  # LLAMA_FTYPE_ALL_F32
        metadata += key + struct.pack('<I', kind) + value
    tensors = []
    for _ in range(tensor_count):
        name = string()
        dims = [read('Q') for _ in range(read('I'))]
        tensors.append((name, dims, read('I'), read('Q')))
    base = (offset + 31) // 32 * 32
    header, body = b'GGUF' + struct.pack('<IQQ', 3, tensor_count, pair_count) + metadata, b''
    for name, dims, kind, start in tensors:
        count = 1
        for d in dims:
            count *= d
        source = data[base + start:]
        if kind == F32:
            values = source[:4 * count]
        else:
            size, decode = {Q4_K: (144, q4_k), Q6_K: (210, q6_k)}[kind]
            weights = []
            for b in range(count // 256):
                weights += decode(source[b * size:(b + 1) * size])
            values = struct.pack(f'<{count}f', *weights)
        body += bytes(-len(body) % 32)
        header += name + struct.pack('<I', len(dims)) + struct.pack(f'<{len(dims)}Q', *dims)
        header += struct.pack('<IQ', F32, len(body))
        body += values
    return header + bytes(-len(header) % 32) + body


if __name__ == '__main__':
    with open(sys.argv[1], 'rb') as source:
        expanded = expand(source.read())
    with open(sys.argv[2], 'wb') as output:
        output.write(expanded)
