"""Generate ggml_4bit.json: 4-bit blocks and the weights ggml decodes from them.

The expected weights come from ggml's own `dequantize_row_*` functions, not from
this repository. Every nibble and every packed scale bit is random, so a decoder
that puts any weight or sub-block scale in the wrong place does not match.

    python3 flare-gpu/tests/fixtures/make_ggml_4bit.py /path/to/libggml-base.dylib
"""
import ctypes
import json
import random
import struct
import sys
from pathlib import Path

ROWS, BLOCKS_PER_ROW = 3, 2

# name: (ggml function, weights per block, bytes per block, count of leading f16 fields)
FORMATS = {
    "q4_0": ("dequantize_row_q4_0", 32, 18, 1),
    "q4_1": ("dequantize_row_q4_1", 32, 20, 2),
    "q4_k": ("dequantize_row_q4_K", 256, 144, 2),
    "iq4_nl": ("dequantize_row_iq4_nl", 32, 18, 1),
    "iq4_xs": ("dequantize_row_iq4_xs", 256, 136, 1),
}

ggml = ctypes.CDLL(sys.argv[1])
ggml.ggml_version.restype = ctypes.c_char_p
rng = random.Random(20261222)
out = {
    "source": "ggml " + ggml.ggml_version().decode() + " dequantize_row_*",
    "rows": ROWS,
    "blocks_per_row": BLOCKS_PER_ROW,
    "formats": {},
}
for name, (function, weights, size, floats) in FORMATS.items():
    raw = b""
    for _ in range(ROWS * BLOCKS_PER_ROW):
        block = bytearray(rng.randbytes(size))
        for i in range(floats):
            value = rng.choice([-1, 1]) * rng.uniform(0.01, 0.1)
            struct.pack_into("<e", block, 2 * i, value)
        raw += block
    count = ROWS * BLOCKS_PER_ROW * weights
    decoded = (ctypes.c_float * count)()
    decode = getattr(ggml, function)
    decode.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    decode.restype = None
    decode(raw, decoded, count)
    out["formats"][name] = {
        "block_values": weights,
        "raw_hex": raw.hex(),
        "weights_f32le_hex": struct.pack(f"<{count}f", *decoded).hex(),
    }
Path(__file__).with_name("ggml_4bit.json").write_text(json.dumps(out, indent=1) + "\n")
