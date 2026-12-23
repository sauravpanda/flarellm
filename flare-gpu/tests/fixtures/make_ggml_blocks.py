"""Generate ggml_blocks.json: quantized blocks and the weights ggml decodes from them.

The expected weights come from ggml's own `dequantize_row_*` functions, not from
this repository. Every weight, scale, sign and grid-index bit is random, so a
decoder that puts any of them in the wrong place does not match.

    python3 flare-gpu/tests/fixtures/make_ggml_blocks.py /path/to/libggml-base.dylib
"""
import ctypes
import json
import random
import struct
import sys
from pathlib import Path

ROWS, BLOCKS_PER_ROW = 3, 2

# name: (ggml function, weights per block, bytes per block, offsets of the f16 fields)
FORMATS = {
    "q4_0": ("dequantize_row_q4_0", 32, 18, (0,)),
    "q4_1": ("dequantize_row_q4_1", 32, 20, (0, 2)),
    "q4_k": ("dequantize_row_q4_K", 256, 144, (0, 2)),
    "iq4_nl": ("dequantize_row_iq4_nl", 32, 18, (0,)),
    "iq4_xs": ("dequantize_row_iq4_xs", 256, 136, (0,)),
    "q2_k": ("dequantize_row_q2_K", 256, 84, (80, 82)),
    "q3_k": ("dequantize_row_q3_K", 256, 110, (108,)),
    "q5_0": ("dequantize_row_q5_0", 32, 22, (0,)),
    "q5_1": ("dequantize_row_q5_1", 32, 24, (0, 2)),
    "q5_k": ("dequantize_row_q5_K", 256, 176, (0, 2)),
    "q6_k": ("dequantize_row_q6_K", 256, 210, (208,)),
    "q8_0": ("dequantize_row_q8_0", 32, 34, (0,)),
    "iq1_s": ("dequantize_row_iq1_s", 256, 50, (0,)),
    "iq2_xxs": ("dequantize_row_iq2_xxs", 256, 66, (0,)),
    "iq2_xs": ("dequantize_row_iq2_xs", 256, 74, (0,)),
    "iq2_s": ("dequantize_row_iq2_s", 256, 82, (0,)),
    "iq3_xxs": ("dequantize_row_iq3_xxs", 256, 98, (0,)),
    "iq3_s": ("dequantize_row_iq3_s", 256, 110, (0,)),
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
for name, (function, weights, size, float_offsets) in FORMATS.items():
    raw = b""
    for _ in range(ROWS * BLOCKS_PER_ROW):
        block = bytearray(rng.randbytes(size))
        for offset in float_offsets:
            value = rng.choice([-1, 1]) * rng.uniform(0.01, 0.1)
            struct.pack_into("<e", block, offset, value)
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
Path(__file__).with_name("ggml_blocks.json").write_text(json.dumps(out, indent=1) + "\n")
