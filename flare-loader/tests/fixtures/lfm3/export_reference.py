"""Package llama.cpp output for the LFM3 fixtures; expectations never come from Flare.

Writes reference.json for the two files, and reference-decoded.json for the
weights of q8_0.gguf decoded to F32.

Usage: python3 export_reference.py /path/to/pinned/llama.cpp /path/to/reference-client
"""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).parent
# The shared fixture pin (f3f1a8f2) predates LFM3; this is the last commit that
# changed src/models/lfm3.cpp when the fixture was made.
COMMIT = 'b8cf501a3b19f7c474770e1af8dc87d58af4f9de'
MODELS = {
    'f32.gguf': 'b73686a0a8a2ebe8e84105b28886c6f4fa0d12b25cffdbf74c0c64143a2a45b7',
    'q8_0.gguf': '08c23c6a5ae69093b2635530d4d3d6749a92a0c4ca221eb4c720355a0cabcc81',
}
STEPS, CONTEXT = 16, 256
rng = random.Random(256)
# Shorter than the convolution, around the window of 8, and several windows long.
PROMPTS = [[2, 4, 7]] + [[rng.randrange(128) for _ in range(n)] for n in (8, 9, 70)]

assert subprocess.check_output(['git', '-C', sys.argv[1], 'rev-parse', 'HEAD'], text=True).strip() == COMMIT


def run(model, ids, chunk):
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / 'ids.txt', Path(tmp) / 'logits.json'
        source.write_text(' '.join(map(str, ids)))
        subprocess.run([sys.argv[2], str(model), str(source), str(output), str(STEPS), str(CONTEXT), str(chunk), 'f32'],
                       check=True, stderr=subprocess.DEVNULL)
        return json.loads(output.read_text())['steps']


def reference(name, model):
    cases, spread, margin = [], 0, 9
    for prompt in PROMPTS:
        steps = run(model, prompt, CONTEXT)
        # The reference itself must not depend on how the prompt is split.
        for chunk in (1, 5):
            other = run(model, prompt, chunk)
            assert [s['token'] for s in other] == [s['token'] for s in steps]
            spread = max(spread, *(abs(a - b) for s, o in zip(steps, other) for a, b in zip(s['logits'], o['logits'])))
        for s in steps:
            top = sorted(s['logits'])[-2:]
            margin = min(margin, top[1] - top[0])
            s['logits'] = [float(f'{v:.7g}') for v in s['logits']]
        cases.append(dict(model=name, prompt=prompt, steps=steps))
        print(name, len(prompt), [s['token'] for s in steps])
    print('largest logit', max(abs(v) for c in cases for s in c['steps'] for v in s['logits']))
    print('reference difference between prompt splits', spread, '; smallest greedy margin', margin)
    return cases


def write(filename, cases, digests):
    contents = dict(schema=1, referenceImplementation=dict(
        name='llama.cpp', commit=COMMIT, backend='CPU, flash attention disabled, f32 KV', context=CONTEXT),
        modelSha256=digests, cases=cases)
    (root / filename).write_text(json.dumps(contents, separators=(',', ':')) + '\n')


for name, digest in MODELS.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
write('reference.json', [c for name in MODELS for c in reference(name, root / name)], MODELS)
with tempfile.TemporaryDirectory() as tmp:
    decoded = Path(tmp) / 'decoded.gguf'
    subprocess.run([sys.executable, str(root / 'generate.py'), str(decoded)], check=True)
    write('reference-decoded.json', reference('q8_0.gguf', decoded), {'q8_0.gguf': MODELS['q8_0.gguf']})
