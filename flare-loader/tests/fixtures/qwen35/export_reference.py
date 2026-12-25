"""Package llama.cpp output for the Qwen3.5 fixture; expectations never come from Flare.

Usage: python3 export_reference.py /path/to/pinned/llama.cpp /path/to/reference-executable
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).parent
commit = 'f3f1a8f2760f28325a5ec20c05b171e5b7c83a29'
assert subprocess.check_output(['git', '-C', sys.argv[1], 'rev-parse', 'HEAD'], text=True).strip() == commit
# Chosen so that every greedy step wins by at least 0.36 in both runs, well above
# the noise that quantized activations add.
prompt = [51, 53, 113, 73, 62, 125, 95, 83, 100, 18, 49, 46, 48]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(model):
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / 'ids.txt', Path(tmp) / 'logits.json'
        source.write_text(' '.join(map(str, prompt)))
        subprocess.run([sys.argv[2], str(model), str(source), str(output)], check=True)
        return dict(modelSha256=digest(model), steps=json.loads(output.read_text())['steps'])


with tempfile.TemporaryDirectory() as tmp:
    dense = Path(tmp) / 'dense.gguf'
    before = digest(root / 'hybrid.gguf')
    subprocess.run([sys.executable, str(root / 'generate.py'), str(dense)], check=True)
    assert digest(root / 'hybrid.gguf') == before, 'the committed fixture is not reproducible'
    reference = dict(
        schema=1,
        referenceImplementation=dict(name='llama.cpp', commit=commit, context=256,
                                     backend='CPU, Metal disabled, flash attention disabled, f16 KV'),
        promptIds=prompt,
        q8_0=dict(run(root / 'hybrid.gguf'), tolerance=dict(absolute=.15, relative=.002)),
        f32=dict(run(dense), tolerance=dict(absolute=.002, relative=.0005)),
    )
(root / 'reference.json').write_text(json.dumps(reference) + '\n')
for kind in ['q8_0', 'f32']:
    print(kind, [s['token'] for s in reference[kind]['steps']])
