"""Package llama.cpp output for the Nanbeige fixtures; expectations never come from Flare.

Writes gqa.json and q4km.json for the two files, and *-decoded.json for the same
weights decoded to F32.

Usage: python3 export_reference.py /path/to/pinned/llama.cpp /path/to/reference-executable
Real-model reference: add /path/to/Nanbeige4.3-3B-Q4_K_M.gguf (writes real-*.json;
needs prompts.json, see export_tokenizer.py).
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import generate

root = Path(__file__).parent
commit = 'f3f1a8f2760f28325a5ec20c05b171e5b7c83a29'
assert subprocess.check_output(['git', '-C', sys.argv[1], 'rev-parse', 'HEAD'], text=True).strip() == commit
implementation = dict(name='llama.cpp', commit=commit, backend='CPU, Metal disabled, flash attention disabled, f16 KV', context=256)


def run(model, ids):
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / 'ids.txt', Path(tmp) / 'logits.json'
        source.write_text(' '.join(map(str, ids)))
        subprocess.run([sys.argv[2], str(model), str(source), str(output)], check=True, stderr=subprocess.DEVNULL)
        return json.loads(output.read_text())


def digest(path):
    result = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            result.update(block)
    return result.hexdigest()


def patched(data, loops, skip):
    """The same weights with another loop count or loop norm setting."""
    key = b'nanbeige.num_loops' + (4).to_bytes(4, 'little')
    assert data.count(key + (2).to_bytes(4, 'little')) == 1
    data = data.replace(key + (2).to_bytes(4, 'little'), key + loops.to_bytes(4, 'little'))
    key = b'nanbeige.skip_loop_final_norm' + (7).to_bytes(4, 'little')
    assert data.count(key + b'\0') == 1
    return data.replace(key + b'\0', key + bytes([skip]))


short = [2, 4, 7]
long = [(i * i * 7 + 3 * i + 1) % 128 for i in range(40)]


# Loop count, skip_loop_final_norm, prompt, greedy steps to record.
CASES = {
    'gqa': [(2, False, short, 8), (2, False, long, 8), (2, True, long, 3), (1, False, long, 3), (3, False, long, 3)],
    'q4km': [(2, False, short, 8), (2, False, long, 8)],
}


def reference_steps(data, loops, skip, prompt, count):
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / 'model.gguf'
        model.write_bytes(patched(data, loops, skip))
        return run(model, prompt)['steps'][:count]


def margin(step):
    """How far the best logit is above the second best."""
    second, best = sorted(step['logits'])[-2:]
    return best - second


def fixture(name, tolerance, decoded=False):
    path, results = root / f'{name}.gguf', []
    model = generate.decoded(path.name) if decoded else path.read_bytes()
    for loops, skip, prompt, count in CASES[name]:
        steps = reference_steps(model, loops, skip, prompt, count)
        smallest = min(map(margin, steps))
        # Every decision, but all logits only for the first and last two.
        for step in steps[2:-1]:
            del step['logits']
        for step in steps:
            if 'logits' in step:
                step['logits'] = [round(value, 5) for value in step['logits']]
        results.append(dict(numLoops=loops, skipLoopFinalNorm=skip, promptIds=prompt, steps=steps))
        print(name, 'decoded' if decoded else '', loops, skip, len(prompt), [s['token'] for s in steps], f'smallest margin {smallest:.3f}')
    (root / f'{name}{"-decoded" if decoded else ""}.json').write_text(json.dumps(dict(
        schema=1, referenceImplementation=implementation, modelSha256=digest(path),
        tolerance=tolerance, cases=results), separators=(',', ':')) + '\n')


if __name__ == '__main__':
    fixture('gqa', dict(absolute=.04, relative=.002))
    fixture('q4km', dict(absolute=.5, relative=0))
    fixture('gqa', dict(absolute=.005, relative=0), decoded=True)
    # Flare loads the Q5_K matrices of this one as Q8_0.
    fixture('q4km', dict(absolute=.02, relative=0), decoded=True)

    if len(sys.argv) > 3:
        model = Path(sys.argv[3])
        assert digest(model) == '13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8'
        prompts = json.loads((root / 'prompts.json').read_text())
        for index, conversation in enumerate(prompts['conversations'][:3]):
            r = run(model, conversation['ids'])
            for step in r['steps']:
                values = step['logits']
                top = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:10]
                indices = sorted(set(range(0, len(values), 384)) | set(top))
                step['logitIndices'] = indices
                step['logits'] = [values[i] for i in indices]
            r.update(schema=1, modelRepository='Nanbeige/Nanbeige4.3-3B-GGUF', modelFile=model.name,
                     modelSha256=digest(model), messages=conversation['messages'], promptIds=conversation['ids'],
                     tolerance=dict(absolute=.8, relative=.02), referenceImplementation=implementation)
            (root / f'real-{index}.json').write_text(json.dumps(r, separators=(',', ':')) + '\n')
            print(conversation['messages'][-1]['content'], [s['token'] for s in r['steps']])
