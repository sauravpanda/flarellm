"""Package llama.cpp output for the Gemma 4 fixture; expectations never come from Flare.

Usage: python3 export_reference.py /path/to/pinned/llama.cpp /path/to/reference-executable
       ... MODEL.gguf OUTPUT.json PROMPT-IDS...
The second form writes a reference for a real model, for the opt-in test. Each
PROMPT-IDS is a quoted list of token IDs, such as "2 105 2364".
"""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).parent
commit = 'f3f1a8f2760f28325a5ec20c05b171e5b7c83a29'
assert subprocess.check_output(['git', '-C', sys.argv[1], 'rev-parse', 'HEAD'], text=True).strip() == commit
CONTEXT = 512


def run(model, ids, steps):
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / 'ids.txt', Path(tmp) / 'logits.json'
        source.write_text(' '.join(map(str, ids)))
        subprocess.run([sys.argv[2], str(model), str(source), str(output), str(CONTEXT), str(steps)],
                       check=True, stderr=subprocess.DEVNULL)
        return json.loads(output.read_text())


if len(sys.argv) > 3:
    cases = [dict(promptIds=ids, **run(sys.argv[3], ids, 16))
             for ids in ([int(i) for i in prompt.split()] for prompt in sys.argv[5:])]
    Path(sys.argv[4]).write_text(json.dumps(dict(cases=cases)))
    raise SystemExit


def margin(step):
    first, second = sorted(step['logits'])[:-3:-1]
    return first - second


# The sliding window is 8. The last prompt also exceeds Flare's 264-position ring.
SHAPES = [(3, 16), (40, 8), (300, 4)]
# Bounds of `tests/gemma4.rs`. A token that wins by more than twice the bound is
# also the first choice of any engine within the bound, so greedy tokens can be
# compared exactly. Q4_0 rounding is too coarse to ask for that on every step.
for name, expected, min_margin in [
        ('e2b-f32', 'e8b69662bff81206d0b9ce594b73f05f1866a06217926eaa44a6cafa5f3a2314', 0.1),
        ('e2b-q4_0', '9eb118dc3fd85677d3700094de19acff31079737f0cb39250efaaae245bce042', 0)]:
    model = root / f'{name}.gguf'
    assert hashlib.sha256(model.read_bytes()).hexdigest() == expected
    cases = []
    for length, steps in SHAPES:
        for seed in range(100):
            rng = random.Random(seed)
            ids = [rng.randrange(128) for _ in range(length)]
            case = dict(promptIds=ids, **run(model, ids, steps))
            if min(map(margin, case['steps'])) > min_margin:
                break
        else:
            raise SystemExit('every prompt has a near tie')
        print(name, length, 'seed', seed, 'margin', min(map(margin, case['steps'])),
              [s['token'] for s in case['steps']])
        cases.append(case)
    result = dict(schema=1, modelSha256=expected, cases=cases, referenceImplementation=dict(
        name='llama.cpp', commit=commit, context=CONTEXT,
        backend='CPU, Metal disabled, flash attention disabled, f32 KV'))
    (root / f'{name}.json').write_text(json.dumps(result) + '\n')
