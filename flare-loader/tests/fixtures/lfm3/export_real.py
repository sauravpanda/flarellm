"""Greedy llama.cpp reference of a real LFM3 GGUF for the opt-in test real_lfm3_reference.

Usage: python3 export_real.py REFERENCE_CLIENT MODEL.gguf OUTPUT.json
Prompts come from real-prompts.json (IDs of the original tokenizer).
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

client, model, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
digest = hashlib.sha256()
with model.open('rb') as f:
    while block := f.read(1 << 22):
        digest.update(block)
cases = []
for prompt in json.loads(Path(__file__).with_name('real-prompts.json').read_text())['prompts']:
    ids = prompt['ids']
    with tempfile.TemporaryDirectory() as tmp:
        source, result = Path(tmp) / 'ids.txt', Path(tmp) / 'logits.json'
        source.write_text(' '.join(map(str, ids)))
        subprocess.run([client, str(model), str(source), str(result), '16', '1024', '1024', 'f16'], check=True)
        steps = json.loads(result.read_text())['steps']
    for step in steps:
        values = step.pop('logits')
        top = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:10]
        # Every 512th entry plus the top ten keeps the file small.
        step['indices'] = sorted(set(range(0, len(values), 512)) | set(top))
        step['logits'] = [float(f'{values[i]:.6g}') for i in step['indices']]
    cases.append(dict(name=prompt['name'], prompt=ids, steps=steps))
    print(prompt['name'], len(ids), [s['token'] for s in steps])
output.write_text(json.dumps(dict(
    schema=1, modelFile=model.name, modelSha256=digest.hexdigest(),
    referenceImplementation=dict(name='llama.cpp', commit='b8cf501a3b19f7c474770e1af8dc87d58af4f9de',
                                 backend='CPU, flash attention disabled, f16 KV'), cases=cases)) + '\n')
