"""Package llama.cpp output for the Qwen3.5 fixture; expectations never come from Flare.

Usage: python3 export_reference.py /path/to/pinned/llama.cpp /path/to/reference-executable
Optional real-model reference: add /path/to/model.gguf /path/to/tokenizer.json, with
the official chat_template.jinja beside tokenizer.json. It is written next to the model
as model.reference.json and is not committed.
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


def run(model, ids=prompt):
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / 'ids.txt', Path(tmp) / 'logits.json'
        source.write_text(' '.join(map(str, ids)))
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

if len(sys.argv) > 4:
    import jinja2
    import tokenizers
    assert jinja2.__version__ == '3.1.6' and tokenizers.__version__ == '0.22.2'
    model, tokenizer = Path(sys.argv[3]), Path(sys.argv[4])
    template = tokenizer.with_name('chat_template.jinja')
    assert digest(tokenizer) == '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
    assert digest(template) == '273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80'
    template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(template.read_text())
    original = tokenizers.Tokenizer.from_file(str(tokenizer))
    runs = []
    for question in ['What is the capital of France?', 'Reply with exactly the word hello.', 'What is 2 + 2?']:
        text = template.render(messages=[dict(role='user', content=question)], add_generation_prompt=True)
        ids = original.encode(text, add_special_tokens=False).ids
        result = run(model, ids)
        print(question, repr(original.decode([s['token'] for s in result['steps']])))
        for step in result['steps']:
            values = step['logits']
            top = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:10]
            step['logitIndices'] = sorted({*range(0, len(values), 384), *top})
            step['logits'] = [values[i] for i in step['logitIndices']]
        runs.append(dict(prompt=text, promptIds=ids, steps=result['steps']))
    out = model.with_suffix('.reference.json')
    out.write_text(json.dumps(dict(
        schema=1, referenceImplementation=reference['referenceImplementation'], modelFile=model.name,
        modelSha256=digest(model), tolerance=dict(absolute=.8, relative=.02), runs=runs)) + '\n')
    print('wrote', out)
