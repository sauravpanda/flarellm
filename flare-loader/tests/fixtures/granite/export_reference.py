"""Package llama.cpp output for the Granite fixtures; expectations never come from Flare.

Usage: python3 export_reference.py /path/to/pinned/llama.cpp /path/to/reference-executable
Optional real-model reference: add /path/to/granite-4.2-3b-Q8_0.gguf /path/to/tokenizer.json
(with the pinned chat_template.jinja beside tokenizer.json).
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
implementation = dict(name='llama.cpp', commit=commit, backend='CPU, Metal disabled, flash attention disabled, f16 KV', context=256)


def run(model, ids):
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / 'ids.txt', Path(tmp) / 'logits.json'
        source.write_text(' '.join(map(str, ids)))
        subprocess.run([sys.argv[2], str(model), str(source), str(output)], check=True)
        return json.loads(output.read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


small = root / 'gqa.gguf'
assert digest(small) == '01cfa2264338daa3ecd85dd43376a62d9d40e811749d9f68d6bc608f95af3bf1'
r = run(small, [2, 4, 7])
r.update(schema=1, referenceImplementation=implementation, modelSha256=digest(small), promptIds=[2, 4, 7],
         tolerance=dict(absolute=.04, relative=.002))
(root / 'reference.json').write_text(json.dumps(r, indent=2) + '\n')
print('fixture', [s['token'] for s in r['steps']])

if len(sys.argv) > 4:
    import tokenizers, jinja2
    assert jinja2.__version__ == '3.1.6'
    assert tokenizers.__version__ == '0.22.2'
    model, tokenizer = Path(sys.argv[3]), Path(sys.argv[4])
    assert digest(model) == 'fbe986738041418e26de9e123ba740cb654931f85bf572a71bd01f9e6b85e53d'
    assert digest(tokenizer) == '883975314d58743726347caaf2c32ac89afd5ad57222cffbc4f052f2ab27b2d7'
    template_path = tokenizer.with_name('chat_template.jinja')
    assert digest(template_path) == 'f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258'
    # transformers renders chat templates with trim_blocks and lstrip_blocks.
    template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(template_path.read_text())
    original = tokenizers.Tokenizer.from_file(str(tokenizer))
    # Independent tokenizer IDs for the Flare pipeline (no model needed).
    samples = ['Hello world', "It's 2026, isn't it?  Yes!\n\n", '  leading and trailing  ',
               'naïve café — 東京 123456789', 'x=1;\ty = [a, b]\r\n', '<think></think>answer<|im_end|>',
               "We'LL see what's 3.14159", '🙂 emoji and nbsp']
    tokens = dict(schema=1, tokenizerSha256=digest(tokenizer), tokenizersVersion=tokenizers.__version__,
                  samples=[dict(text=t, ids=original.encode(t, add_special_tokens=False).ids) for t in samples])
    (root / 'tokenizer-ids.json').write_text(json.dumps(tokens, indent=2, ensure_ascii=False) + '\n')
    conversations = [
        [dict(role='user', content='What is the capital of France?')],
        [dict(role='user', content='Reply with exactly the word hello.')],
        [dict(role='system', content='You are a concise assistant.'), dict(role='user', content='What is 2 + 2?')],
    ]
    for index, messages in enumerate(conversations):
        prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
        ids = original.encode(prompt, add_special_tokens=False).ids
        r = run(model, ids)
        r.update(schema=1, modelSha256=digest(model), modelRevision='c40945d71cd90f249a56985e8155551a9188dc30',
                 modelRepository='ibm-granite/granite-4.2-3b-GGUF', modelFile=model.name,
                 tokenizerSha256=digest(tokenizer),
                 tokenizerRevision='ibm-granite/granite-4.2-3b@4e9c275e232f10211ec88644d106a1f6a1b60e06',
                 prompt=prompt, messages=messages, promptIds=ids, eosTokenId=100257,
                 tolerance=dict(absolute=.8, relative=.02), referenceImplementation=implementation)
        model.with_suffix(f'.{index}.reference.json').write_text(json.dumps(r))
        print(messages[-1]['content'], [s['token'] for s in r['steps']],
              repr(original.decode([s['token'] for s in r['steps']], skip_special_tokens=False)))
        for step in r['steps']:
            values = step['logits']
            top = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:10]
            indices = sorted(set(range(0, len(values), 384)) | set(top))
            step['logitIndices'] = indices
            step['logits'] = [values[i] for i in indices]
        r['vocabSize'] = 100352
        (root / f'real-{index}.json').write_text(json.dumps(r, indent=2) + '\n')
