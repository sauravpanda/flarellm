"""Package llama.cpp output for the Q4_K_M fixtures; expectations never come from Flare.

Usage: python3 export_reference.py /path/to/pinned/llama.cpp /path/to/reference-executable
Optional real-model reference: add a directory with the pinned
Llama-3.2-1B-Instruct-Q4_K_M.gguf, Llama-3.2-1B-Instruct-Q8_0.gguf and tokenizer.json.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from dequantize import expand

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


def select(steps):
    """Keep every 384th vocabulary entry plus each step's top ten."""
    for step in steps:
        values = step['logits']
        top = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:10]
        indices = sorted(set(range(0, len(values), 384)) | set(top))
        step['logitIndices'] = indices
        step['logits'] = [values[i] for i in indices]


small = root / 'gqa.gguf'
assert digest(small) == 'a6024e78eaa8cf271a07f48c591dbe4bd8c136477a4564e797d57320e5fdd2c2'
r = run(small, [2, 4, 7])
with tempfile.TemporaryDirectory() as tmp:
    expanded = Path(tmp) / 'f32.gguf'
    expanded.write_bytes(expand(small.read_bytes()))
    exact = run(expanded, [2, 4, 7])['steps']
# llama.cpp rounds K-quant activations to 8 bits; this is what that alone costs.
rounding = max(abs(a - b) for x, y in zip(r['steps'], exact) for a, b in zip(x['logits'], y['logits']))
assert [s['token'] for s in r['steps']] == [s['token'] for s in exact]
r.update(schema=1, referenceImplementation=implementation, modelSha256=digest(small), promptIds=[2, 4, 7],
         tolerance=dict(absolute=.5, relative=0), f32Steps=exact, f32Tolerance=dict(absolute=.04, relative=.002))
(root / 'reference.json').write_text(json.dumps(r) + '\n')
print('fixture', [s['token'] for s in r['steps']], f'activation rounding {rounding:.3f}')

if len(sys.argv) > 3:
    import tokenizers
    assert tokenizers.__version__ == '0.22.2'
    directory = Path(sys.argv[3])
    tokenizer = directory / 'tokenizer.json'
    assert digest(tokenizer) == '6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b'
    original = tokenizers.Tokenizer.from_file(str(tokenizer))
    models = {
        'q4_k_m': ('Llama-3.2-1B-Instruct-Q4_K_M.gguf', '6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83'),
        'q8_0': ('Llama-3.2-1B-Instruct-Q8_0.gguf', '432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3'),
    }
    conversations = [
        [dict(role='user', content='What is the capital of France?')],
        [dict(role='user', content='Reply with exactly the word hello.')],
        [dict(role='system', content='You are a concise assistant.'), dict(role='user', content='What is 2 + 2?')],
        # Runs to the client's 16-step limit; the others stop at EOS.
        [dict(role='user', content='Explain why the sky is blue in two sentences.')],
    ]
    for kind, (name, sha256) in models.items():
        model = directory / name
        assert digest(model) == sha256
        cases = []
        for messages in conversations:
            # The Llama 3 message format, which is what ChatTemplate::Llama3 renders.
            # The official 3.2 template also inserts a dated system header.
            prompt = '<|begin_of_text|>' + ''.join(
                f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>" for m in messages
            ) + '<|start_header_id|>assistant<|end_header_id|>\n\n'
            ids = original.encode(prompt, add_special_tokens=False).ids
            steps = run(model, ids)['steps']
            print(kind, messages[-1]['content'], [s['token'] for s in steps],
                  repr(original.decode([s['token'] for s in steps], skip_special_tokens=False)))
            select(steps)
            cases.append(dict(messages=messages, prompt=prompt, promptIds=ids, steps=steps))
        result = dict(schema=1, modelSha256=sha256, modelRepository='bartowski/Llama-3.2-1B-Instruct-GGUF',
                      modelRevision='067b946cf014b7c697f3654f621d577a3e3afd1c', modelFile=name,
                      tokenizerSha256=digest(tokenizer),
                      tokenizerRevision='unsloth/Llama-3.2-1B-Instruct@5a8abab4a5d6f164389b1079fb721cfab8d7126c',
                      eosTokenId=128009, vocabSize=128256, tolerance=dict(absolute=.8, relative=.02),
                      referenceImplementation=implementation, cases=cases)
        (root / f'real-{kind}.json').write_text(json.dumps(result) + '\n')
