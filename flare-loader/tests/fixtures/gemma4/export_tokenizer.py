"""Token IDs and rendered prompts from the official Gemma 4 tokenizer and chat template.

Usage: uv run --with tokenizers==0.22.2 --with jinja2==3.1.6 export_tokenizer.py DIRECTORY
DIRECTORY holds tokenizer.json and chat_template.jinja of google/gemma-4-E2B-it.
"""
import hashlib
import json
import sys
from pathlib import Path

import jinja2
import tokenizers

assert (tokenizers.__version__, jinja2.__version__) == ('0.22.2', '3.1.6')
root = Path(__file__).parent
source = Path(sys.argv[1])
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(source / 'tokenizer.json') == 'ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2'
assert digest(source / 'chat_template.jinja') == '0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5'
tokenizer = tokenizers.Tokenizer.from_file(str(source / 'tokenizer.json'))
# transformers renders chat templates with trim_blocks and lstrip_blocks.
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(
    (source / 'chat_template.jinja').read_text())
samples = ['Hello world', "It's 2026, isn't it?  Yes!\n\n", '  leading and trailing  ', 'a\n\n\nb\n',
           'naïve café — 東京 123456789', 'x=1;\ty = [a, b]\r\n', '<|turn>user\nhi<turn|>', '<bos><eos><|x|>',
           "We'LL see what's 3.14159", '🙂 emoji and\u00a0nbsp', 'हिन्दी में दिलाई', '\U000f1234 \u0001 e\u0301 \u2581x',
           'def f(x):\n    return x + 1\n\n\n    # done', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', '']
conversations = [
    [('user', 'What is the capital of France?')],
    [('system', ' You are a concise assistant. '), ('user', 'What is 2 + 2?')],
    [('user', 'Hi'), ('assistant', '<|channel>thought\nplan\n<channel|> Hello! '), ('user', '\nBye\n')],
    [('user', 'a'), ('assistant', 'b'), ('assistant', 'c'), ('user', 'd'), ('system', 'e'), ('assistant', '')],
]
prompts = []
for conversation in conversations:
    messages = [dict(role=role, content=content) for role, content in conversation]
    prompt = template.render(messages=messages, add_generation_prompt=True, bos_token='<bos>')
    prompts.append(dict(messages=messages, prompt=prompt))
ids = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
result = dict(schema=1, tokenizerSha256=digest(source / 'tokenizer.json'),
              templateSha256=digest(source / 'chat_template.jinja'), tokenizersVersion=tokenizers.__version__,
              samples=[dict(text=t, ids=ids(t)) for t in samples + [p['prompt'] for p in prompts]], prompts=prompts)
(root / 'tokenizer-ids.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
for p in prompts:
    print(repr(p['prompt']))
