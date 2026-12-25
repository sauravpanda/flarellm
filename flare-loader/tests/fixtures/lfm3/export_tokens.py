"""Token IDs of the original LFM3 tokenizer for tests/lfm3.rs (IDs only, no vocabulary).

Writes tokenizer-ids.json and the prompts of the real-model test, real-prompts.json.

Usage: python3 export_tokens.py /path/to/tokenizer.json   # chat_template.jinja beside it
"""
import hashlib
import json
import sys
from pathlib import Path

import jinja2
import tokenizers

assert (tokenizers.__version__, jinja2.__version__) == ('0.22.2', '3.1.6')
path = Path(sys.argv[1])
template_path = path.with_name('chat_template.jinja')
original = tokenizers.Tokenizer.from_file(str(path))
# transformers' {% generation %} markers do not produce text.
source = template_path.read_text().replace('{%- generation -%}', '').replace('{%- endgeneration -%}', '')
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(source)


def render(*messages):
    return template.render(messages=[dict(role=r, content=c) for r, c in messages], add_generation_prompt=True,
                           enable_thinking=False, bos_token='<|startoftext|>')


def encode(text):
    return original.encode(text, add_special_tokens=False).ids


prompt = render(('user', 'What is the capital of France?'))
# Longer than the 256-token window, with the answer outside it at the end.
notes = 'The code word is maple. ' + ' '.join(f'Item {i} is on shelf {i * 7 % 40}.' for i in range(60))
prompts = [('capital', prompt),
           ('system', render(('system', 'You are a concise assistant.'), ('user', 'What is 2 + 2?'))),
           ('long', render(('user', notes + ' What is the code word?')))]
samples = [prompt, 'Hello world', "It's 2026, isn't it?  Yes!\n\n", '  leading and trailing  ',
           'naïve café — 東京 123456789', 'x=1;\ty = [a, b]\r\n', '<think></think>answer<|im_end|>',
           "We'LL see what's 3.14159", '🙂 emoji and\u00a0nbsp', 'e\u0301 is not é', '\n' * 12]
result = dict(schema=1, repository='LiquidAI/LFM3-1.7B', revision='f72dfe953f534820b0cbbbff63b003fd2d43ced5',
              tokenizerSha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              chatTemplateSha256=hashlib.sha256(template_path.read_bytes()).hexdigest(),
              tokenizersVersion=tokenizers.__version__,
              samples=[dict(text=t, ids=encode(t)) for t in samples])
Path(__file__).with_name('tokenizer-ids.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
Path(__file__).with_name('real-prompts.json').write_text(json.dumps(dict(
    schema=1, prompts=[dict(name=name, text=text, ids=encode(text)) for name, text in prompts])) + '\n')
print([(name, len(encode(text))) for name, text in prompts])
