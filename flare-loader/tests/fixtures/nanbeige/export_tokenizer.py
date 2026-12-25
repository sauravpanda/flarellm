"""Record token IDs and chat prompts from the original Nanbeige tokenizer.

Usage: python3 export_tokenizer.py /path/to/Nanbeige4.3-3B   # tokenizer.json, tokenizer.model, tokenizer_config.json
Needs tokenizers 0.22.2, sentencepiece, protobuf and jinja2 3.1.6.

vocabulary.json is the part of the vocabulary that can matter for these texts:
every piece that occurs in one of them, plus the byte and added tokens. Merging
only ever looks up substrings of the text, so the IDs equal the full
vocabulary's.
"""
import hashlib
import json
import sys
from pathlib import Path

import jinja2
import sentencepiece
import tokenizers
from sentencepiece import sentencepiece_model_pb2

assert (tokenizers.__version__, jinja2.__version__) == ('0.22.2', '3.1.6')
root, source = Path(__file__).parent, Path(sys.argv[1])
digest = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
          for name in ('tokenizer.json', 'tokenizer.model', 'tokenizer_config.json')}
assert digest['tokenizer.json'] == '1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f'
assert digest['tokenizer.model'] == 'fb41d04798b714520a9b075727b0226538b7330254299062742c50ec8374bc36'
original = tokenizers.Tokenizer.from_file(str(source / 'tokenizer.json'))
slow = sentencepiece.SentencePieceProcessor(model_file=str(source / 'tokenizer.model'))
config = json.loads((source / 'tokenizer_config.json').read_text())

SAMPLES = [
    'Hello world', "It's 2026, isn't it?  Yes!\n\n", '  leading and trailing  ', ' one leading space',
    'naïve café — 東京 123456789', 'x=1;\ty = [a, b]\r\n', '你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。',
    'Привет, мир! Ελληνικά العربية हिन्दी 한국어', '🙂👩‍👩‍👧 emoji and\u00a0nbsp', 'ＦＵＬＬ ﬁ ½ ①', 'aaaaaaaaaaaaa      bbbbb',
    'def f(x):\n    return x ** 2\n', '\u2581marker \u2581', '<0x0A> is not a byte token here', '\x00\x07\x7f',
    '<think>\nplan\n</think>\n\nanswer<|im_end|>\n', 'a<|im_end|>b <|im_end|> c', '<|im_start|><|im_start|>', '<|im_start', '<<think>>',
    '<s>x</s><unk>', ' ', '\n', '',
]


def message(role, content):
    return dict(role=role, content=content)


CONVERSATIONS = [
    [message('user', 'What is the capital of France?')],
    [message('user', 'Reply with exactly the word hello.')],
    [message('system', 'You are a concise assistant.'), message('user', 'What is 2 + 2?')],
    [message('user', '法国的首都是哪里？'), message('assistant', '<think>\nEasy.\n</think>\n\n巴黎。\n'), message('user', '谢谢！')],
    [message('user', 'Hi'), message('assistant', '  Hello!  '), message('user', ' Bye ')],
]
# transformers renders chat templates with trim_blocks and lstrip_blocks.
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(config['chat_template'])


def encode(text):
    ids = original.encode(text, add_special_tokens=False).ids
    # The model card uses the SentencePiece tokenizer. Both must agree on plain
    # text; they are known to differ when it starts with a space.
    if text and not text.startswith((' ', '\u2581')) and '<' not in text:
        assert ids == slow.encode('\u2581' + text), text
    return ids


samples = [dict(text=t, ids=encode(t), decoded=original.decode(encode(t), skip_special_tokens=False)) for t in SAMPLES]
conversations = []
for messages in CONVERSATIONS:
    prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
    conversations.append(dict(messages=messages, prompt=prompt, ids=encode(prompt)))

texts = [t for t in SAMPLES] + [c['prompt'] for c in conversations]
texts = ['\u2581' + t.replace(' ', '\u2581') for t in texts]
model = sentencepiece_model_pb2.ModelProto()
model.ParseFromString((source / 'tokenizer.model').read_bytes())
added = {t['id']: t for t in json.loads((source / 'tokenizer.json').read_text())['added_tokens']}
BYTE, NORMAL, CONTROL, USER_DEFINED = 6, 1, 3, 4  # GGUF token types
tokens = []
for index, piece in enumerate(model.pieces):
    if index in added:
        continue
    if piece.type == piece.BYTE:
        tokens.append([index, piece.piece, piece.score, BYTE])
    elif any(piece.piece in text for text in texts):
        assert piece.type == piece.NORMAL
        tokens.append([index, piece.piece, piece.score, NORMAL])
for index, token in added.items():
    # As conversion/base.py `_set_vocab_sentencepiece` types and scores them.
    tokens.append([index, token['content'], -1000.0, CONTROL if token['special'] else USER_DEFINED])

write = lambda name, value: (root / name).write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
info = dict(schema=1, repository='Nanbeige/Nanbeige4.3-3B', revision='1839e48bbb22c1991b1b7ff53122a26d981fc82d',
            sha256=digest, tokenizersVersion=tokenizers.__version__)
write('vocabulary.json', dict(info, vocabSize=166144, tokens=sorted(tokens)))
write('prompts.json', dict(info, samples=samples, conversations=conversations))
print(len(tokens), 'tokens', len(samples), 'samples')
for c in conversations:
    print(repr(c['prompt'][-60:]), len(c['ids']))
