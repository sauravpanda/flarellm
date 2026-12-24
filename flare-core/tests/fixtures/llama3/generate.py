"""Regenerate with Python tokenizers==0.22.2. No Flare dependency, no downloads.

Usage: python3 generate.py [/path/to/llama-3.2/tokenizer.json]

The committed tokenizer is trained here on the test texts with the Llama 3
pipeline, so it holds no Llama vocabulary. With the pinned original tokenizer as
an argument, `real-ids.json` (token IDs only) is rewritten too.
"""
import hashlib
import json
from pathlib import Path
import sys
import tokenizers
from tokenizers import Regex, models, pre_tokenizers, trainers

assert tokenizers.__version__ == '0.22.2'
REAL_SHA = '6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b'
SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
         r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIAL = ['<|begin_of_text|>', '<|end_of_text|>', '<|start_header_id|>',
           '<|end_header_id|>', '<|eot_id|>']
# Whole tokens that no merge can build: reachable only through ignore_merges.
UNMERGED = ['Ġzebra', 'QXJ', '404']
texts = [
    '', 'a\n\nb', 'a  b', ' a', 'a  ', '   ', '\n\n', '\n\nhello\n\nworld\n\n',
    'a\t\tb', 'a\r\n\r\nb', 'a \t b', 'a\u00a0\u00a0b', 'a\u2028\u2029b',
    '1', '12', '123', '1234', '1234567890', ' 123 45', 'a12b3456', '3.14159, 1e-9',
    '١٢٣٤ １２３４', 'a²³¼½ⅧⅨb', '404 4045 1404', "don't can't I'm we're they've she'll he'd",
    "DON'T I'M WE'RE", "a''b...!?--\n\n", 'a—b…c', 'café naïve', 'e\u0301 café',
    '中文 日本語 한국어', 'Привет мир', 'مرحبا بالعالم', '🙂👩\u200d💻🚀', '\x00a\x01b',
    'a zebra zebras', 'QXJ QXJ xQXJ', 'fn main() { println!("{}", x[0] >= 1); }\n',
    '<|begin_of_text|>a<|eot_id|>', '  <|eot_id|>  a\n\n<|eot_id|>\n',
    '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat is 1234 + 5?<|eot_id|>'
    '<|start_header_id|>assistant<|end_header_id|>\n\n',
]
for whitespace in [' ', '  ', '\n\n', '\r\n', '\t ', '\u2003 ']:
    for suffix in ['b', '!', '1234', '']:
        texts.append('a' + whitespace + suffix)
texts = list(dict.fromkeys(texts))


def cases(tokenizer):
    return [{'text': t, 'ids': tokenizer.encode(t, add_special_tokens=False).ids} for t in texts]


out = Path(__file__).parent
small = tokenizers.Tokenizer(models.BPE(ignore_merges=True))
small.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(SPLIT), 'isolated'),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])
small.train_from_iterator(
    [t for t in texts if '<|' not in t and 'zebra' not in t and 'QXJ' not in t and '404' not in t] * 4,
    trainers.BpeTrainer(vocab_size=400, min_frequency=8, show_progress=False,
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
doc = json.loads(small.to_str())
for token in UNMERGED:
    assert token not in doc['model']['vocab']
    doc['model']['vocab'][token] = len(doc['model']['vocab'])
first = len(doc['model']['vocab'])
doc['added_tokens'] = [
    {'id': first + i, 'content': t, 'single_word': False, 'lstrip': False,
     'rstrip': False, 'normalized': False, 'special': True} for i, t in enumerate(SPECIAL)]
text = json.dumps(doc, ensure_ascii=False, indent=1) + '\n'
small = tokenizers.Tokenizer.from_str(text)
(out / 'tokenizer.json').write_text(text)
(out / 'reference.json').write_text(json.dumps({
    'referenceImplementation': 'huggingface/tokenizers',
    'referenceVersion': tokenizers.__version__, 'addSpecialTokens': False,
    'fixtureSha256': hashlib.sha256(text.encode()).hexdigest(), 'cases': cases(small),
}, ensure_ascii=False, indent=1) + '\n')

if len(sys.argv) > 1:
    source = Path(sys.argv[1]).read_bytes()
    assert hashlib.sha256(source).hexdigest() == REAL_SHA
    real = tokenizers.Tokenizer.from_file(sys.argv[1])
    pre = json.loads(source)['pre_tokenizer']['pretokenizers']
    assert pre[0]['pattern']['Regex'] == SPLIT and pre[1]['use_regex'] is False
    assert json.loads(source)['model']['ignore_merges'] is True
    (out / 'real-ids.json').write_text(json.dumps({
        'model': 'unsloth/Llama-3.2-1B-Instruct',
        'revision': '5a8abab4a5d6f164389b1079fb721cfab8d7126c',
        'tokenizerSha256': REAL_SHA, 'referenceVersion': tokenizers.__version__,
        'addSpecialTokens': False, 'cases': cases(real),
    }, ensure_ascii=False, indent=1) + '\n')
print(len(texts), 'cases,', len(text.encode()), 'tokenizer bytes')
