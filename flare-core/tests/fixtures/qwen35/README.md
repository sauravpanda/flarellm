# Qwen3.5 original-tokenizer and template oracle

The modified reduced vocabulary in `qwen35-reduced.json` retains original Qwen
IDs and merge order. It is derived from Qwen/Qwen3.5-0.8B under Apache-2.0; see
`LICENSE-APACHE`. No trained weights are included.

`reference.json` is generated from the **full original tokenizer** with Hugging
Face tokenizers 0.22.2, not Flare: 99 texts, 659 token IDs. They cover NFC,
combining marks (which Qwen3.5 keeps with letters and Qwen3 does not),
contractions, Unicode numbers, whitespace, added tokens (including non-special
`<think>`/`</think>`) and six conversations. The conversations are rendered by
Jinja2 3.1.6 from the official `chat_template.jinja` with
`add_generation_prompt=true` and `enable_thinking=false`, the template's default.
The reduced tokenizer is then checked against the full one with the same library.

Source revision: `2fc06364715b967f1860aea9cf38778875588b17`.

- tokenizer.json SHA-256: `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`
- chat_template.jinja SHA-256: `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80`

Download both files from that revision into one directory, then:

```sh
python3 generate.py /path/to/tokenizer.json
```

The template implementation covers text messages without thinking. It is not a
general Jinja interpreter. Tool calls use Flare's generic format, not the
official Qwen3.5 one. EOS is `<|im_end|>`; `<|endoftext|>` also ends generation.
