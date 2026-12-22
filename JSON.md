# Constrained JSON generation

Flare can constrain generation to **one JSON value that matches a schema**.
Before every sampling step it masks each token whose bytes cannot continue a
valid document, and it allows end-of-sequence only once the value is complete.
The same constraint (`flare_core::json_constraint`) drives native generation,
the browser SDK and the server.

Valid JSON is not the same as a correct answer. The constraint fixes the shape
of the output, not whether the extracted values are true.

## Browser SDK

```js
const result = await flare.chat({
  messages: [
    { role: 'system', content: 'Extract the action items as JSON. Use null when the text does not say.' },
    { role: 'user', content: '<text>\nAna will send the contract by Friday.\n</text>' },
  ],
  maxTokens: 320,
  temperature: 0,
  jsonSchema: {
    type: 'object',
    properties: {
      items: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            task: { type: 'string', minLength: 1 },
            owner: { type: ['string', 'null'] },
            due: { type: ['string', 'null'] },
          },
          required: ['task', 'owner', 'due'],
        },
      },
    },
    required: ['items'],
  },
});
if (result.jsonComplete) console.log(result.json.items);
else console.log('Cut off at maxTokens:', result.text);
```

- `jsonComplete: true` means `text` is one complete value that satisfies the
  schema, and `json` holds it parsed. `stopReason` is `eos`. Streaming
  `onToken` chunks are the same bytes.
- `jsonComplete: false` means the token budget ran out first (`stopReason:
  'length'`). `json` is not set; truncated output is never reported as valid.
- `cancel()` / `AbortSignal` reject with `ABORTED`, as for any generation.
- An unsupported or impossible schema rejects with code `GENERATE` and reason
  `INVALID_SCHEMA`, before prefill. If no token in the vocabulary can continue
  the value, the request rejects with reason `UNSATISFIABLE`. Like every SDK
  error, both restart the worker, so the next request reloads the model.
- With `tokenizerUrl` (required for byte-level BPE models such as Qwen3 and
  SmolLM2) the token bytes come from that tokenizer. Otherwise they come from the
  GGUF vocabulary. Special and control tokens are never allowed inside JSON.

Low-level bindings: `FlareEngine.set_json_schema(schema)`,
`set_json_schema_with_tokenizer(tokenizer, schema)`, `clear_json_schema()`,
and the `json_complete` / `json_error` getters. They apply to the streaming
API (`begin_stream*` + `next_token*`), and `reset()` clears them.

## Server

`POST /v1/chat/completions` accepts the OpenAI form:

```json
{"messages": [...], "response_format": {"type": "json_schema",
  "json_schema": {"name": "items", "schema": {"type": "object", ...}}}}
```

Unsupported schemas and `{"type": "json_object"}` return 400 before inference.
`finish_reason` is `stop` for a complete value and `length` when the budget ran
out first. A vocabulary that cannot continue the value returns 422.

## Native

```rust
let schema = Arc::new(JsonSchema::parse(schema_json)?);
let vocab = Arc::new(TokenBytes::new(tokenizer.token_bytes_table(config.vocab_size)));
let mut gen = Generator::new(&mut model, params);
gen.set_json_constraint(Some(JsonConstraint::new(schema, vocab, eos_ids)?));
let tokens = gen.generate(&prompt, 320, eos, rng, |_, _| true);
assert!(gen.constraint_error().is_none());
let done = gen.json_constraint().is_some_and(|c| c.is_complete());
```

`generate` stops as soon as the value closes. `try_step` returns constraint
errors; `step` records them in `constraint_error()`.

## Supported schema subset

| Keyword | Notes |
|---|---|
| `type` | `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, or a list of these (e.g. `["string", "null"]`) |
| `properties` | At most 64 per object. Only declared properties are generated, in any order, each at most once |
| `required` | Must name declared properties |
| `additionalProperties` | Only `false`, which is also the behaviour when it is absent |
| `items`, `minItems`, `maxItems` | `items` is one schema (no tuples). Arrays need `items` unless `maxItems` is 0 |
| `minLength`, `maxLength` | Counted in Unicode scalar values |
| `enum`, `const` | At most 64 values of any JSON type, matched in compact canonical JSON (`serde_json` serialization) |
| `title`, `description`, `$schema`, `$comment`, `default`, `examples` | Ignored annotations |

Every other keyword (`$ref`, `anyOf`, `oneOf`, `allOf`, `pattern`, `format`,
`minimum`, `maximum`, `patternProperties`, …) is **rejected**, never silently
ignored. A schema needs a `type`, `enum` or `const`; `{}` (any value) is not
supported. Empty `enum`, `minItems > maxItems`, `minLength > maxLength` and
enum values that contradict `type` are rejected as unsatisfiable. Nesting is
limited to 32 levels.

## Output grammar

- Standard JSON (RFC 8259). At most 24 consecutive whitespace bytes between
  tokens, so whitespace cannot loop forever.
- Strings: escapes `\" \\ \/ \b \f \n \r \t \uXXXX`. Raw control characters
  and `\u` escapes of UTF-16 surrogates (`\uD800`–`\uDFFF`) are rejected, so
  characters outside the BMP are written as UTF-8. UTF-8 is validated byte by
  byte, including sequences split across tokens.
- Numbers: up to 16 digits in the integer part and in the fraction, and two
  exponent digits. `integer` allows no fraction or exponent. No leading zeros.
- Every state the matcher accepts can still be completed for any vocabulary
  that contains single-byte tokens for the JSON punctuation and ASCII
  characters, which byte-level BPE and SentencePiece byte-fallback vocabularies do.

## Sampling paths

| Path | Behaviour |
|---|---|
| Greedy (`temperature: 0`) | Checks candidates from the highest logit down and takes the first valid one. This equals masking then argmax. After 64 rejections it computes the full mask |
| Sampled (`temperature > 0`) | Repetition penalty and temperature, then the full mask, then top-p / min-p / top-k as usual |
| Streaming (SDK, `next_token*`) | Same selection as above, applied per token |
| Batch (`Generator::generate`) | Same as `step`. It stops after the token that closes the value |
| N-gram and self-speculative decoding | Disabled while a constraint is set |
| Fused greedy argmax (`forward_greedy`) | Not used while a constraint is set; full logits are computed |

## Overhead

Native, Apple M1 Max, Qwen3-0.6B vocabulary (151,936 ids), release build,
`cargo run -p flarellm-server --example json_extract --release -- --model … --tokenizer …`,
with other jobs running on the machine (load average ~33):

| Measurement | Time |
|---|---|
| Build the token table (once per tokenizer) | 31 ms |
| Full mask at the start of a document (355 tokens allowed) | 1.7 ms |
| Full mask inside a string (147,116 tokens allowed) | 0.65 ms |
| Qwen3 decode step for comparison | 85–200 ms |

Greedy decoding usually checks only a few candidates, so the overhead is below
1% of a decode step. The same example prints constrained extraction and
classification outputs from Qwen3-0.6B.

Tool calling ([TOOLS.md](TOOLS.md)) uses the same matcher for each tool's
arguments, inside a grammar for the call envelope.

The browser text assistant uses this API for **Extract action items**; see its
[evaluation](examples/text-assistant/README.md#results).

## Tests

- `flare-core/src/json_constraint.rs`: schema subset and rejection, valid and
  invalid documents, mask equals per-token validation at every step, greedy
  equals masked argmax, adversarial random generation always parses and
  satisfies the schema, EOS only at completion, truncation is never complete,
  UTF-8 split across tokens, `maxLength` in characters, special tokens,
  unsatisfiable vocabularies, bounded whitespace.
- `flare-core/src/generate.rs`: greedy and sampled `Generator` runs stop with
  schema-valid output.
- `flare-web/tests/worker.test.mjs`, `sdk.test.mjs`: schema transport, parsed
  results, budget exhaustion, `INVALID_SCHEMA` and `UNSATISFIABLE`.
- `flare-server`: schema validation and `json_object` rejection before inference.
