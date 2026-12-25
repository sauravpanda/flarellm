# Tool calling

Flare implements OpenAI-shaped tool (function) calling in core, the browser
SDK and the server. The prompt uses the model's own tool format, and the reply
is constrained while it is decoded: a call can only name a declared tool, and
its `arguments` always match that tool's `parameters` schema. The schema
subset and the byte-level matcher are those of [constrained JSON](JSON.md).

A schema-valid call is not a correct call. The constraint fixes the shape; the
model still chooses whether to call, which tool, and the values. See the
[evaluation](#evaluation) for how often a 0.6B model gets those right.

## Browser SDK

```js
const tools = [{
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Get the current weather for a city.',
    parameters: {
      type: 'object',
      properties: {
        location: { type: 'string', minLength: 1 },
        unit: { type: 'string', enum: ['celsius', 'fahrenheit'] },
      },
      required: ['location'],
    },
  },
}];
const messages = [{ role: 'user', content: 'Is it cold in Oslo?' }];
const first = await flare.chat({ messages, tools, maxTokens: 96, temperature: 0 });
if (first.stopReason === 'tool_calls') {
  messages.push({ role: 'assistant', content: first.text, toolCalls: first.toolCalls });
  for (const call of first.toolCalls) {
    messages.push({ role: 'tool', toolCallId: call.id, content: JSON.stringify(await myTools[call.name](call.arguments)) });
  }
  const answer = await flare.chat({ messages, tools, maxTokens: 128, temperature: 0 });
  console.log(answer.text);
}
```

- `tools`: OpenAI `{ type: 'function', function: { name, description?, parameters? } }`
  or the bare function object. Names match `^[A-Za-z0-9_-]{1,64}$` and are
  unique; at most 64 tools. `parameters` must be `{ type: 'object', ... }` in
  the [supported subset](JSON.md#supported-schema-subset); a missing
  `parameters` means an empty object.
- `toolChoice`: `'auto'` (default): the model may answer in text or call
  tools. `'required'`: the reply is one or more calls. `{ name }` (or OpenAI's
  `{ type: 'function', function: { name } }`): a call of that tool. `'none'`:
  tools are left out of the prompt and nothing is constrained.
- `parallelToolCalls` (default `true`): several calls in one reply, for
  Hermes-style templates. Llama 3 tool calls are always single.
- Result: `toolCalls: [{ id, name, arguments }]` with `arguments` as a parsed
  object, and `stopReason: 'tool_calls'` when the reply ended with calls.
  `text` holds only the content before the first call. A call cut off by
  `maxTokens` is not reported, and `stopReason` is `length`.
- Messages accept `role: 'tool'` with `toolCallId` (or `tool_call_id`) and
  assistant `toolCalls` (or OpenAI `tool_calls`, whose `arguments` may be JSON
  text or an object).
- `onToken` streams the raw model text, including call markup.
- Errors: an invalid tool, choice or message, or an unsupported keyword in a
  `parameters` schema, rejects with code `GENERATE` and reason
  `INVALID_TOOLS` before prefill, and keeps the worker and model. `tools`
  cannot be combined with `jsonSchema` (`INVALID_OPTIONS`). `countTokens` with
  `tools` counts the rendered tool prompt.
- Byte-level BPE models (Qwen3, SmolLM2) need `tokenizerUrl`, as for
  `jsonSchema`: the call markers and token bytes come from that tokenizer.

Low-level bindings: `FlareEngine.apply_tool_chat(requestJson)`,
`set_tools(requestJson)` / `set_tools_with_tokenizer(tokenizer, requestJson)`
before `begin_stream*`, and `tool_reply()` after the stream, with
`requestJson = { messages, tools, toolChoice, parallelToolCalls }`.

## Server

`POST /v1/chat/completions` accepts OpenAI's `tools`, `tool_choice` and
`parallel_tool_calls`, and assistant `tool_calls` / `role: "tool"` messages:

```json
{"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
  "role": "assistant", "content": null,
  "tool_calls": [{"id": "call_6c1f…", "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"location\":\"Oslo\"}"}}]}}]}
```

- Invalid tools, choices or tool messages, unsupported parameter schemas, and
  `tools` combined with `response_format: json_schema`, return 400 before
  inference. A vocabulary that cannot continue the call returns 422.
- `finish_reason` is `tool_calls`, `stop` (text answer) or `length`.
- With `stream: true`, the server still buffers SSE events until generation
  ends ([#519](../../issues/519)); a tool reply is sent as one content delta (if
  any) and one delta with all complete `tool_calls` (each with `index`), then
  the finish chunk.
- Call ids are deterministic hashes of the reply (`call_<16 hex>`).

## Native

```rust
use flare_core::tools::{self, RenderOptions, ToolChoice};
let tools = tools::parse_tools(&OrderedJson::parse(tools_json)?)?;
let messages = tools::parse_messages(&OrderedJson::parse(messages_json)?)?;
let prepared = tools::prepare(template, &messages, &tools, &ToolChoice::Auto, true, &RenderOptions::default())?;
let markers = tools::marker_tokens(prepared.style, |m| single_token_id(m));
gen.set_json_constraint(Some(JsonConstraint::for_tools(
    Arc::new(prepared.grammar.expect("tools given")), vocab, markers, eos)?));
gen.generate(&tokenizer.encode(&prepared.prompt)?, 96, eos_id, rng, |_, _| true);
let reply = tools::parse_reply(prepared.style, &String::from_utf8_lossy(gen.json_constraint().unwrap().output()));
```

`OrderedJson` keeps object keys in source order, so tool schemas render as
given (the official templates use Python's `json.dumps`, which keeps order).

## Templates

| Chat template | Prompt | Reply grammar |
|---|---|---|
| Qwen3 | Official template (`# Tools`, `<tools>` JSON lines, `<tool_call>` history, consecutive `role: tool` results merged into one `<tool_response>` user turn), `enable_thinking=false` | `<tool_call>\n{"name": …, "arguments": {…}}\n</tool_call>`, optionally repeated after `\n` |
| Llama 3.x | Official 3.1/3.2 template with `tools_in_user_message=true`: tools as `tojson(indent=4)` in the first user turn, `ipython` result turns, `Environment: ipython` | `{"name": …, "parameters": {…}}`, a single call |
| Others (ChatML, Granite, Phi3, Gemma, Alpaca, Raw) | Generic: Qwen-style tool instructions appended to the system turn, Hermes `<tool_call>` history, `<tool_response>` user turns, then the model's own text template | as Qwen3 |

- `flare-core/tests/fixtures/tools/templates.json` pins 8 conversations rendered by
  the official Jinja templates (Qwen/Qwen3-0.6B, and Llama-3.2-1B-Instruct
  via the public `unsloth` mirror, at pinned revisions) with Hugging Face's
  environment. `generate.py` reproduces them. Flare's output matches them
  byte for byte.
- Arguments in history are re-serialized as Python `json.dumps` would,
  whether they arrive as text or as objects. The official Qwen3 template
  inserts text arguments verbatim; normalizing keeps the history in the format
  the model itself generates.
- Llama 3's template puts today's date in the system turn when the renderer
  has `strftime_now`; Flare uses the template's fallback, `26 Jul 2024`, so
  prompts are reproducible (`RenderOptions::date_string`). Llama 3 tool
  results are JSON-quoted, as the official template does for string content.
- Only Qwen3 is validated end to end ([evaluation](#evaluation)). Llama 3.x
  and the generic format are tested for rendering and grammar only.

## How the constraint works

`JsonConstraint::for_tools` wraps the [JSON matcher](JSON.md) in a byte-level
grammar for the call envelope, so every sampling path of the JSON constraint
(greedy probing, full masks, streaming, the batch generator) works unchanged.

- `required` / named: the output must start with the call head, for example
  `<tool_call>\n{"name": "`. Names are a trie over the declared (or the one
  named) tools; the arguments are matched against the selected tool's schema;
  then the tail (`}\n</tool_call>`). End-of-sequence is allowed only between
  complete calls.
- `auto`, Hermes: free text is allowed until the generated bytes contain
  `<tool_call>` (as Qwen's single marker token or spelled out across tokens);
  from there the call is constrained exactly as above. Text after calls is
  not allowed.
- `auto`, Llama 3: a reply whose first non-whitespace byte is `{` is a call;
  anything else is a free text answer.
- Special marker tokens (Qwen's `<tool_call>` and `</tool_call>` ids) are
  matched by their text; every other special token stays excluded inside
  calls.
- Call envelopes use the canonical spacing of the official templates. The
  arguments object allows any JSON whitespace (bounded, as in JSON.md).
- `parse_reply` reads exactly one JSON value after each opener, so marker
  text inside a string argument cannot cut a call short.

## Evaluation

Official Qwen3-0.6B Q8_0 GGUF (SHA-256 `9465e63a…bb031`) with its original
tokenizer, native CPU, greedy decoding, `maxTokens` 96, Apple M1 Max with
other jobs running (load average ~30). 20 cases in
[`evaluations/tools/cases.json`](evaluations/tools/cases.json): 16 requests
that need one of five tools (weather, calculator, web search, time zone,
currency) and 4 that need none, all five tools offered every time. Per-case
outputs: [`results-qwen3-0.6b-q8_0.json`](evaluations/tools/results-qwen3-0.6b-q8_0.json).

```bash
QWEN3_GGUF=Qwen3-0.6B-Q8_0.gguf QWEN3_TOKENIZER=tokenizer.json TOOL_EVAL_OUT=results.json \
  cargo test -p flarellm-server --release --test qwen3_tools -- --ignored --nocapture
```

| Mode | Tool cases with a call | Schema-valid calls | Correct tool (first call) | Correct arguments | No-tool cases answered in text |
|---|---|---|---|---|---|
| `auto`, constrained (default) | 16/16 | 16/16 | 16/16 | 11/16 | 4/4 |
| `auto`, unconstrained (same prompt, parsed afterwards) | 16/16 | 16/16 | 16/16 | 11/16 | 4/4 |
| `required`, constrained | 16/16 | 16/16 | 16/16 | 11/16 | n/a |

What this shows, and what it does not:

- **The constraint changed no token on this set.** All three modes produced
  byte-identical replies: with greedy decoding, Qwen3-0.6B's own top choice
  was already a well-formed, schema-valid call (or a plain answer) in every
  case. These 20 cases are too easy to show a validity gain; they show that
  the constraint does not hurt, that `auto` still answers chit-chat in text
  (4/4), and that the official prompt format is right. The guarantee matters
  where free decoding can fail (sampling, longer or nested schemas, enums user paraphrases, smaller or quantized models): see the harder set below.
- **Valid is not correct.** 5 of 16 calls had wrong or missing arguments:
  the requested unit was dropped twice (`fahrenheit`, `celsius`; `unit` is
  optional), `(17 + 25) / 6` lost its parentheses, `max_results: 3` was not
  extracted (`"3 articles about WebGPU…"` went into the query), and London's
  time zone came back as `Europe/Paris`. The unscored Berlin case also used
  `Europe/Paris`. Validate arguments in the application before acting.
- Output speed including prefill of the tool prompt (five tool schemas) was 4.1–4.6
  tokens/s on the loaded machine; it is not a benchmark.
- Only Qwen3-0.6B Q8_0 is measured. Llama 3.x tool calling is tested
  for rendering and grammar only, not quality.

### Harder set, with sampling

12 requests with nested objects, arrays and paraphrased enum values
([`hard-cases.json`](evaluations/tools/hard-cases.json)), 10 seeds, two sampling
settings, `auto`, with and without the constraint on the same prompts and random
numbers ([outputs](evaluations/tools/results-hard-qwen3-0.6b-q8_0.json)):

| | Constrained | Unconstrained |
|---|---|---|
| Schema-valid, of attempted calls | 220/220 | 203/220 |
| Every scored argument correct, of all replies | 57/240 | 54/240 |

The constraint removed malformed and schema-breaking calls and never broke a valid
one. It did not make the arguments more accurate. Details and statistics:
[experiment 10](docs/experiments.md#10-harder-tool-calls).

```bash
QWEN3_GGUF=Qwen3-0.6B-Q8_0.gguf QWEN3_TOKENIZER=tokenizer.json TOOL_EVAL_OUT=results.json \
  cargo test -p flarellm-server --release --test qwen3_tool_sampling -- --ignored --nocapture
```

## Tests

- `flare-core/src/tools/tests.rs`: byte-for-byte template fixtures, plain
  Qwen3/Llama 3 rendering unchanged without tools, generic rendering,
  Python `json.dumps` formatting, tool/choice parsing and rejection,
  schema validation before inference, reply parsing (including marker text
  inside arguments and truncated calls), the `auto` text → call switch byte
  by byte and via marker tokens, `required`/named/parallel, Llama 3 `auto`,
  mask = per-token checks, and random walks over allowed tokens that always
  produce schema-valid calls.
- `flare-server`: request/response shapes (`tool_calls`, `content: null`,
  streaming deltas), 400s before inference, native template selection.
- `flare-web/tests/worker.test.mjs`, `sdk.test.mjs`: tool transport, message
  field mapping, parsed calls, budget exhaustion, `none`, recoverable
  `INVALID_TOOLS`.
- `flare-server/tests/qwen3_tools.rs` (opt-in): the evaluation above.
