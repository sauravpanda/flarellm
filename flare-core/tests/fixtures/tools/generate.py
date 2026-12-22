"""Render the tool-calling reference prompts with the official chat templates.

Reproduces `templates.json` (inputs and expected prompts) with the same Jinja
environment as Hugging Face `apply_chat_template` (trim_blocks, lstrip_blocks,
loopcontrols, `tojson` = json.dumps(ensure_ascii=False)). No `strftime_now`
is defined, so Llama uses the template's fallback date, as Flare does.

    python3 -m venv venv && venv/bin/pip install jinja2==3.1.6
    venv/bin/python generate.py > templates.json
    # or, with the two tokenizer_config.json files already downloaded:
    venv/bin/python generate.py qwen3_tokenizer_config.json llama3_tokenizer_config.json > templates.json

Templates are fetched at pinned revisions:
- Qwen/Qwen3-0.6B tokenizer_config.json @ c1899de289a04d12100db370d81485cdf75e47ca
- unsloth/Llama-3.2-1B-Instruct tokenizer_config.json @ 5a8abab4a5d6f164389b1079fb721cfab8d7126c
  (public mirror of meta-llama/Llama-3.2-1B-Instruct's template)
"""

import json
import sys
import urllib.request

import jinja2
from jinja2.ext import loopcontrols

SOURCES = {
    "qwen3": "https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json",
    "llama3": "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/raw/5a8abab4a5d6f164389b1079fb721cfab8d7126c/tokenizer_config.json",
}
EXTRA = {
    "qwen3": {"enable_thinking": False},
    "llama3": {"bos_token": "<|begin_of_text|>"},
}


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def environment():
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city (°C or °F).",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name, e.g. \"Paris\""},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}
CALC = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string"},
                "precision": {"type": "integer", "default": 2},
                "scale": {"type": "number", "default": 1.5},
            },
            "required": ["expression"],
        },
    },
}
SEARCH = {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": []}}}
TOOLS = [WEATHER, CALC]


def call(id_, name, args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


CASES = [
    ("qwen3", "qwen3_tools_system", [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What's the weather in Paris?"},
    ], TOOLS),
    ("qwen3", "qwen3_tools_no_system", [
        {"role": "user", "content": "What is 12 * 7?"},
    ], [CALC, SEARCH]),
    ("qwen3", "qwen3_parallel_calls_and_results", [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Paris and Tokyo?"},
        {"role": "assistant", "content": None, "tool_calls": [
            call("call_1", "get_weather", {"location": "Paris"}),
            call("call_2", "get_weather", {"location": "Tokyo", "unit": "celsius"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 18, \"sky\": \"clear\"}"},
        {"role": "tool", "tool_call_id": "call_2", "content": "22°C, rain"},
    ], TOOLS),
    ("qwen3", "qwen3_content_call_answer_followup", [
        {"role": "user", "content": "Compute 2+2."},
        {"role": "assistant", "content": "Let me calculate.", "tool_calls": [
            call("call_9", "calculator", {"expression": "2+2", "precision": 0}),
        ]},
        {"role": "tool", "tool_call_id": "call_9", "content": "4"},
        {"role": "assistant", "content": "2 + 2 = 4."},
        {"role": "user", "content": "And the weather in Oslo?"},
    ], TOOLS),
    ("qwen3", "qwen3_no_tools_tool_history", [
        {"role": "user", "content": "Weather in Rome?"},
        {"role": "assistant", "content": "", "tool_calls": [call("c", "get_weather", {"location": "Rome"})]},
        {"role": "tool", "tool_call_id": "c", "content": "sunny"},
    ], None),
    ("llama3", "llama3_tools_system", [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What's the weather in Paris?"},
    ], TOOLS),
    ("llama3", "llama3_tools_no_system", [
        {"role": "user", "content": "  Search for rust wasm news  "},
    ], [SEARCH]),
    ("llama3", "llama3_call_and_result", [
        {"role": "user", "content": "Weather in Tokyo in fahrenheit?"},
        {"role": "assistant", "tool_calls": [call("call_1", "get_weather", {"location": "Tokyo", "unit": "fahrenheit"})]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 72, \"note\": \"line\\nbreak\"}"},
    ], TOOLS),
]


def main():
    env = environment()
    templates = {}
    local = dict(zip(SOURCES, sys.argv[1:]))
    for key, url in SOURCES.items():
        if key in local:
            with open(local[key], encoding="utf-8") as f:
                config = json.load(f)
        else:
            with urllib.request.urlopen(url) as response:
                config = json.load(response)
        templates[key] = env.from_string(config["chat_template"])
    out = []
    for family, name, messages, tools in CASES:
        kwargs = dict(EXTRA[family])
        if tools is not None:
            kwargs["tools"] = tools
        prompt = templates[family].render(messages=messages, add_generation_prompt=True, **kwargs)
        out.append({"name": name, "template": family, "messages": messages, "tools": tools, "expected": prompt})
    json.dump({"generator": "flare-core/tests/fixtures/tools/generate.py", "cases": out}, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
