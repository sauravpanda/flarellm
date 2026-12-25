#!/usr/bin/env python3
"""Recompute every statistic in docs/experiments.md from the committed samples.

Usage: python3 benchmarks/experiment_stats.py
Standard library only; reads JSON files and runs no benchmark.
"""
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent.parent
# Two-sided 95% critical values of Student's t, by degrees of freedom.
T95 = {2: 4.303, 3: 3.182, 4: 2.776, 9: 2.262}


def load(path):
    return json.loads((ROOT / path).read_text())


def ratio_summary(ratios):
    """Geometric mean of per-round ratios with a 95% confidence interval."""
    logs = [math.log(r) for r in ratios]
    half = T95[len(logs) - 1] * stdev(logs) / math.sqrt(len(logs))
    centre = mean(logs)
    return math.exp(centre), math.exp(centre - half), math.exp(centre + half)


def show_ratio(label, ratios):
    centre, low, high = ratio_summary(ratios)
    rounds = ", ".join(f"{r:.2f}" for r in ratios)
    verdict = "no clear difference" if low <= 1 <= high else "clear difference"
    print(f"{label:<34} {centre:5.2f}x  95% CI {low:.2f}-{high:.2f}  rounds [{rounds}]  {verdict}")


def wilson(passed, total, z=1.96):
    """95% Wilson score interval for a pass rate."""
    p = passed / total
    scale = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / scale
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return centre - half, min(1.0, centre + half)


def speeds(runs, key):
    """{(key(run), test): {round: median tok/s}}, plus every raw sample."""
    medians, samples = {}, {}
    for run in runs:
        for result in run["results"]:
            tokens = result["n_prompt"] or result["n_gen"]
            slot = (key(run), result["test"])
            rates = [tokens * 1000 / ms for ms in result["runs_ms"]]
            medians.setdefault(slot, {})[run["round"]] = median(rates)
            samples.setdefault(slot, []).extend(rates)
    return medians, samples


def paired(medians, new, old, test):
    a, b = medians[(new, test)], medians[(old, test)]
    assert a.keys() == b.keys(), (test, a.keys(), b.keys())
    return [a[r] / b[r] for r in sorted(a)]


print("1. Q4_K_M prompt processing, after / before")
runs = load("benchmarks/native/2026-12-24-apple-m1-max-q4km-prefill.json")["runs"]
medians, samples = speeds(runs, lambda r: (r["quant"], r["build"]))
for quant in ("Q4_K_M", "Q8_0"):
    for test in ("pp8", "pp128", "pp512", "tg32"):
        new, old = (quant, "after"), (quant, "before")
        show_ratio(f"  {quant} {test}", paired(medians, new, old, test))
        a, b = samples[(new, test)], samples[(old, test)]
        print(f"      before {min(b):.0f}-{max(b):.0f} tok/s, after {min(a):.0f}-{max(a):.0f} tok/s"
              f" ({len(b)}+{len(a)} samples, overlap: {'yes' if min(a) <= max(b) else 'no'})")

print("\n2. Llama-3.2-1B before that fix, Q4_K_M / Q8_0")
runs = load("benchmarks/native/2026-12-23-apple-m1-max-llama32-q4km.json")["runs"]
medians, _ = speeds(runs, lambda r: r["results"][0]["weight_type"])
for test in ("pp128", "pp512", "tg64"):
    show_ratio(f"  {test}", paired(medians, "Q4K", "Q8_0", test))

print("\n3. Blocked prefill, after / before (rounded per-round ratios from BENCHMARKS.md)")
for label, ratios in {
    "SmolLM2-135M pp128": [2.6, 2.6, 2.0], "SmolLM2-135M pp512": [6.7, 5.8, 4.9],
    "SmolLM2-135M pp2048": [9.1, 11.4, 12.8], "Qwen3-0.6B pp128": [3.7, 3.3, 3.6],
    "Qwen3-0.6B pp512": [4.5, 4.4, 4.3], "Qwen3-0.6B pp2048": [13.9, 16.3, 18.0],
}.items():
    show_ratio(f"  {label}", ratios)

print("\n4. Suspected slowdown, SmolLM2 sustained decode / April build")
data = load("benchmarks/regression/2026-12-19-smollm2-apr-vs-oct.json")
rounds = {}
for run in data["multi_thread_rounds"]:
    rounds.setdefault(run["commit"], {})[run["round"]] = run["sustained_512"]
april = rounds["d409693"]
for commit, values in rounds.items():
    if commit != "d409693":
        show_ratio(f"  {commit[:12]}", [values[r] / april[r] for r in sorted(april)])
single = {r["commit"]: r["instructions_retired"] for r in data["single_thread"]["runs"]}
for commit, count in single.items():
    print(f"  {commit[:12]:<14} {count / 1e9:.1f} billion instructions"
          f" ({100 * (count / single['d409693'] - 1):+.1f}% vs April)")

print("\n5. Follow-up messages, first token without reuse / with reuse")
data = load("benchmarks/browser/2026-12-25-apple-m1-max-reuse-ttft.json")
for case in data["cases"]:
    rounds = case["rounds"]
    prompt = median(r["prompt_tokens"] for r in rounds)
    for clock in ("cpu_ms", "wall_ms"):
        show_ratio(f"  {prompt:.0f}-token prompt, {clock}", [r["full"][clock] / r["reuse"][clock] for r in rounds])
        print(f"      median {median(r['full'][clock] for r in rounds):.0f} ms without,"
              f" {median(r['reuse'][clock] for r in rounds):.0f} ms with")
    same = sum(r["full"]["tokens"] == r["reuse"]["tokens"] for r in rounds)
    print(f"      reused {rounds[0]['reuse']['reused']} tokens; same reply in {same}/{len(rounds)} rounds")

print("\n8. Qwen3-0.6B in the WASM engine, Q4_K_M speed / Q8_0 speed")
data = load("benchmarks/browser/2026-12-25-apple-m1-max-qwen3-wasm-q4km.json")
for step in ("prefill", "decode"):
    for clock in ("cpu_ms", "wall_ms"):
        show_ratio(f"  {step}, {clock}", [r["a"][step][clock] / r["b"][step][clock] for r in data["rounds"]])
for name in ("a", "b"):
    print(f"  {data[name]['file']}: {data[name]['wasm_heap_bytes'] / 2**30:.2f} GiB WASM memory")

for title, name in (
    ("9a. New Q6_K WASM kernels, Q4_K_M new speed / old speed", "q6k-kernel"),
    ("9b. Then a new Q4_K WASM kernel, Q4_K_M new speed / old speed", "q4k-kernel"),
    ("9c. With both, Q4_K_M speed / Q8_0 speed", "q4km-after"),
):
    print(f"\n{title}")
    data = load(f"benchmarks/browser/2026-12-25-apple-m1-max-qwen3-wasm-{name}.json")
    for step in ("prefill", "decode"):
        for clock in ("cpu_ms", "wall_ms"):
            show_ratio(f"  {step}, {clock}", [r["a"][step][clock] / r["b"][step][clock] for r in data["rounds"]])

print("\n10. Harder tool calls, with / without the format rules")
rows = load("evaluations/tools/results-hard-qwen3-0.6b-q8_0.json")
for setting in ("recommended", "plain", "both"):
    chosen = [r for r in rows if setting in ("both", r["setting"])]
    for rules in (True, False):
        side = [r for r in chosen if r["constrained"] == rules]
        attempted = [r for r in side if "<tool_call>" in r["text"]]
        for label, passed, total in (
            ("usable, of attempted", sum(r["valid"] for r in attempted), len(attempted)),
            ("all details right", sum(r["correct"] for r in side), len(side)),
        ):
            low, high = wilson(passed, total)
            print(f"  {setting}, {'rules' if rules else 'free'}: {label} {passed}/{total}"
                  f"  95% CI {100 * low:.0f}-{100 * high:.0f}%")
pairs = {}
for r in rows:
    pairs.setdefault((r["id"], r["setting"], r["seed"]), {})[r["constrained"]] = r["valid"]
helped = [key for key, valid in pairs.items() if valid[True] and not valid[False]]
hurt = [key for key, valid in pairs.items() if valid[False] and not valid[True]]
requests = len({key[0] for key in helped})
print(f"  usable only with rules: {len(helped)} pairs, {requests} requests; only without: {len(hurt)}")
if not hurt:
    print(f"  two-sided sign test by request: p = {2 * 0.5 ** requests:.3f}")

print("\n11. WebGPU in Chromium, 128-token prompt and 32 generated tokens")
rounds = load("benchmarks/browser/2026-12-25-apple-m1-max-qwen3-webgpu.json")["rounds"]
for title, new, old in (
    ("Qwen3-0.6B, GPU / CPU", "qwen3_gpu", "qwen3_cpu"),
    ("SmolLM2-135M on GPU, new / old", "smollm2_gpu_after", "smollm2_gpu_before"),
):
    print(f"  {title}")
    show_ratio("    first token speed", [r[old]["ttft_ms"] / r[new]["ttft_ms"] for r in rounds])
    show_ratio("    generation speed", [r[new]["decode_tok_s"] / r[old]["decode_tok_s"] for r in rounds])
    for name in (new, old):
        print(f"    {name}: median {median(r[name]['ttft_ms'] for r in rounds):.0f} ms,"
              f" {median(r[name]['decode_tok_s'] for r in rounds):.1f} tok/s")

print("\n12. SmolLM2-135M in Chromium, 128-token prompt")
rounds = load("benchmarks/browser/2026-12-25-apple-m1-max-smollm2-gpu-cpu.json")["rounds"]
for title, new, old, key in (
    ("first token speed, GPU / CPU", "gpu_32", "cpu_32", "ttft_ms"),
    ("generation speed, GPU / CPU", "gpu_32", "cpu_32", "decode_tok_s"),
    ("whole 32-token reply, GPU / CPU", "gpu_32", "cpu_32", "total_ms"),
    ("first token, 2 tokens, new / old", "gpu_2", "gpu_2_before", "ttft_ms"),
    ("first token, 2 / 32 tokens", "gpu_2", "gpu_32", "ttft_ms"),
):
    pairs = [(median(r[new][key]), median(r[old][key])) for r in rounds]
    show_ratio(title, [a / b if key == "decode_tok_s" else b / a for a, b in pairs])

print("\n13. Qwen3-0.6B in Chromium, 4-bit against 8-bit")
rounds = load("benchmarks/browser/2026-12-25-apple-m1-max-qwen3-chromium-q4km.json")["rounds"]
for new, old in (("q4_cpu", "q8_cpu"), ("q4_gpu", "q8_gpu"), ("q4_gpu", "q4_cpu")):
    for title, key in (("first token", "ttft_ms"), ("generation", "decode_tok_s"), ("whole reply", "total_ms")):
        pairs = [(r[new][key], r[old][key]) for r in rounds]
        show_ratio(f"{title}, {new} / {old}", [a / b if key == "decode_tok_s" else b / a for a, b in pairs])
for name in ("q8_cpu", "q4_cpu", "q8_gpu", "q4_gpu"):
    heap, tree = (median(r[name][k] for r in rounds) / 2**30
                  for k in ("wasm_heap_bytes", "process_tree_peak_over_idle_bytes"))
    print(f"{name}: WASM heap {heap:.2f} GiB, browser peak over idle {tree:.2f} GiB")

print("\n14. First token in Chromium by prompt length, GPU / CPU")
rounds = load("benchmarks/browser/2026-12-25-apple-m1-max-chromium-prompt-lengths.json")["rounds"]
for model in ("qwen3", "smollm2"):
    for length in ("16", "64", "256"):
        cpu, gpu = ([r[f"{model}_{b}"][length] for r in rounds] for b in ("cpu", "gpu"))
        show_ratio(f"{model}, {length} tokens", [c / g for c, g in zip(cpu, gpu)])
        print(f"      median {median(cpu):.0f} ms on the CPU, {median(gpu):.0f} ms on the GPU")

print("\n15. Follow-up messages in Chromium, first token without reuse / with reuse")
data = load("benchmarks/browser/2026-12-25-apple-m1-max-qwen3-chromium-reuse.json")
for backend, cases in data["results"].items():
    for case in cases:
        rounds = case["rounds"]
        show_ratio(f"{backend}, {case['history_turns']} earlier exchanges",
                   [r["full"]["ttft_ms"] / r["reuse"]["ttft_ms"] for r in rounds])
        same = sum(r["full"]["tokens"] == r["reuse"]["tokens"] for r in rounds)
        print(f"      {rounds[0]['full']['prompt_tokens']} tokens, {rounds[0]['reuse']['reused']} reused; median"
              f" {median(r['full']['ttft_ms'] for r in rounds):.0f} ms without,"
              f" {median(r['reuse']['ttft_ms'] for r in rounds):.0f} ms with; same reply {same}/{len(rounds)}")

print("\n16. One-token kernels on the GPU in Chromium, 128-token prompt and 32-token reply")
data = load("benchmarks/browser/2026-12-25-apple-m1-max-gpu-one-token-kernels.json")
rounds = data["rounds"]
for new, old in (
    ("smollm2_gpu_after", "smollm2_gpu_before"), ("qwen3_q8_gpu_after", "qwen3_q8_gpu_before"),
    ("qwen3_q4_gpu_after", "qwen3_q4_gpu_before"), ("qwen3_q4_gpu_after", "qwen3_q8_gpu_after"),
    ("smollm2_gpu_after", "smollm2_cpu"),
):
    print(f"  {new} / {old}")
    for title, key in (("first token", "ttft_ms"), ("generation", "decode_tok_s"), ("whole reply", "total_ms")):
        pairs = [(median(r[new][key]), median(r[old][key])) for r in rounds]
        show_ratio(f"    {title}", [a / b if key == "decode_tok_s" else b / a for a, b in pairs])
        print(f"      median {median(b for _, b in pairs):.1f} -> {median(a for a, _ in pairs):.1f}")
for model in ("smollm2", "qwen3_q8", "qwen3_q4"):
    print(f"  {model} first token, median ms:", ", ".join(
        f"{case} {median(ms['before']):.0f} -> {median(ms['after']):.0f}"
        for case, ms in data["first_token_delay"][model].items()))

print("\n17. Reusing bind groups between tokens in Chromium, 32-token replies")
comparisons = load("benchmarks/browser/2026-12-25-apple-m1-max-gpu-bind-group-reuse.json")["comparisons"]
for model, new, old in (
    ("smollm2", "after", "before"), ("qwen3_q8", "after", "before"), ("qwen3_q4", "after", "before"),
    ("smollm2", "after", "cpu"),
):
    print(f"  {model}, {new} / {old}")
    for title, key in (("first token", "ttft_ms"), ("generation", "decode_tok_s"), ("whole reply", "total_ms")):
        pairs = [(median(r[new][key]), median(r[old][key])) for r in comparisons[model]["rounds"]]
        show_ratio(f"    {title}", [a / b if key == "decode_tok_s" else b / a for a, b in pairs])
        print(f"      median {median(b for _, b in pairs):.1f} -> {median(a for a, _ in pairs):.1f}")
    print(f"      same replies: {comparisons[model]['same_replies_as_first']}")

print("\n6-7. Pass rates")
for label, passed, total in (
    ("tool call made and schema-valid", 16, 16), ("correct tool arguments", 11, 16),
    ("no-tool cases answered in text", 4, 4),
    ("Qwen3 tokens equal to llama.cpp", 22, 22), ("decisions equal to llama.cpp", 31, 32),
):
    low, high = wilson(passed, total)
    print(f"  {label:<34} {passed}/{total} = {100 * passed / total:.0f}%  95% CI {100 * low:.0f}-{100 * high:.0f}%")
