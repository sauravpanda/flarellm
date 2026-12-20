#!/usr/bin/env python3
"""Compare a flare-bench (native) or browser bench JSON against benchmarks/baseline.json.

Usage:
    compare_bench_baseline.py native  <flare-bench.json>  [baseline.json]
    compare_bench_baseline.py browser <browser-bench.json> [baseline.json]

Baseline layout (per model id):
    "<model-id>": {
        "native":  {"pp512": tok/s, "tg128": tok/s},
        "browser": {"cpu":    {"prefill_512": tok/s, "decode_512": tok/s, ...},
                    "webgpu": {...}}
    }

A metric regresses when current < baseline * TOLERANCE (env BENCH_TOLERANCE,
default 0.90). Numbers are only comparable on the hardware the baseline was
recorded on (`_hardware.cpu`); on other hardware the comparison is printed
but never fails. Likewise it never fails when either side is provisional: a
current result whose `conditions.provisional` is true (recorded on a busy
machine), or a baseline whose `_baseline_status` is not "clean". Exit status: 0 ok/informational, 1 regression, 2 usage.
"""

from __future__ import annotations

import json
import os
import re
import sys

TOLERANCE = float(os.environ.get("BENCH_TOLERANCE", "0.90"))

# File name in a bench result -> baseline model id.
MODEL_IDS = {
    "smollm2-135m-instruct-q8_0.gguf": "smollm2-135m-q8_0",
    "SmolLM2-135M-Instruct-Q8_0.gguf": "smollm2-135m-q8_0",
    "Qwen3-0.6B-Q8_0.gguf": "qwen3-0.6b-q8_0",
}


def model_id(name: str) -> str:
    if name in MODEL_IDS:
        return MODEL_IDS[name]
    return re.sub(r"[^a-z0-9.]+", "-", name.lower().removesuffix(".gguf")).strip("-")


def native_metrics(doc: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in doc.get("results", []):
        out.setdefault(model_id(r["model"]), {})[r["test"]] = float(r["median_tok_s"])
    return out


def browser_metrics(doc: dict) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for r in doc.get("results", []):
        if r.get("error") or r.get("skipped"):
            continue
        mid = r.get("model") or model_id(r.get("file", ""))
        # Engine-level rows (token IDs, no tokenizer) are not SDK numbers.
        backend = r["backend"] + ("-engine" if r.get("api") == "engine" else "")
        dst = out.setdefault(mid, {}).setdefault(backend, {})
        for t in r.get("tests", []):
            if "prefillTokS" not in t:  # skipped or failed test
                continue
            n = t["test"].split("+")[0].removeprefix("pp")
            if t["prefillTokS"]["median"] is not None:
                dst[f"prefill_{n}"] = float(t["prefillTokS"]["median"])
            if t["decodeTokS"]["median"] is not None:
                dst[f"decode_{n}"] = float(t["decodeTokS"]["median"])
    return out


def compare(rows: list[tuple[str, float | None, float]], same_hw: bool) -> int:
    print("| metric | current | baseline | ratio | status |")
    print("|---|---:|---:|---:|---|")
    regressions = 0
    for name, cur, base in rows:
        if cur is None:
            print(f"| {name} | — | {base:.1f} | — | MISSING |")
            continue
        ratio = cur / base if base else float("inf")
        status = "ok"
        if cur < base * TOLERANCE:
            status = "REGRESSION" if same_hw else "below (other hardware)"
            regressions += same_hw
        print(f"| {name} | {cur:.1f} | {base:.1f} | {ratio:.2f}x | {status} |")
    return regressions


def main() -> int:
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ("native", "browser"):
        print(__doc__, file=sys.stderr)
        return 2
    kind, current_path = sys.argv[1], sys.argv[2]
    baseline_path = sys.argv[3] if len(sys.argv) == 4 else "benchmarks/baseline.json"
    current = json.load(open(current_path))
    baseline = json.load(open(baseline_path))

    base_cpu = baseline.get("_hardware", {}).get("cpu")
    cur_cpu = current.get("hardware", {}).get("cpu")
    same_hw = bool(base_cpu) and base_cpu == cur_cpu
    print(f"current hardware: {cur_cpu}; baseline hardware: {base_cpu}"
          + ("" if same_hw else " — different hardware, informational only"))
    if (current.get("conditions") or {}).get("provisional"):
        print("current result is provisional (busy machine) — informational only")
        same_hw = False
    if baseline.get("_baseline_status", "clean") != "clean":
        print(f"baseline status is {baseline.get('_baseline_status')!r} — informational only")
        same_hw = False
    print(f"tolerance: {TOLERANCE:.2f} of baseline\n")

    rows: list[tuple[str, float | None, float]] = []
    if kind == "native":
        cur = native_metrics(current)
        for mid, entry in baseline.items():
            if mid.startswith("_") or not isinstance(entry, dict):
                continue
            for test, base in (entry.get("native") or {}).items():
                if mid in cur:
                    rows.append((f"{mid} {test}", cur[mid].get(test), float(base)))
    else:
        cur = browser_metrics(current)
        for mid, entry in baseline.items():
            if mid.startswith("_") or not isinstance(entry, dict):
                continue
            for backend, metrics in (entry.get("browser") or {}).items():
                for name, base in metrics.items():
                    if mid in cur and backend in cur[mid]:
                        rows.append((f"{mid} {backend} {name}", cur[mid][backend].get(name), float(base)))
    if not rows:
        print("no overlapping metrics between the result and the baseline")
        return 0
    regressions = compare(rows, same_hw)
    print()
    print(f"{regressions} regression(s)" if regressions else "no regressions")
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
