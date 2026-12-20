#!/usr/bin/env bash
# Head-to-head CPU benchmark: Flare (flare-bench) vs llama.cpp (llama-bench)
# on the same GGUF files, same thread count, same pp/tg sizes and repetitions.
#
# Usage:
#   ./scripts/bench_vs_llamacpp.sh [model.gguf ...]
#   THREADS=8 PP=512 TG=128 REPS=5 ./scripts/bench_vs_llamacpp.sh models/*.gguf
#
# Writes (DATE=YYYY-MM-DD, HOST=CPU slug or $HOST_LABEL):
#   benchmarks/native/$DATE-$HOST.json            flare-bench results
#   benchmarks/native/$DATE-$HOST-llamacpp.json   llama-bench results (if installed)
#   benchmarks/native/$DATE-$HOST.md              side-by-side table
#
# llama.cpp runs with -ngl 0 (CPU; its Accelerate/BLAS path stays enabled, as
# Flare's does). Set LLAMA_NGL=99 to compare against llama.cpp on Metal/GPU
# instead, together with FLARE_ARGS=--gpu.
# llama-bench is looked up on PATH or via $LLAMA_BENCH. Without it, only the
# Flare columns are filled. LLAMA_TIMEOUT (seconds, default 1800) stops a
# llama-bench run that hangs; tests it completed before that are kept. Its
# spin-waiting threads slow down drastically on an oversubscribed CPU.
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$#" -eq 0 ]; then
  set -- models/smollm2-135m-instruct-q8_0.gguf
fi
for m in "$@"; do
  [ -f "$m" ] || { echo "missing model: $m (see scripts/download_baseline_model.sh)" >&2; exit 1; }
done

default_threads() {
  sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || nproc 2>/dev/null || echo 4
}
THREADS="${THREADS:-$(default_threads)}"
PP="${PP:-512}"
TG="${TG:-128}"
REPS="${REPS:-5}"
WARMUP="${WARMUP:-1}"
LLAMA_NGL="${LLAMA_NGL:-0}"
DATE="$(date +%Y-%m-%d)"
CPU="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 || echo host)"
HOST="${HOST_LABEL:-$(echo "$CPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')}"
OUT_DIR="benchmarks/native"
mkdir -p "$OUT_DIR"
FLARE_JSON="$OUT_DIR/$DATE-$HOST.json"
LLAMA_JSON="$OUT_DIR/$DATE-$HOST-llamacpp.json"
TABLE="$OUT_DIR/$DATE-$HOST.md"

MODEL_ARGS=()
for m in "$@"; do MODEL_ARGS+=(-m "$m"); done

echo "== flare-bench ($THREADS threads, pp$PP tg$TG, $REPS reps)" >&2
cargo run -q -p flarellm-server --example flare-bench --release -- \
  "${MODEL_ARGS[@]}" -p "$PP" -n "$TG" -t "$THREADS" -r "$REPS" -w "$WARMUP" \
  -o "$FLARE_JSON" ${FLARE_ARGS:-}

LLAMA_BENCH="${LLAMA_BENCH:-$(command -v llama-bench || true)}"
if [ -n "$LLAMA_BENCH" ]; then
  echo "== llama-bench ($LLAMA_BENCH, -ngl $LLAMA_NGL)" >&2
  # llama-bench does its own warmup run before measuring.
  "$LLAMA_BENCH" "${MODEL_ARGS[@]}" -p "$PP" -n "$TG" -t "$THREADS" -r "$REPS" \
    -ngl "$LLAMA_NGL" -o json > "$LLAMA_JSON" 2>/dev/null &
  LLAMA_PID=$!
  ( sleep "${LLAMA_TIMEOUT:-1800}"; kill "$LLAMA_PID" 2>/dev/null && echo "llama-bench timed out; keeping completed tests" >&2 ) &
  WATCHDOG=$!
  wait "$LLAMA_PID" || true
  kill "$WATCHDOG" 2>/dev/null || true
else
  echo "llama-bench not found; skipping llama.cpp columns" >&2
  rm -f "$LLAMA_JSON"
fi

python3 - "$FLARE_JSON" "$LLAMA_JSON" "$TABLE" <<'PY'
import json, os, statistics, sys
flare_path, llama_path, table_path = sys.argv[1:4]
flare = json.load(open(flare_path))
llama = []
if os.path.exists(llama_path):
    # A timed-out run leaves a truncated array: keep the complete records.
    raw, dec = open(llama_path).read(), json.JSONDecoder()
    i = raw.find("{")
    while i >= 0:
        try:
            rec, end = dec.raw_decode(raw, i)
        except json.JSONDecodeError:
            break
        llama.append(rec)
        i = raw.find("{", end)
    json.dump(llama, open(llama_path, "w"), indent=2)

def llama_row(model, test):
    for r in llama:
        if os.path.basename(r["model_filename"]) != model:
            continue
        kind = "pp" if r["n_gen"] == 0 else "tg"
        n = r["n_prompt"] if kind == "pp" else r["n_gen"]
        if f"{kind}{n}" == test:
            return r
    return None

hw = flare["hardware"]
lines = [
    f"# Flare vs llama.cpp — {flare['date']}",
    "",
    f"- Hardware: {hw['cpu']} ({hw.get('perf_cores') or '?'} perf cores, {hw.get('memory_gib') or '?'} GiB), {hw['os']} {hw.get('os_version') or ''}",
    f"- Flare: commit `{flare['commit']}`{' (dirty)' if flare['dirty'] else ''}, backend {flare['backend']}, {flare['threads']} threads, decode logits {flare['decode_logits']}",
]
if llama:
    l0 = llama[0]
    lines.append(f"- llama.cpp: build {l0['build_number']} (`{l0['build_commit']}`), backends {l0['backends']}, n_gpu_layers {l0['n_gpu_layers']}, {l0['n_threads']} threads")
lines.append(f"- {flare['repetitions']} measured runs per test (median shown; Flare p90 = slowest-decile run)")
lines += ["", "| model | test | Flare tok/s (median) | Flare tok/s (p90) | llama.cpp tok/s (mean ± sd) | Flare / llama.cpp |",
          "|---|---|---:|---:|---:|---:|"]
for r in flare["results"]:
    l = llama_row(r["model"], r["test"])
    if l:
        lt = statistics.median(l["samples_ts"])
        ratio = f"{r['median_tok_s'] / lt:.2f}x"
        lcol = f"{l['avg_ts']:.1f} ± {l['stddev_ts']:.1f}"
    else:
        ratio, lcol = "—", "—"
    lines.append(f"| {r['model']} | {r['test']} | {r['median_tok_s']:.1f} | {r['p90_tok_s']:.1f} | {lcol} | {ratio} |")
lines.append("")
lines.append("Ratio uses the median of each engine's samples. Output head per model: " +
             ", ".join(sorted({f"{r['model']}: {r['output_head']}" for r in flare["results"]})) + ".")
cond = flare.get("conditions") or {}
if cond.get("provisional"):
    lines += ["", f"> **Provisional:** {cond.get('caveat')} Load average {cond.get('load_avg_start')} -> "
              f"{cond.get('load_avg_end')}, CPU idle {cond.get('cpu_idle_pct_start')}% -> {cond.get('cpu_idle_pct_end')}%."]
open(table_path, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
echo "wrote $TABLE" >&2
