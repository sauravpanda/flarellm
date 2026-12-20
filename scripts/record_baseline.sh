#!/usr/bin/env bash
# Record a clean performance baseline into benchmarks/baseline.json.
#
# Run on an otherwise idle machine (close browsers, simulators and builds).
# Waits until the CPU has been >= MIN_IDLE% idle for three consecutive checks,
# then runs:
#   1. scripts/bench_vs_llamacpp.sh   (flare-bench pp512/tg128 + llama-bench, both models)
#   2. flare-web/tests/browser/run.mjs --bench  (needs an installed consumer, see below)
# and writes the medians into benchmarks/baseline.json with
# "_baseline_status": "clean". If either run ends up marked provisional (the
# machine got busy during it), baseline.json is left untouched.
#
# Usage:
#   node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer   # once per SDK build
#   ./scripts/record_baseline.sh /tmp/flare-consumer
#   SKIP_BROWSER=1 ./scripts/record_baseline.sh        # native only
#
# Env: MIN_IDLE (90), MAX_WAIT_MIN (60), THREADS, REPS (5), plus everything
# bench_vs_llamacpp.sh and bench-driver.mjs accept. Models default to
# models/smollm2-135m-instruct-q8_0.gguf and models/Qwen3-0.6B-Q8_0.gguf
# (browser runs also need models/smollm2-135m-tokenizer.json and
# models/qwen3-0.6b-tokenizer.json, the models' Hugging Face tokenizer.json).
set -euo pipefail
cd "$(dirname "$0")/.."

CONSUMER="${1:-/tmp/flare-consumer}"
MIN_IDLE="${MIN_IDLE:-90}"
MAX_WAIT_MIN="${MAX_WAIT_MIN:-60}"
MODELS=(models/smollm2-135m-instruct-q8_0.gguf models/Qwen3-0.6B-Q8_0.gguf)

idle() {
  if command -v top >/dev/null && top -l 1 -n 0 >/dev/null 2>&1; then
    top -l 2 -s 3 -n 0 | grep "CPU usage" | tail -1 | sed -E 's/.* ([0-9.]+)% idle.*/\1/'
  else
    python3 - <<'PY'
import time
def r():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]
t0, i0 = r(); time.sleep(3); t1, i1 = r()
print(100 * (i1 - i0) / max(1, t1 - t0))
PY
  fi
}

echo "waiting for >= ${MIN_IDLE}% CPU idle (up to ${MAX_WAIT_MIN} min)..." >&2
quiet=0
deadline=$(( $(date +%s) + MAX_WAIT_MIN * 60 ))
while [ "$quiet" -lt 3 ]; do
  pct=$(idle)
  if awk "BEGIN{exit !($pct >= $MIN_IDLE)}"; then quiet=$((quiet + 1)); else quiet=0; fi
  echo "  idle ${pct}% (${quiet}/3)" >&2
  if [ "$(date +%s)" -gt "$deadline" ]; then
    echo "machine never became idle; not recording a baseline" >&2
    exit 1
  fi
  [ "$quiet" -lt 3 ] && sleep 5
done

DATE="$(date +%Y-%m-%d)"
CPU="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
HOST="${HOST_LABEL:-$(echo "$CPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')}"
NATIVE_JSON="benchmarks/native/$DATE-$HOST.json"
BROWSER_JSON="benchmarks/browser/$DATE-$HOST.json"

# --chunked adds ppN-chunked rows: the TTFT cost of the SDK's cancellable prefill.
REPS="${REPS:-5}" HOST_LABEL="$HOST" FLARE_ARGS="${FLARE_ARGS:---chunked}" \
  ./scripts/bench_vs_llamacpp.sh "${MODELS[@]}"

if [ "${SKIP_BROWSER:-0}" != 1 ]; then
  BENCH_OUT="$BROWSER_JSON" BENCH_CHUNKED="${BENCH_CHUNKED:-1536}" \
    node flare-web/tests/browser/run.mjs "$CONSUMER" --bench
else
  BROWSER_JSON=""
fi

python3 - "$NATIVE_JSON" "$BROWSER_JSON" <<'PY'
import json, sys
sys.path.insert(0, "scripts")
from compare_bench_baseline import browser_metrics, native_metrics

native_path, browser_path = sys.argv[1], sys.argv[2]
native = json.load(open(native_path))
browser = json.load(open(browser_path)) if browser_path else None
for name, doc in (("native", native), ("browser", browser)):
    if doc and (doc.get("conditions") or {}).get("provisional"):
        sys.exit(f"{name} run was provisional ({doc['conditions']}); baseline.json unchanged")

path = "benchmarks/baseline.json"
base = json.load(open(path))
hw = native["hardware"]
base["_baseline_status"] = "clean"
base["_hardware"] = {k: hw.get(k) for k in ("cpu", "perf_cores", "logical_cpus", "memory_gib", "os", "os_version", "arch")}
base["_recorded"] = {
    "date": native["date"], "commit": native["commit"], "threads": native["threads"],
    "native": native_path, "browser": browser_path or None,
    "browser_engine": browser.get("browser") if browser else None,
}
for mid, tests in native_metrics(native).items():
    base.setdefault(mid, {})["native"] = {t: round(v, 1) for t, v in tests.items()}
if browser:
    for mid, backends in browser_metrics(browser).items():
        base.setdefault(mid, {})["browser"] = {b: {k: round(v, 1) for k, v in m.items()} for b, m in backends.items()}
json.dump(base, open(path, "w"), indent=2)
open(path, "a").write("\n")
print(f"updated {path} from {native_path}" + (f" and {browser_path}" if browser_path else ""))
PY
