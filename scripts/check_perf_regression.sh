#!/usr/bin/env bash
# Regression guard.
#
# Modes (combine freely; default: --e2e, which keeps stdout a single JSON object):
#   --e2e             run e2e_bench --json and fail if sustained decode speed
#                     drops below THRESHOLD_TOK_S (default 60 tok/s for SmolLM2-135M)
#   --native          run flare-bench (pp512/tg128 on SmolLM2-135M, plus every
#                     model in NATIVE_MODELS) and compare against the "native"
#                     numbers in benchmarks/baseline.json
#   --browser [JSON]  compare a browser bench result (default: newest file in
#                     benchmarks/browser/) against the "browser" baseline numbers.
#                     Produce one with: node flare-web/tests/browser/run.mjs <consumer> --bench
#
# Baseline comparisons fail on a >10% drop (BENCH_TOLERANCE=0.90) only when the
# current hardware matches the hardware the baseline was recorded on; on other
# machines they are printed for information.
#
# Usage:
#   ./scripts/check_perf_regression.sh
#   ./scripts/check_perf_regression.sh --e2e --native
#   THRESHOLD_TOK_S=40 ./scripts/check_perf_regression.sh --e2e
#   NATIVE_MODELS="models/Qwen3-0.6B-Q8_0.gguf" ./scripts/check_perf_regression.sh --native
#   ./scripts/check_perf_regression.sh --browser benchmarks/browser/2026-12-19-apple-m1-max.json
#
# Outputs JSON benchmark results on stdout; the verdicts go to stderr.
# Exits 0 if every selected check passes, 1 otherwise (or if a model is missing).

set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR="${MODEL_DIR:-models}"
MODEL_NAME="${MODEL_NAME:-smollm2-135m-instruct-q8_0.gguf}"
MODEL_PATH="${MODEL_PATH:-$MODEL_DIR/$MODEL_NAME}"
THRESHOLD_TOK_S="${THRESHOLD_TOK_S:-60}"
BASELINE="${BASELINE:-benchmarks/baseline.json}"

RUN_E2E=0 RUN_NATIVE=0 RUN_BROWSER=0 BROWSER_JSON=""
if [ "$#" -eq 0 ]; then RUN_E2E=1; fi
while [ "$#" -gt 0 ]; do
  case "$1" in
    --e2e) RUN_E2E=1 ;;
    --native) RUN_NATIVE=1 ;;
    --browser)
      RUN_BROWSER=1
      if [ "${2:-}" != "" ] && [ "${2#--}" = "$2" ]; then BROWSER_JSON="$2"; shift; fi ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ ! -f "$MODEL_PATH" ] && { [ "$RUN_E2E" = 1 ] || [ "$RUN_NATIVE" = 1 ]; }; then
  echo "Benchmark model not found at: $MODEL_PATH" >&2
  echo "Run ./scripts/download_baseline_model.sh first." >&2
  exit 1
fi

STATUS=0

if [ "$RUN_E2E" = 1 ]; then
  echo "Running e2e_bench (this takes ~30s)..." >&2
  JSON=$(MODEL_PATH="$MODEL_PATH" cargo run -p flarellm-server \
    --example e2e_bench --release --quiet -- --json 2>/dev/null)
  echo "$JSON"
  ACTUAL_TOK_S=$(python3 -c "import sys, json; print(json.loads(sys.stdin.read())['sustained_512_tok_s'])" <<< "$JSON")
  echo "" >&2
  echo "Sustained decode: ${ACTUAL_TOK_S} tok/s  (threshold: ${THRESHOLD_TOK_S} tok/s)" >&2
  if python3 -c "import sys; sys.exit(0 if float('$ACTUAL_TOK_S') >= float('$THRESHOLD_TOK_S') else 1)"; then
    echo "PASS: e2e sustained decode is above threshold." >&2
  else
    echo "FAIL: ${ACTUAL_TOK_S} tok/s is below the ${THRESHOLD_TOK_S} tok/s threshold." >&2
    echo "Check recent commits for regressions." >&2
    STATUS=1
  fi
fi

if [ "$RUN_NATIVE" = 1 ]; then
  OUT="$(mktemp -t flare-bench.XXXXXX).json"
  MODEL_ARGS=(-m "$MODEL_PATH")
  for m in ${NATIVE_MODELS:-}; do MODEL_ARGS+=(-m "$m"); done
  echo "Running flare-bench (pp512 / tg128)..." >&2
  cargo run -p flarellm-server --example flare-bench --release --quiet -- \
    "${MODEL_ARGS[@]}" -p 512 -n 128 -r "${REPS:-5}" -o "$OUT" >&2
  cat "$OUT"
  if python3 scripts/compare_bench_baseline.py native "$OUT" "$BASELINE" >&2; then
    echo "PASS: no gating native regression (see the table above)." >&2
  else
    echo "FAIL: native throughput regression against $BASELINE." >&2
    STATUS=1
  fi
fi

if [ "$RUN_BROWSER" = 1 ]; then
  if [ -z "$BROWSER_JSON" ]; then
    BROWSER_JSON=$(ls -t benchmarks/browser/*.json 2>/dev/null | head -1 || true)
  fi
  if [ -z "$BROWSER_JSON" ] || [ ! -f "$BROWSER_JSON" ]; then
    echo "No browser bench result; run: node flare-web/tests/browser/run.mjs <consumer> --bench" >&2
    exit 1
  fi
  if python3 scripts/compare_bench_baseline.py browser "$BROWSER_JSON" "$BASELINE" >&2; then
    echo "PASS: no gating browser regression (see the table above)." >&2
  else
    echo "FAIL: browser throughput regression against $BASELINE." >&2
    STATUS=1
  fi
fi

exit "$STATUS"
