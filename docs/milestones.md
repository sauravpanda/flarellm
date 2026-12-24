# Milestones

Approved by the owner. Audited against `main` on 2026-12-24, after #581.
Nothing here changes an issue or creates a GitHub milestone.
Sizes are relative (S/M/L), not dates. "Done" means code and tests on `main`,
not a ticked box or a closed issue.

| # | Milestone | Issues | Size | Status |
|---|---|---|---|---|
| 1 | Installable browser release | [#447], [#532], [#522] | S | Waits for the npm setup |
| 2 | 4-bit models work wherever we say they do | [#441], [#529] (owner decision) | M | Mostly done |
| 3 | Live, fast multi-turn chat | [#519], [#525] | L | Done |
| 4 | Fast time to first token on browser GPUs | [#510], [#507] | L | Not started |
| 5 | Easy model discovery | [#449] | S | Not started |

4 needs the baseline from 1. 5 needs 1
and 2, so that the gallery offers only models that load.

## 1. Installable browser release

**Outcome:** a developer runs `npm install @sauravpanda/flare` and gets the
worker SDK that the README documents.

- **Scope:** publish the SDK ([#447]); close the remaining boxes of the release
  tracker ([#532]) and the documentation pass ([#522]).
- **Non-goals:** new models, faster kernels, publishing the Rust crates.
- **Exit criteria:**
  - [ ] `npm view @sauravpanda/flare version` is 0.3.0 or later.
  - [ ] The README quick start works in an empty directory from the npm package.
  - [ ] `benchmarks/baseline.json` has `_baseline_status: "clean"`, with hardware
        and versions recorded.
  - [ ] The README matrix, `QWEN3.md` and `docs/release-status.md` match `main`
        (see the [audit](#issue-audit)).
- **Depends on:** nothing in code.
- **Risks:** npm rejects the first trusted publish; the 0.3.0 release tag
  stops at #556, so publishing it omits later work: tool calling (#567), faster
  CPU prefill (#570), the F16/Q5_0 load fix (#580) and context reuse (#581).
- **Owner only:** register `npm-publish.yml` as a trusted publisher on
  npmjs.com; approve a new version from `main` (recommended over the 0.3.0 tag);
  provide an idle machine for `scripts/record_baseline.sh`.

## 2. 4-bit models work wherever we say they do

**Outcome:** a 4-bit model either runs with verified output or is refused
before download, on every backend.

- **Scope:** reference-check and benchmark a real Q4_K_M model ([#441]); settle
  browser Q4_0 ([#529], if the owner accepts it).
- **Non-goals:** new quantization formats; Q2/Q3/IQ kernels; Qwen3 on GPU.
- **Exit criteria:**
  - [x] Llama-3.2-1B Q4_K_M matches pinned llama.cpp output on native CPU,
        and its speed and quality are recorded next to Q8_0 (#577).
  - [x] Browser CI loads and generates from a Q4_K/Q6_K fixture.
  - [ ] For each format that preflight calls supported, a browser test loads it.
        F16, Q5_0 and mixed files are tested natively and were run by hand in
        the WASM build (#580); browser CI does not cover them yet.
  - [ ] Q4_K_M prefill is no longer about 4× slower than Q8_0 on native CPU.
  - [ ] Q4_0 passes the same browser test, or stays refused by owner decision.
- **Depends on:** nothing. The 4-bit block layouts (#568, #571) and tensor type
  IDs (#578) are fixed.
- **Risks:** Q4_0, Q4_1 and Q6_K kernels are scalar on WASM, so they may run but
  be slow. No full 4-bit model has been run on a GPU.
- **Owner only:** decide whether [#529] (external author) is approved work.

## 3. Live, fast multi-turn chat

**Outcome:** server replies appear token by token, and follow-up messages do not
reprocess the whole conversation.

- **Scope:** incremental SSE with backpressure and cancellation ([#519],
  #575); KV prefix reuse in core (#576), then in the SDK and server ([#525],
  #581).
- **Non-goals:** batching several users; sharing a cache between clients; saving
  KV state to disk.
- **Exit criteria:**
  - [x] A test receives a content event before generation finishes.
  - [x] Client disconnect stops generation; health checks answer during inference.
  - [x] An appended turn prefills only its new tokens, and its logits match a
        full prefill up to rounding (up to 0.2 on Qwen3-0.6B Q8_0).
  - [x] Edited history, a full context, cancel and reset are tested; server
        retention is opt-in.
  - [x] Multi-turn TTFT is reported with the number of reused tokens (#581).
        Reuse keeps the existing KV buffer and allocates no other cache.
- **Limits:** one conversation per engine. The server does not separate clients,
  so `--reuse-context` is for a single user. Chat templates that rewrite
  history (Qwen3 strips old reasoning) shorten the matching prefix.

## 4. Fast time to first token on browser GPUs

**Outcome:** with WebGPU, long prompts start answering sooner than on the CPU.

- **Scope:** keep prefill on the GPU with one readback ([#510]); leave one
  prefill body instead of two ([#507]).
- **Non-goals:** Qwen3, Qwen2.5 or Granite on GPU; new decode kernels; WebNN.
- **Exit criteria:**
  - [ ] GPU prefill logits match CPU on the software adapters in CI.
  - [ ] GPU beats the current CPU path at 128 tokens or more, by a margin that
        grows with length, on named hardware.
  - [ ] Decode stays within 5% of the baseline; no new `unsafe`.
  - [ ] One prefill implementation remains, with no native regression.
- **Depends on:** the clean baseline from milestone 1.
- **Risks:** #570 made CPU prefill much faster, so the targets in [#510] are out
  of date and the gain may be small for short prompts. CI has no physical GPU.
- **Owner only:** confirm new targets for [#510]; provide non-Apple GPU results
  if wider claims are wanted.

## 5. Easy model discovery

**Outcome:** a visitor picks a model from a list and loads it with one click.

- **Scope:** gallery in the demo with size, format, cached state and size
  filters ([#449]).
- **Non-goals:** accounts, search of model hubs, hosting weights.
- **Exit criteria:**
  - [ ] Every listed model is pinned to a revision and SHA-256, and passes preflight.
  - [ ] Cached models are marked and load offline.
  - [ ] The deployed page works, including its links.
- **Depends on:** milestones 1 and 2.
- **Risks:** the 1B models in the issue may not fit in browser memory.
- **Owner only:** approve the model list.

## Outside the milestones

[#436] (undocumented AMX instructions) is research. Its 2.6× gap dates from
April and needs `unsafe` inline assembly. Suggested: defer it until a clean
llama.cpp comparison shows that a gap remains.

## Issue audit

| Issue | State | Evidence and what remains |
|---|---|---|
| [#532] release tracker | Mostly done | See [release-status.md](release-status.md). Remaining: npm release, clean baseline, task-quality bar |
| [#525] sessions | Done | Core #576, SDK and server #581. The native engine still resets on every request |
| [#522] documentation | Mostly done | #546 added the matrix. Remaining: a quick start from the published package; the matrix and `QWEN3.md` still say Qwen3 is Q8_0/F32 only, but #568 added Q4_0 and Q4_K_M up to 1.7B on native |
| [#519] server SSE | Done | #575: tokens are sent as they are generated, with backpressure and cancellation |
| [#510] GPU prefill | Not started | The browser sends prefill to the CPU (`begin_stream_with_params_async`, `WebGpuBackend::batched_dequant_matmul`) |
| [#507] duplicate prefill | Not started | `forward_prefill_at` and `forward_prefill_async` are separate bodies in `flare-core/src/model.rs`. Only tests call the async one |
| [#449] gallery | Not started | The demo has one Qwen3 preset button. Caching and preflight exist in `ModelManager` and `inspectModel` |
| [#447] npm package | Partly done | Workflow, tarball checks and OIDC publishing exist (#556, #564). npm still serves 0.2.21. The `@aspect/flare` name and `NPM_TOKEN` step are obsolete |
| [#441] Q4_K | Mostly done | #577 verified Llama-3.2-1B Q4_K_M against llama.cpp and recorded speed and quality. Remaining: prefill is about 4× slower than Q8_0, and the speed run was provisional |
| [#436] AMX | Not started | Only Accelerate `cblas_sgemv` is used |
| [#529] browser Q4_0 (external) | Needs owner's decision | Preflight still refuses it. A requantized SmolLM2-135M loaded and generated in the WASM build under Node; browser behaviour and speed are untested |
| [#517] (external) | No work requested | A thank-you note |

## Proposed, needs owner approval

No issue by the owner covers these.

1. **Enable browser Q4_0 (S).** Remove the preflight refusal and add a browser
   test; report speed before recommending it. `flare-loader/src/inspect.rs`,
   `flare-web/tests/browser/`. Resolves [#529].
2. **Widen the native engine (M).** Contexts up to 4,096 tokens and token counting
   are done (#579). `NativeEngine` is still limited to Qwen3 and greedy output,
   with no JSON or tool constraints or context reuse, although core supports
   them. Embedding apps need these. `flare-native/src/`.
3. **Fix the live demo's routing link (S).** The Pages workflow publishes only
   `index.html`, so `routing.html` returns 404.
   `.github/workflows/deploy-pages.yml`.
4. **Models on GPU beyond Llama (L).** Q/K normalization for Qwen3 and Q/K/V biases
   for Qwen2.5, after milestone 4. `flare-gpu/`, `flare-core/src/model.rs`.
5. **Qwen3.5 (L).** The next browser-sized architecture according to the
   [survey](model-survey.md); it needs new operators on CPU and GPU.

## Next work items

Items that share files must not run at the same time.

| Rank | Item | Issue | Size | Touches |
|---|---|---|---|---|
| 1 | Publish a new npm version from `main` after the owner's setup | [#447] | S | `flare-web/package.json`, `CHANGELOG.md` |
| 2 | Speed up Q4_K_M prefill on ARM CPUs | [#441] | M | `flare-core/src/{model,gemm}.rs`, `BENCHMARKS.md` |
| 3 | Update the matrix and guides for 4-bit and Qwen3-1.7B | [#522] | S | `README.md`, `QWEN3.md`, `docs/release-status.md`, `apple/README.md` |
| 4 | Record the clean baseline on an idle machine | [#532] | S | `benchmarks/`, `BENCHMARKS.md` |
| 5 | GPU prefill with one readback, one prefill body | [#510], [#507] | L | `flare-gpu/src/backend.rs`, `flare-gpu/shaders/`, `flare-core/src/model.rs` |
| 6 | Model gallery | [#449] | S | `flare-web/demo/` |

Items 2 and 5 both edit `flare-core/src/model.rs`; items 2 and 4 both edit
`BENCHMARKS.md`.

[#436]: https://github.com/sauravpanda/flarellm/issues/436
[#441]: https://github.com/sauravpanda/flarellm/issues/441
[#447]: https://github.com/sauravpanda/flarellm/issues/447
[#449]: https://github.com/sauravpanda/flarellm/issues/449
[#507]: https://github.com/sauravpanda/flarellm/issues/507
[#510]: https://github.com/sauravpanda/flarellm/issues/510
[#517]: https://github.com/sauravpanda/flarellm/issues/517
[#519]: https://github.com/sauravpanda/flarellm/issues/519
[#522]: https://github.com/sauravpanda/flarellm/issues/522
[#525]: https://github.com/sauravpanda/flarellm/issues/525
[#529]: https://github.com/sauravpanda/flarellm/issues/529
[#532]: https://github.com/sauravpanda/flarellm/issues/532
