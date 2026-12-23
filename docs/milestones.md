# Milestones

**Draft for the owner's review.** Audited against `main` at `3d1aa17`
(2026-12-22). Nothing here changes an issue or creates a GitHub milestone.
Sizes are relative (S/M/L), not dates. "Done" means code and tests on `main`,
not a ticked box or a closed issue.

| # | Milestone | Issues | Size |
|---|---|---|---|
| 1 | Installable browser release | [#447], [#532], [#522] | S |
| 2 | 4-bit models work wherever we say they do | [#441], [#529] (owner decision) | M |
| 3 | Live, fast multi-turn chat | [#519], [#525] | L |
| 4 | Fast time to first token on browser GPUs | [#510], [#507] | L |
| 5 | Easy model discovery | [#449] | S |

Milestones 1 and 3 can run in parallel. 4 needs the baseline from 1. 5 needs 1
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
  stops at #556, so publishing it omits later work such as tool calling (#567)
  and faster CPU prefill (#570).
- **Owner only:** register `npm-publish.yml` as a trusted publisher on
  npmjs.com; choose 0.3.0 from the tag or a new version from `main`; provide an
  idle machine for `scripts/record_baseline.sh`.

## 2. 4-bit models work wherever we say they do

**Outcome:** a 4-bit model either runs with verified output or is refused
before download, on every backend.

- **Scope:** reference-check and benchmark a real Q4_K_M model ([#441]); settle
  browser Q4_0 ([#529], if the owner accepts it).
- **Non-goals:** new quantization formats; Q2/Q3/IQ kernels; Qwen3 on GPU.
- **Exit criteria:**
  - [ ] Llama-3.2-1B Q4_K_M matches pinned llama.cpp output on native CPU,
        and its speed and quality are recorded next to Q8_0.
  - [ ] Browser CI loads and generates from a Q4_K/Q6_K fixture.
  - [ ] For each format that preflight calls supported, a browser test loads it.
  - [ ] Q4_0 passes the same browser test, or stays refused by owner decision.
- **Depends on:** proposal 1 below for F16. #568 and #571 already fixed the
  4-bit block layouts.
- **Risks:** Q4_0, Q4_1 and Q6_K kernels are scalar on WASM, so they may run but
  be slow. No full 4-bit model has been run on a GPU.
- **Owner only:** decide whether [#529] (external author) is approved work.

## 3. Live, fast multi-turn chat

**Outcome:** server replies appear token by token, and follow-up messages do not
reprocess the whole conversation.

- **Scope:** incremental SSE with backpressure and cancellation ([#519], **in
  progress**); then sessions with KV prefix reuse ([#525]).
- **Non-goals:** batching several users; sharing a cache between clients; saving
  KV state to disk.
- **Exit criteria:**
  - [ ] A test receives a content event before generation finishes.
  - [ ] Client disconnect stops generation; health checks answer during inference.
  - [ ] An appended turn prefills only its new tokens, and its logits match a
        full prefill.
  - [ ] Edited history, eviction, cancel and reset are tested; server retention
        is opt-in and isolated per session.
  - [ ] Multi-turn TTFT and memory are reported with the number of reused tokens.
- **Depends on:** [#525]'s server part waits for [#519]; its core part does not.
- **Risks:** `truncate_to` does nothing once the ring buffer is full, so reuse
  must detect that and prefill again. Chat templates that rewrite history
  (Qwen3 strips old reasoning) shorten the matching prefix.
- **Owner only:** approve the session API and the default memory limit.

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
| [#525] sessions | Not started | `KvCache::truncate_to` and `forward_prefill_chunk` are usable parts. The server, SDK and native engine reset on every request |
| [#522] documentation | Mostly done | #546 added the matrix. Remaining: a quick start from the published package; the matrix and `QWEN3.md` still say Qwen3 is Q8_0/F32 only, but #568 added Q4_0 and Q4_K_M up to 1.7B on native |
| [#519] server SSE | In progress | On `main`, `stream_response` still collects events in a `Vec` before replying. Length and stop are already reported separately |
| [#510] GPU prefill | Not started | The browser sends prefill to the CPU (`begin_stream_with_params_async`, `WebGpuBackend::batched_dequant_matmul`) |
| [#507] duplicate prefill | Not started | `forward_prefill_at` and `forward_prefill_async` are separate bodies in `flare-core/src/model.rs`. Only tests call the async one |
| [#449] gallery | Not started | The demo has one Qwen3 preset button. Caching and preflight exist in `ModelManager` and `inspectModel` |
| [#447] npm package | Partly done | Workflow, tarball checks and OIDC publishing exist (#556, #564). npm still serves 0.2.21. The `@aspect/flare` name and `NPM_TOKEN` step are obsolete |
| [#441] Q4_K | Partly done | Download script, an April speed run and a faster NEON path exist. That run predates the Q/K rotary (#539) and Q4_K layout (#568) fixes, so correctness, speed and quality need a new run |
| [#436] AMX | Not started | Only Accelerate `cblas_sgemv` is used |
| [#529] browser Q4_0 (external) | Needs owner's decision | Preflight still refuses it. The trap looks fixed; see below |
| [#517] (external) | No work requested | A thank-you note |

**4-bit check behind milestone 2.** SmolLM2-135M was requantized from Q8_0 with
llama.cpp and run through the release WASM build in Node (CPU, 12-token prompt,
24 tokens). This is a smoke test, not a browser or reference test.

| Layer formats in the file | Result |
|---|---|
| Q8_0; Q4_0; Q4_1; Q8_0 + Q6_K | Loads and generates |
| F16; Q5_0; "Q4_K_M" that contains Q5_0 | Traps in `FlareEngine.load` |

#568 added packed CPU kernels for Q4_0, Q4_1 and Q6_K, which explains why Q4_0
no longer traps. The other formats still do: the loader skips their f32 copies
although the CPU has no kernel for them. Preflight calls F16 supported and only
warns about Q5_0. llama.cpp writes Q5_0 into Q4_K_M files when a row width is
not a multiple of 256, as in SmolLM2-135M. A Q4_K_M file with only Q4_K and Q6_K
was not tested.

## Proposed, needs owner approval

No issue by the owner covers these.

1. **Stop the F16/Q5_0 load trap (S, do first).** Keep the f32 copies when any layer
   format has no CPU kernel, or refuse the file at preflight.
   `flare-web/src/lib.rs`, `flare-loader/src/{weights,inspect}.rs`.
2. **Enable browser Q4_0 (S).** Remove the preflight refusal and add a browser
   test; report speed before recommending it. `flare-loader/src/inspect.rs`,
   `flare-web/tests/browser/`. Resolves [#529].
3. **Widen the native engine (M).** `NativeEngine` is limited to Qwen3, 512 tokens
   of context and greedy output, with no JSON or tool constraints, although core
   supports them. Embedding apps need these. `flare-native/src/`.
4. **Fix the live demo's routing link (S).** The Pages workflow publishes only
   `index.html`, so `routing.html` returns 404.
   `.github/workflows/deploy-pages.yml`.
5. **Models on GPU beyond Llama (L).** Q/K normalization for Qwen3 and Q/K/V biases
   for Qwen2.5, after milestone 4. `flare-gpu/`, `flare-core/src/model.rs`.
6. **Qwen3.5 (L).** The next browser-sized architecture according to the
   [survey](model-survey.md); it needs new operators on CPU and GPU.

## Next work items

Items that share files must not run at the same time.

| Rank | Item | Issue | Size | Touches |
|---|---|---|---|---|
| 1 | Finish incremental server SSE (in progress) | [#519] | M | `flare-server/src/{main,api}.rs` |
| 2 | Publish the npm release after the owner's setup | [#447] | S | `flare-web/package.json`, `CHANGELOG.md` |
| 3 | Verify and benchmark real Q4_K_M; add a browser fixture | [#441] | M | `flare-loader/tests/`, `flare-web/tests/browser/`, `BENCHMARKS.md` |
| 4 | Prefix matching and suffix-only prefill in core | [#525] | M | `flare-core/src/{generate,kv_cache}.rs`, new session module, small part of `model.rs` |
| 5 | Update the matrix and guides for 4-bit and Qwen3-1.7B | [#522] | S | `README.md`, `QWEN3.md`, `docs/release-status.md`, `apple/README.md` |
| 6 | Record the clean baseline on an idle machine | [#532] | S | `benchmarks/`, `BENCHMARKS.md` |
| 7 | Sessions in the browser SDK, then the server | [#525] | M | `flare-web/js/`, `flare-web/src/lib.rs`, `flare-server/src/` (after 1 and 4) |
| 8 | GPU prefill with one readback, one prefill body | [#510], [#507] | L | `flare-gpu/src/backend.rs`, `flare-gpu/shaders/`, `flare-core/src/model.rs` (after 4) |

Items 1, 3 and 4 can run together. Items 3 and 6 both edit `BENCHMARKS.md`.
If approved, proposal 1 (the load trap) should go ahead of item 2, so that the
npm release includes it.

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
