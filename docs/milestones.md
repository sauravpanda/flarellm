# Milestones

Approved by the owner. Last reviewed on 2026-12-25, after `@sauravpanda/flare`
0.5.0 reached npm and the new small models were added. Nothing here changes an
issue or creates a GitHub milestone. Sizes are relative (S/M/L), not dates. "Done" means code and tests on `main`,
not a ticked box or a closed issue.

## The plan at a glance

**Goal:** a web developer can add a private, offline language model to a page with
one npm package, and can trust what we say about its speed and answers.

| Phase | What people get | Milestones | Status |
|---|---|---|---|
| **Foundation** | Correct answers, a worker SDK, 4-bit models, live multi-turn chat, an npm release | 1, 2, 3 | Mostly done |
| **Now: launch-ready** | A demo that starts quickly on a small model, and an npm package proven in a real browser | 1, 5 | In progress |
| **Now: evidence** | Speed claims backed by repeated tests, then a clean baseline | 1, [experiments](experiments.md) | In progress |
| **Next: faster first word** | Prompts read on the GPU in the browser | 4 | Works; needs the clean baseline |
| **Now: wider reach** | Newer small models, on the GPU where possible | [Next work items](#next-work-items) | All five new models proven in Chromium with their real weights; not yet on other hardware |
| **Later: native engine** | Sampling, JSON and tools for apps that embed Flare | [Proposed](#proposed-needs-owner-approval) | Needs approval |

**Why this order.** The demo is the first thing a new user sees, and until now its only
one-click model was a 639 MB download. Fixing that is small and helps every visitor.
GPU prompt processing is large and helps only long prompts on some models, and
without a baseline we couldn't show that it worked.

| # | Milestone | Issues | Size | Status |
|---|---|---|---|---|
| 1 | Installable browser release | [#447], [#532], [#522] | S | On npm; **next:** clean baseline |
| 2 | 4-bit models work wherever we say they do | [#441], [#529] | M | Done |
| 3 | Live, fast multi-turn chat | [#519], [#525] | L | Done |
| 5 | Easy model discovery | [#449] | S | Done |
| 4 | Fast time to first token on browser GPUs | [#510], [#507] | L | Started |

4 needs the baseline from 1. 5 lists only models that load (2).

## 1. Installable browser release

**Outcome:** a developer runs `npm install @sauravpanda/flare` and gets the
worker SDK that the README documents.

- **Scope:** publish the SDK ([#447]); close the remaining boxes of the release
  tracker ([#532]) and the documentation pass ([#522]).
- **Non-goals:** new models, faster kernels, publishing the Rust crates.
- **Exit criteria:**
  - [x] `npm view @sauravpanda/flare version` is 0.3.0 or later (0.4.0).
  - [x] The README quick start works in an empty directory from the npm package
        (checked by hand in Chromium with SmolLM2-135M).
  - [ ] `benchmarks/baseline.json` has `_baseline_status: "clean"`, with hardware
        and versions recorded.
  - [x] The README matrix, `QWEN3.md` and `docs/release-status.md` match `main`
        (see the [audit](#issue-audit)).
- **Depends on:** nothing in code.
- **Done so far:** 0.4.0 was published with provenance on 2026-12-25. A clean
  install works, and in Chromium its worker SDK downloads SmolLM2-135M, chats,
  reuses context, survives a cancel and reloads the model from its cache.
- **Risks:** the only benchmark machine is rarely idle.
- **Owner only:** provide an idle machine for `scripts/record_baseline.sh`.

## 2. 4-bit models work wherever we say they do

**Outcome:** a 4-bit model either runs with verified output or is refused
before download, on every backend.

- **Scope:** reference-check and benchmark a real Q4_K_M model ([#441]); settle
  browser Q4_0 ([#529]).
- **Non-goals:** new quantization formats; Q2/Q3/IQ kernels; Qwen3 on GPU.
- **Exit criteria:**
  - [x] Llama-3.2-1B Q4_K_M matches pinned llama.cpp output on native CPU,
        and its speed and quality are recorded next to Q8_0 (#577).
  - [x] Browser CI loads and generates from a Q4_K/Q6_K fixture.
  - [x] For each format that preflight calls supported, a browser test loads it:
        F32, F16, Q8_0, Q5_0, Q4_K, Q6_K and mixed files.
  - [x] Q4_K_M prefill is no longer about 4× slower than Q8_0 on native CPU:
        #582 reaches 80–90% of its speed on an M1 Max.
  - [x] Q4_0 passes the same browser test, on the CPU and WebGPU.
- **Depends on:** nothing. The 4-bit block layouts (#568, #571) and tensor type
  IDs (#578) are fixed.
- **Risks:** the Q4_1 kernel is scalar on WASM, so it may run but
  be slow.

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
  - [x] GPU prefill logits match CPU on the software adapters in CI.
  - [x] GPU beats the current CPU path at 128 tokens or more, by a margin that
        grows with length, on named hardware (M1 Max, Chromium: experiment 14).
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
  - [x] Every listed model is pinned to a revision and SHA-256, and passes preflight.
  - [x] Cached models are marked and load without downloading again.
  - [x] The deployed page works, including its links (the first three models answer in
        Chromium).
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
| [#522] documentation | Ready for review | #546 added the matrix; it and the guides cover 4-bit models, Qwen3-1.7B and Qwen3 on the GPU. The [quick start](quick-start.md) starts from the published package, and CI follows it |
| [#519] server SSE | Done | #575: tokens are sent as they are generated, with backpressure and cancellation |
| [#510] GPU prefill | Implemented | The whole prompt runs on the GPU with one readback (`flare-gpu/src/backend/prefill.rs`), in browsers too. Remaining: the before/after comparison on an idle machine; the numbers so far are provisional |
| [#507] duplicate prefill | Done | `forward_prefill_at` in `flare-core/src/model.rs` is the only CPU body; the async variants share it |
| [#449] gallery | Live | Five models with size filter, cached mark and delete; Qwen3.5 0.8B and Granite 4.2 3B use the GPU ([demo](https://sauravpanda.github.io/flarellm/)). Not done: download-time estimate, Qwen2.5 and Llama models |
| [#447] npm package | Done | 0.4.0 is on npm, published by the workflow with OIDC (#564, #586). The `@aspect/flare` name and `NPM_TOKEN` step are obsolete |
| [#441] Q4_K | Done | #577 verified Llama-3.2-1B Q4_K_M against llama.cpp and recorded speed and quality; #582 made prefill about 3.7× faster. The speed runs are provisional, from a busy machine |
| [#436] AMX | Not started | Only Accelerate `cblas_sgemv` is used |
| [#529] browser Q4_0 (external) | Done | Preflight accepts it. Browser CI covers it on CPU and WebGPU, and four real models match llama.cpp in Chromium on WebGPU ([experiment 21](experiments.md)) |
| [#517] (external) | No work requested | A thank-you note |

## Proposed, needs owner approval

No issue by the owner covers these.

1. **Enable browser Q4_0 (S).** Approved and done ([#529]).
2. **Widen the native engine (M).** Contexts up to 4,096 tokens and token counting
   are done (#579). `NativeEngine` is still limited to Qwen3 and greedy output,
   with no JSON or tool constraints or context reuse, although core supports
   them. Embedding apps need these. `flare-native/src/`.
3. **Fix the live demo's routing link (S).** Done in #589.
4. **Models on GPU beyond Llama (L).** Qwen3 is done (#597). Qwen2.5 needs
   approval and Q/K/V biases on the GPU. `flare-gpu/`, `flare-core/src/model.rs`.
5. **Qwen3.5 (L).** The next browser-sized architecture according to the
   [survey](model-survey.md). The CPU and WebGPU paths are implemented and
   checked with the released 0.8B weights in Chromium.

## Next work items

Re-ranked on 2026-12-25, after the real weights of all five new models were run.

| Rank | Item | Issue | Size | Why now | Done when |
|---|---|---|---|---|---|
| 1 | Clean baseline | [#532] | S | Every absolute speed we quote is provisional | `baseline.json` is `clean`; needs an idle machine |
| 2 | Results from other devices | none | S | Every speed we quote comes from one M1 Max | The demo has a device test with a result to copy; collect results from a phone, a Windows PC and a newer Mac |

Where the new models run. "Tested" means that a small test model matches llama.cpp:

| Model | Native CPU | Browser CPU | WebGPU | Real weights run |
|---|---|---|---|---|
| Granite 4.2 3B | Tested | Tested | Tested | Yes: native (Q8_0) and Chromium, CPU and GPU (Q4_K_M) |
| Qwen3.5 0.8B, 2B | Tested | Tested | Tested | Yes: 0.8B Q8_0 in Chromium, CPU and GPU |
| LFM3 1.7B | Tested | Tested | Tested | Yes: Q4_K_M in Chromium, CPU and GPU |
| Nanbeige 4.3 3B | Tested | Tested | Tested | Yes: Q4_K_M in Chromium, CPU (slow) and GPU |
| Gemma 4 E2B | Tested | Tested (official Q4_0 layout only; the browser must be able to store the file) | Tested (same limits) | Yes: Q4_0 in Chromium, CPU and GPU |

0.6.0 was published on 2026-12-25; a clean install answered in Chromium. 0.6.1 followed with the faster Gemma 4 kernel, 0.7.0 runs Gemma 4 on WebGPU, and 0.8.0 loads Q4_0 files of other models. The former item 2, faster Q4_0 prompts on the CPU, is done (experiment 22). Item 1 finishes milestones 1 and 4. Qwen3 on the GPU, the
former item 4, was done in [#597](https://github.com/sauravpanda/flarellm/pull/597).

## Experiment queue

Results go in [experiments.md](experiments.md), with raw samples in `benchmarks/`.
Each needs at least 10 rounds, with old and new in turns, and a 95% interval.

| Experiment | Question | Status |
|---|---|---|
| Follow-up messages | How much sooner does the first word come, by conversation length? | Done: 4.5× to 13.5× less work, ten rounds each |
| Browser 4-bit | Is Q4_K_M as fast as Q8_0 in WASM, as it nearly is natively? | Done: no, 0.31× in decode and 0.46× in prefill |
| Q6_K in WASM | Does a SIMD kernel fix the 4-bit slowness? | Done: 1.9× faster |
| Q4_K in WASM | Can a faster kernel close the rest of the gap? | Done: decode 1.36× faster, now 0.80× of Q8_0 |
| Harder tool calls | Does forcing a valid format help with sampling and nested details? | Done: 220 of 220 calls usable, against 203 of 220; the details are no more often right |
| Refactored prefill | Does merging the two prefill bodies ([#507]) cost any speed? | No sign of it: median ratio 1.00 at 128 tokens (95% interval of the mean 0.76–1.04) and 1.01 at 512 (0.90–1.05), twelve rounds on a busy machine |
| Qwen3 on the GPU | Is it faster than the CPU in Chromium? | Done: first token 19× sooner and decode 2.07× faster, ten rounds. SmolLM2 on the GPU decodes 1.85× faster than before, but its first token is slower (59 to 84 ms) |
| SmolLM2, GPU against CPU | Which is better for a very small model? | Done: on the GPU the first token is 7.7× sooner and decode 0.63× as fast; break-even near 90 tokens. The first-token delay is absent with 2-token replies |
| One-token GPU kernels | Why did small models write slowly on the GPU? | Done: decode 1.43× (SmolLM2), 1.34× (Qwen3 8-bit) and 1.56× (4-bit) faster, ten rounds. The first token is 11–26 ms later right after a longer reply |
| Reused bind groups | Can the GPU skip repeated setup? | Done: decode 1.21× (SmolLM2) and 1.13× (Qwen3) faster, ten rounds. SmolLM2 now decodes 1.31× faster on the GPU than on the CPU |
| GPU against CPU prefill | From what prompt length does the GPU win ([#510])? | Done: at every length tried. Qwen3 10.8× at 16 tokens to 21× at 256; SmolLM2 4.2× to 11× |
| 4-bit in a page | Do the Node results hold in Chromium? | Done: yes. Q4_K_M decodes at 0.81× of Q8_0 on the CPU and 0.86× on the GPU, with a third less memory; on the GPU its first token is 1.31× sooner |
| Q4_0 in WASM | Does a SIMD kernel make Gemma 4 usable on the CPU? | Done: first token 4.9× sooner, decode 4.4× faster, ten rounds |
| Gemma 4 on the GPU | How much faster than the CPU in Chromium? | Done: first token 29× sooner, decode 6.5× faster, ten rounds |
| Q4_0 for other models | Do they work in Chromium, and how fast? | Done: 913 of 913 tokens match on the GPU, which decodes 4.6× to 9.5× faster than the CPU, ten rounds |
| Q4_0 prompts on the CPU | Can Q4_0 read as fast as Q4_K_M? | Done: yes. 2.0× to 2.3× faster in the browser engine and 6.0× natively, ten rounds |
| Reuse in a page | Does the Node result hold in Chromium? | Done: yes. First token 5.7× to 19× sooner on the CPU, 3.3× to 9.3× on the GPU |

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
[#592]: https://github.com/sauravpanda/flarellm/pull/592
