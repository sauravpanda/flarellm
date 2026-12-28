# Experiments: what we tried, what happened, and how sure we are

This page explains Flare's main experiments in plain language. Each one lists the
question, what we did, the result, and how strong the evidence is.

Recompute every statistic here from the committed samples:

```bash
python3 benchmarks/experiment_stats.py
```

## Summary

| # | Question | Result | Evidence |
|---|---|---|---|
| 1 | Did the new code make 4-bit prompts faster? | Yes, about **3.6×** for 128 tokens or more | Strong |
| 2 | Is the smaller 4-bit file slower than 8-bit? | Writing replies: no clear difference. Reading prompts: it was about 4× slower, which led to experiment 1 | Strong |
| 3 | Did reading prompts in blocks help? | Yes, **2.4× to 16×**, more for longer prompts | Strong |
| 4 | Did our code get slower between April and October? | No sign of it | Good |
| 5 | Does remembering the conversation speed up follow-ups? | Yes: the first word needs **4.5× to 13.5×** less work, more for longer chats | Strong |
| 6 | Does Flare give the same answers as llama.cpp? | Yes on 22 of 22 tokens, and 31 of 32 decisions | Good, small set |
| 7 | Can a small model call tools correctly? | Right tool 16 of 16; right details only 11 of 16 | Small set |
| 8 | Is a 4-bit model as fast as 8-bit in the browser engine? | **No.** It uses 29% less memory but writes about 3× slower | Strong |
| 9 | Did new browser code for 4-bit models help? | **Yes.** Reading is about 1.9× faster and writing about 2.5×, close to 8-bit speed | Strong |
| 10 | Does forcing a valid format help on harder tool calls? | **Yes.** Every call was usable (220 of 220, against 203 of 220), but the details were no more often right | Good, one model |
| 11 | Is Qwen3 faster on the GPU in the browser? | **Yes.** The first word comes **19×** sooner and it writes **2.1×** faster. The same change made SmolLM2 write 1.85× faster, but its first word comes later | Strong, one Mac |
| 12 | GPU or CPU for a very small model (SmolLM2)? | The GPU starts **7.7×** sooner, but the CPU writes faster. The GPU wins for replies up to roughly 90 tokens | Strong, one Mac |
| 13 | Do the 4-bit results hold in a real browser page? | **Yes.** On the CPU, 4-bit reads as fast as 8-bit and writes at 0.81× the speed. On the GPU it starts 1.3× sooner and writes at 0.86× | Strong, one Mac |
| 14 | From what prompt length is the GPU faster in the browser? | From the shortest we tried: Qwen3's first word comes **11×** sooner at 16 tokens and **21×** at 256 | Strong, one Mac |
| 15 | Does remembering the conversation help in a real page? | **Yes**: the first word comes **5.7× to 19×** sooner on the CPU and **3.3× to 9.3×** on the GPU | Strong, one Mac |
| 16 | Why did very small models write slowly on the GPU? | It was mostly waiting. After the fix, SmolLM2 writes **1.43×** faster and Qwen3 **1.34×** (8-bit) and **1.56×** (4-bit). Right after a reply, the next first word comes a little later | Strong, one Mac |
| 17 | Can the GPU skip repeated setup between tokens? | **Yes**: SmolLM2 writes **1.21×** faster and Qwen3 **1.13×**. SmolLM2 is now **1.31×** faster on the GPU than on the CPU | Strong, one Mac |
| 18 | Can a 3-billion-parameter model (Granite 4.2) run well in a browser? | **Yes, on the GPU**: about 33 tokens per second, **10.7×** faster than the CPU, and the first word comes **13.6×** sooner. Answers match llama.cpp except for one near-tie | Strong, one Mac |
| 19 | Do four more released models (Qwen3.5, LFM3, Nanbeige, Gemma 4) work in a browser? | **Yes**: answers match llama.cpp except for near-ties. The GPU writes **3.9× to 9.8×** faster than the CPU. Gemma 4 had no GPU support then, but new code made it **4.4×** faster | Strong, one Mac |
| 20 | Is Gemma 4 better on the GPU in the browser? | **Yes.** The first word comes **29×** sooner and it writes **6.5×** faster. All 267 tokens match llama.cpp | Strong, one Mac |
| 21 | Do Q4_0 files of other models work in the browser? | **Yes**: four models match llama.cpp on the GPU, all 913 tokens. Use the GPU: it writes **4.6× to 9.5×** faster than the CPU, where Q4_0 was slow to read prompts (fixed in 22) | Strong, one Mac |
| 22 | Can the CPU read Q4_0 prompts faster? | **Yes**: **2.0× to 2.3×** in the browser engine and **6.0×** natively. Q4_0 now reads about as fast as the other formats | Strong, one Mac |

**The main limit:** every speed test ran on one Apple M1 Max that was also doing
other work. Trust the ratios ("3.6× faster"), not the exact tokens per second.
There is no clean baseline from an idle machine yet.

## How to read the numbers

- **Token:** a piece of text, roughly three quarters of an English word.
- **Prefill:** the model reading your prompt. It decides how long you wait for
  the first word.
- **Decode:** the model writing its reply, one token at a time.
- **Q8_0 and Q4_K_M:** model files that store each weight in about 8 or 5 bits.
  Q4_K_M files are smaller but slightly less exact.
- **Ratio:** new speed divided by old speed. 2× is twice as fast; 1× is no change.
- **95% confidence interval (CI):** the range of true ratios that fit our
  measurements. A narrow range means a precise answer.

**The one rule you need:** if the whole range is above 1×, the new version is
faster. If the range includes 1×, we can't claim a difference.

### Why we ran old and new in turns

A busy computer can make any program look slow. We therefore ran old, new, old,
new, and compared each pair from the same round. Both versions met similar
conditions, so most of the disturbance cancels out in the ratio.

## 1. Faster prompts for 4-bit models

**Question.** Q4_K_M models read prompts about four times slower than Q8_0
(experiment 2). Can we fix that?

**What we did.** The old code unpacked the compressed weights again for every four
tokens, and handled part of the model one token at a time. The new code unpacks a
small block of weights once and reuses it for up to 128 tokens.

**Test.** Llama-3.2-1B, three rounds of old and new in turns, two measurements
per version in each round.

| Test | Speed-up | 95% CI | Each round | Verdict |
|---|---:|---:|---|---|
| Read 8 tokens | 1.97× | 1.37–2.83 | 1.74, 2.31, 1.91 | Faster |
| Read 128 tokens | **3.65×** | 3.58–3.72 | 3.66, 3.67, 3.62 | Faster |
| Read 512 tokens | **3.57×** | 3.12–4.09 | 3.74, 3.36, 3.62 | Faster |
| Write 32 tokens | 1.00× | 0.85–1.18 | 1.02, 1.06, 0.93 | No clear difference |

**Why we believe it**

- **The results don't overlap.** At 128 tokens, the old version's best run was
  119 tokens per second and the new version's worst was 384.
- **The control didn't move.** The same builds with a Q8_0 model, which this
  change wasn't aimed at, showed no clear difference in any of the four tests.
  The faster result isn't just the computer being less busy.
- **The answers stayed right.** Every token still matched llama.cpp in the
  real-model test.

**What we can't say.** Three rounds is a small number, and we didn't measure other
processors or the browser.

## 2. Is a smaller 4-bit model slower?

**Question.** The Q4_K_M file is 808 MB, against 1.32 GB for Q8_0. What does the
smaller size cost?

**Test.** Llama-3.2-1B, five rounds in turns, before the fix in experiment 1.
Below 1× means Q4_K_M was slower.

| Test | Q4_K_M speed against Q8_0 | 95% CI | Verdict |
|---|---:|---:|---|
| Read 128 tokens | 0.18× | 0.07–0.46 | Slower |
| Read 512 tokens | 0.25× | 0.21–0.29 | Slower |
| Write 64 tokens | 0.98× | 0.92–1.04 | No clear difference |

The 128-token range is wide because another program slowed one round to about a
fifth of normal. We kept that round rather than hiding it. The other four were
between 0.22× and 0.30×.

**Quality.** On six short texts (723 tokens), Q4_K_M chose the same top token as
Q8_0 91.6% of the time, and its perplexity was 2.3% worse (8.11 against 7.93;
lower is better). This is a quick check, not a full quality test.

## 3. Reading prompts in blocks

**Question.** The old code read the whole model from memory again for every few
tokens. Is it faster to keep a small piece of the model close by and use it for
many tokens?

**Test.** Two models and three prompt lengths, three rounds in turns.

| Model | Prompt | Speed-up | 95% CI |
|---|---:|---:|---:|
| SmolLM2-135M | 128 tokens | 2.4× | 1.6–3.5 |
| SmolLM2-135M | 512 tokens | 5.7× | 3.9–8.5 |
| SmolLM2-135M | 2,048 tokens | **11×** | 7–17 |
| Qwen3-0.6B | 128 tokens | 3.5× | 3.0–4.1 |
| Qwen3-0.6B | 512 tokens | 4.4× | 4.2–4.7 |
| Qwen3-0.6B | 2,048 tokens | **16×** | 12–22 |

**Why we believe it.** All 18 rounds were at least twice as fast, and every range
is well above 1×. The machine was very busy, which is why some ranges are wide.
These figures use the rounded ratios published in
[BENCHMARKS.md](../BENCHMARKS.md), because the raw samples weren't saved.

**In the browser** the gain was smaller, because it uses one processor core: the
first word came 1.4× sooner for 128 tokens and 2.8× sooner for 2,048 (two rounds,
SmolLM2-135M).

**An idea that failed.** For the browser version we first processed blocks of two
rows by four tokens. That was about 7% *slower* than the old code. Smaller
two-by-two blocks were 1.30–1.37× faster, so we kept those.

## 4. The slowdown that wasn't

**Question.** Our notes showed SmolLM2 dropping from about 175 to 54 tokens per
second between April and October. Did we break something?

**What we did.** We rebuilt the April, October and December versions and ran them
in turns on the same computer for four rounds. We also counted the processor
instructions each one used, which barely changes when a computer is busy.

| Version | Speed against April | 95% CI | Instructions against April |
|---|---:|---:|---:|
| October | 1.16× | 0.86–1.57 | 5.2% fewer |
| December | 1.20× | 0.81–1.78 | 4.8% fewer |

**Conclusion.** A real drop from 175 to 54 would show as 0.31×, far below both
ranges. The old numbers came from two different computers, so they were never
comparable. This is why we now test versions in turns on one machine.

**What we can't say.** Both ranges include 1×, so this doesn't show that newer
versions are faster either.

## 5. Remembering the conversation

**Question.** Each chat message used to make the model read the whole conversation
again. What if it kept what it had already read?

**Test.** Qwen3-0.6B with the browser package from npm (0.4.0), running under
Node.js. We asked a new question after a chat of one, two or four earlier
exchanges, ten rounds each, with and without memory in turns.

The computer was extremely busy, so we measured two things. *Work* is the processor
time used, which background programs barely affect. *Wait* is time on the clock.

| Chat so far | Prompt | Already read | Less work | 95% CI | Shorter wait | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| 1 exchange | 113 tokens | 90 | **4.5×** | 4.4–4.7 | 6.1× | 4.4–8.5 |
| 2 exchanges | 207 tokens | 184 | **7.8×** | 7.5–8.0 | 9.2× | 6.6–12.7 |
| 4 exchanges | 378 tokens | 355 | **13.5×** | 13.2–13.8 | 13.7× | 12.8–14.6 |

**In seconds,** after four exchanges the first word took 0.6 s with memory and
7.6 s without (medians, on the busy computer).

**Why we believe it**

- **The ranges are narrow** and far above 1×, in all 30 rounds.
- **The pattern fits the explanation.** With memory, the wait stays near half a
  second because only the new question is read. Without it, the wait grows with
  the chat.
- **The replies matched.** All 30 pairs started with the same eight tokens.

**A side effect.** Reusing earlier work changes rounding slightly. In an earlier
check, three tests with random tokens picked different words where the top choices
were almost tied.

**What we can't say.** This was one model on one computer. Experiment 15 repeats it
inside a browser page.

## 6. Same answers as llama.cpp

**Question.** Speed is worthless if the answers are wrong. Does Flare agree with
llama.cpp, a widely used engine we treat as the reference?

**Test.** We gave both the same model file and the same input, then compared the
chosen tokens.

| Test (Qwen3-0.6B Q8_0) | Match | 95% CI |
|---|---:|---:|
| Tokens over three short prompts | 22 of 22 | 85–100% |
| Multiple-choice decisions | 31 of 32 | 84–99% |

The one different decision was almost a tie between two choices. Tokens in the same
reply depend on each other, so treat the first range as optimistic.

**What this kind of check caught.** Comparing with outside references exposed bugs
that produced believable but wrong output. For example, 4-bit weights were read in
the wrong order, and a fast shortcut in the maths was inaccurate for Llama models.
Both are fixed, and CI now checks weight decoding against values from ggml, the
library behind llama.cpp.

## 7. Tool calling

**Question.** Can a small model choose the right tool, such as a calculator or a
weather lookup, and fill in the details?

**Test.** Qwen3-0.6B, 20 requests: 16 that need a tool and 4 that don't.

| Measure | Result | 95% CI |
|---|---:|---:|
| Called a tool in a valid format | 16 of 16 | 81–100% |
| Chose the right tool | 16 of 16 | 81–100% |
| Filled in the right details | 11 of 16 | 44–86% |
| Answered normally when no tool was needed | 4 of 4 | 51–100% |

**What it means.** The format was reliable but the details weren't, so an app
should check them before acting. Even 16 of 16 only shows that the true rate is
probably above about 80%, because 16 is a small test.

**No effect found.** Flare can force replies into a valid format. Here it changed
nothing, because the model already got the format right every time. Experiment 10
is the harder test.

## 8. 4-bit models in the browser engine

**Question.** On a Mac app, 4-bit models write as fast as 8-bit ones (experiment 2).
Is that also true in the browser engine?

**Test.** Qwen3-0.6B, npm package 0.4.0 under Node.js, ten rounds in turns: read 64
tokens, then write 16. As in experiment 5, we measured processor time because the
computer was very busy. Below 1× means 4-bit was slower.

| Test | 4-bit speed against 8-bit | 95% CI | Verdict |
|---|---:|---:|---|
| Read 64 tokens | 0.46× | 0.45–0.47 | Slower |
| Write 16 tokens | **0.31×** | 0.30–0.32 | Slower |
| Memory used | 1.49 GiB against 2.10 GiB | | 29% less |

**What it means.** We expected them to be equal, and they aren't. The likely reason
is that some 4-bit steps have fast code for Mac processors but only basic code
for browsers. Experiment 9 confirms it for one of those steps.

**When 4-bit is still the right choice.** Memory can decide it. Llama-3.2-1B in
8-bit crashes in the browser engine, because it needs more than the 4 GB limit. In
4-bit it loads. The SDK used to find this out only after downloading 1.3 GB. It now
checks first, and its verdict matched what really happened in six test loads.

**What we can't say.** We made the 4-bit file from the 8-bit one, so this measures
speed, not quality.

## 9. Faster 4-bit models in the browser engine

**Question.** A "4-bit" file is really a mix. About a third of our Qwen3-0.6B file,
including the table read for every written token, is stored in a 6-bit format called
Q6_K. The browser engine handled Q6_K one number at a time. Does handling 16 at a
time fix the slowness?

**Test.** The same 4-bit file on the engine before and after the change, ten rounds
in turns, with the same work and processor-time clock as experiment 8. Above 1×
means the new engine was faster.

| Test | New speed against old | 95% CI | Verdict |
|---|---:|---:|---|
| Read 64 tokens | **1.91×** | 1.87–1.95 | Faster |
| Write 16 tokens | **1.87×** | 1.84–1.91 | Faster |

**Are the answers the same?** Nearly always. On three real questions of 40 tokens
each, two answers were identical, and the third changed at its 33rd token. The cause
is rounding: the new code adds the same numbers in another order when it reads
several tokens together. The old engine also changes that answer when it reads the
same prompt one token at a time. Read that way, old and new match on all 120 tokens.

**Second step.** We then rewrote the code for the main 4-bit format, Q4_K. The old
code added up the same input numbers again for every row, and the new code does it
once. Writing became another **1.36×** faster (1.34–1.38). Reading stayed the same
(0.98–1.01), as expected, because it doesn't use this code. On the same three
questions two answers were again identical, and the third changed at its 29th token,
also from rounding.

**Where 4-bit stands now**, against the 8-bit model, over ten more rounds:

| Test | Before | After both steps | 95% CI |
|---|---:|---:|---:|
| Read 64 tokens | 0.46× | **0.91×** | 0.90–0.91 |
| Write 16 tokens | 0.31× | **0.80×** | 0.78–0.81 |

So 4-bit is still a little slower than 8-bit in the browser engine, and uses 29% less
memory.

## 10. Harder tool calls

**Question.** Experiment 7 was too easy to show whether forcing a valid format
helps. Does it help when the details are nested, the request paraphrases the
allowed values ("top secret" for `confidential`), and the reply is partly random,
as in a normal chat?

**Test.** Qwen3-0.6B, 12 requests that each need one tool. Each ran with 10 random
seeds at two settings, with and without the format rules: 480 replies. Both sides
of a pair had the same prompt and the same random numbers.

- *Recommended:* the settings Qwen suggests (temperature 0.7, top-p 0.8, top-k 20).
- *Plain:* the model's own probabilities (temperature 1), so more varied replies.

The model tried to call a tool in 220 of 240 replies on each side. In the other 20,
all for the same request, it answered in text instead.

| Attempted calls an app could use | With the rules | Without |
|---|---:|---:|
| Recommended settings | 110 of 110 | 107 of 110 |
| Plain settings | 110 of 110 | 96 of 110 |
| Both | **220 of 220 (98–100%)** | **203 of 220 (88–95%)** |

| All the details right, of all replies | With the rules | Without |
|---|---:|---:|
| Both settings | 57 of 240 (19–30%) | 54 of 240 (18–28%) |

**Why the free calls failed.** Most missed a closing bracket. Others left out a
required field, invented a value that isn't on the list (`urgent`), or wrote
`60 * 60` where a number belongs.

**How sure are we?** In 17 pairs only the rules gave a usable call; the opposite
never happened. Seeds of one request resemble each other, so the fairer count is
by request: 6 of 12 requests had such failures, all in the same direction. Chance
alone would do that about 3% of the time (sign test). At the recommended settings
alone, 3 failures are too few to claim a difference.

**What it means.** The rules remove a real failure. They do not make the model
understand better: three quarters of replies still had a wrong detail, such as
`3600` minutes for one hour, or an invented address for an order to pick up. Apps
should check the values, or ask the user to confirm them.

**Limits.** One small model and 12 requests written by us. The percentages
describe this set, not tool calling in general.

## 11. Qwen3 on the GPU

**Question.** Qwen3 used to run only on the CPU in browsers. Is the GPU faster?
The same change ([#597](https://github.com/sauravpanda/flarellm/pull/597)) gave
every model a new way to write on the GPU, so did it help SmolLM2 too?

**Test.** Chromium on an Apple M1 Max, a 128-token prompt and a 32-token reply.
Ten rounds, with the order reversed every other round. Each measurement loaded the
model afresh and ran one warm-up reply first.

| Qwen3-0.6B | CPU | GPU | GPU against CPU | 95% CI |
|---|---:|---:|---:|---:|
| Wait for the first word | 3.7 s | 0.19 s | **19.3× sooner** | 19.1–19.6 |
| Writing | 22.9 tokens/s | 47.0 tokens/s | **2.07× faster** | 2.04–2.10 |

| SmolLM2-135M on the GPU | Before | After | After against before | 95% CI |
|---|---:|---:|---:|---:|
| Wait for the first word | 59 ms | 84 ms | **0.69×, slower** | 0.63–0.76 |
| Writing | 30.2 tokens/s | 55.3 tokens/s | **1.85× faster** | 1.75–1.96 |

**What got worse.** SmolLM2's first word comes about 25 ms later, in all ten
rounds. In a separate check with 2-token replies between prompts, two of three
rounds showed no delay. That fits the GPU lowering its clock while it writes with
less work, but we haven't confirmed it. For a 32-token reply the faster writing
saves far more than the delay costs (about 480 ms).

**What it means.** Use the GPU for Qwen3 where there is one. For very small models
it is less clear: in two earlier runs, SmolLM2 wrote faster on the CPU (about 90
tokens/s) than on the GPU. Experiment 12 tests that properly.

**Limits.** One Mac with an Apple GPU, one prompt length and short replies, while
other programs were running: trust the ratios more than the speeds. Before these
rounds, one Qwen3 GPU run wrote at only 19 tokens/s. It didn't happen again in the
ten rounds, and we don't know the cause.

## 12. GPU or CPU for a very small model

**Questions.** Experiment 11 left two. Does SmolLM2-135M do better on the GPU or
the CPU? And why did its first word come later after the change?

**Test.** Same Mac, browser and 128-token prompt as experiment 11, ten rounds with
three replies each.

| SmolLM2-135M, 32-token replies | CPU | GPU | GPU against CPU | 95% CI |
|---|---:|---:|---:|---:|
| Wait for the first word | 684 ms | 88 ms | **7.7× sooner** | 7.5–7.9 |
| Writing | 92.1 tokens/s | 57.6 tokens/s | **0.63×, slower** | 0.61–0.65 |
| Whole reply | 1,021 ms | 624 ms | **1.65× faster** | 1.60–1.70 |

From these speeds, the CPU catches up at roughly 90 tokens. We calculated that; we
didn't test longer replies.

**The delay.** With 2-token replies, the first word took 58 ms with the new code
and 57 ms with the old: no clear difference (0.95×, 95% CI 0.88–1.02). With
32-token replies the new code took 88 ms. So reading the prompt is not slower in
itself; the delay appears after a longer reply. The GPU lowering its clock while it
writes would explain that, but we didn't measure the clock.

**What it means.** With a prompt like this, choose the GPU for short answers from a
very small model, and the CPU for long ones. Qwen3-0.6B is better on the GPU for both.

*Since then:* experiments 16 and 17 made the GPU faster than the CPU at writing too.

**Limits.** As in experiment 11. One round was replaced: both GPU runs of the new
code in it stopped while saving the model, because the browser reported that its
storage was full. We don't know why; the GPU was not involved.

## 13. 4-bit models in a real browser page

**Question.** Experiments 8 and 9 ran the browser engine under Node.js. Do their
results hold in Chromium, and how does a 4-bit model do on the GPU?

**Test.** Qwen3-0.6B in 8-bit (Q8_0) and 4-bit (Q4_K_M), a 128-token prompt and a
32-token reply, ten rounds on the same Mac.

| | 8-bit, CPU | 4-bit, CPU | 8-bit, GPU | 4-bit, GPU |
|---|---:|---:|---:|---:|
| Wait for the first word | 3.60 s | 3.45 s | 188 ms | **144 ms** |
| Writing, tokens/s | 23.2 | 18.7 | **48.0** | 41.5 |
| Whole reply | 4.93 s | 5.10 s | **0.83 s** | 0.89 s |
| Engine memory (WASM heap) | 2.12 GiB | **1.49 GiB** | 2.12 GiB | **1.49 GiB** |
| Browser's peak memory, above idle | 3.46 GiB | **2.38 GiB** | 4.50 GiB | **2.96 GiB** |

| 4-bit against 8-bit | CPU | 95% CI | GPU | 95% CI |
|---|---:|---:|---:|---:|
| First word | 1.05× sooner | 1.04–1.05 | **1.31× sooner** | 1.30–1.31 |
| Writing | 0.81×, slower | 0.80–0.81 | 0.86×, slower | 0.85–0.87 |

**What it means.** The Node.js result holds: there, writing was at 0.80×. For a
4-bit model the GPU matters as much as for an 8-bit one: the first word comes 24×
sooner than on the CPU, and it writes 2.2× faster. The 4-bit file needs about a
third less memory for a small loss in writing speed, so it is a good choice where
memory is tight.

**Limits.** One Mac, one prompt length and short replies. We made the 4-bit file
from the 8-bit one, so this says nothing about answer quality. One round was
replaced because the browser again reported full storage while saving the model, as
in experiment 12, this time in a CPU run.

## 14. GPU against CPU by prompt length

**Question.** Starting work on a GPU has a fixed cost. Are very short prompts still
faster there, and does the lead grow with length?

**Test.** Chromium on the same Mac, prompts of 16, 64 and 256 tokens, ten rounds.
The table shows the wait for the first word.

| Model | Prompt | CPU | GPU | GPU against CPU | 95% CI |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 16 tokens | 312 ms | 28 ms | **10.8×** | 10.3–11.2 |
| Qwen3-0.6B | 64 tokens | 1.75 s | 98 ms | **17.1×** | 16.0–18.3 |
| Qwen3-0.6B | 256 tokens | 7.79 s | 371 ms | **21.4×** | 20.8–22.0 |
| SmolLM2-135M | 16 tokens | 84 ms | 20 ms | **4.2×** | 4.0–4.3 |
| SmolLM2-135M | 64 tokens | 348 ms | 63 ms | **5.6×** | 4.9–6.3 |
| SmolLM2-135M | 256 tokens | 1.49 s | 134 ms | **11.0×** | 9.9–12.2 |

**What it means.** The GPU wins at every length we tried, and by more for longer
prompts. We found no length at which the CPU starts sooner.

**Limits.** One Mac, whose GPU is strong for a laptop. The browser runs the CPU
version on one core. A small or old GPU could give a different answer.

## 15. Remembering the conversation in a real page

**Question.** Does experiment 5 hold in Chromium, and is it still worth it on the
GPU, where reading is already fast?

**Test.** The same chats as experiment 5 with Qwen3-0.6B, through the public SDK.
Ten rounds each, with and without memory in turns. The wait for the first word:

| Chat so far | Prompt | CPU without | CPU with | Sooner | GPU without | GPU with | Sooner |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 exchange | 113 tokens | 3.3 s | 0.59 s | **5.7×** (5.6–5.8) | 163 ms | 50 ms | **3.3×** (3.3–3.3) |
| 2 exchanges | 207 tokens | 6.5 s | 0.61 s | **10.5×** (10.2–10.8) | 298 ms | 54 ms | **5.5×** (5.5–5.6) |
| 4 exchanges | 378 tokens | 11.8 s | 0.63 s | **18.8×** (18.5–19.1) | 567 ms | 61 ms | **9.3×** (9.2–9.4) |

**What it means.** With memory, the wait hardly grows with the chat on either
device. With both the GPU and memory, the first word of a fifth message takes about
0.06 s, against 11.8 s with neither.

**Were the replies the same?** On the GPU, all 30 pairs were. On the CPU, 28 of 30
were; two differed from the second and the fourth token on. The model picks the
word with the highest score, and in one of the two the best two were almost tied.
In the other they were not that close, so we looked further: just cutting the
prompt into different chunks moved the gap between them from 0.01 to 0.37, with or
without memory. The SDK sizes its chunks by time, so on the CPU a close choice can
go either way between runs, even at temperature 0. We didn't reproduce the exact
split, so this is the likely cause, not a proven one.

*Fixed since:* the engine now always cuts CPU prompts in groups of four tokens, so the
chunk size no longer changes the scores. Ten rounds showed no slowdown (0.997–1.007×
at 113 tokens). Reusing the chat can still round differently from reading it again.

**Limits.** One model on one Mac, and 8-token replies.

## 16. Why very small models wrote slowly on the GPU

**Question.** In experiment 12, SmolLM2 wrote at 0.63× of the CPU's speed on the GPU.
Where does the time go?

**What we found.** One token takes 512 separate GPU steps. Sending them to the GPU took
about 1 ms of 12. Most of the rest went on multiplying by the model's weights, and there
the GPU was mostly idle: a table three times smaller took almost as long (47 against
52 µs). The code was made for prompts. It worked on four tokens at a time, so for one
token it threw away three quarters of the work, and it split each row only four ways,
so each step had to wait for a few long chains of sums.

**The change.** A second version of that code for one token, with each row split 16 ways.

**Test.** Chromium on the M1 Max, a 128-token prompt and a 32-token reply, ten rounds with
three replies each, in alternating order.

| Writing on the GPU | Before | After | After against before | 95% CI |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 58.4 tokens/s | 86.0 tokens/s | **1.43× faster** | 1.33–1.54 |
| Qwen3-0.6B, 8-bit | 48.2 tokens/s | 64.9 tokens/s | **1.34× faster** | 1.32–1.35 |
| Qwen3-0.6B, 4-bit | 41.7 tokens/s | 64.9 tokens/s | **1.56× faster** | 1.55–1.57 |

Whole replies came 1.33×, 1.20× and 1.38× sooner. On the GPU, 4-bit Qwen3 now writes as
fast as 8-bit (1.00×, 95% CI 0.99–1.01); in experiment 13 it was 0.86×.

**Against the CPU.** SmolLM2 on the GPU now writes at 0.91× of the CPU's speed (95% CI
0.86–0.95), and its first word still comes 6.6× sooner. From these speeds, the CPU
catches up only after roughly 700 tokens. We calculated that; we didn't test it.

**What got worse.** In these rounds the first word came later: 0.86× to 0.89× the speed,
or 11 to 26 ms. A separate check shows when, in median ms before → after:

| What came just before | SmolLM2 | Qwen3, 8-bit | Qwen3, 4-bit |
|---|---:|---:|---:|
| A 32-token reply | 80 → 102 | 202 → 226 | 152 → 195 |
| A 32-token reply and a 1.5-second pause | 110 → 110 | 238 → 237 | 201 → 200 |
| A 2-token reply | 60 → 76 | 199 → 198 | 152 → 151 |

So Qwen3's delay appears only when a prompt follows a longer reply at once. After a pause,
as in a normal chat, old and new are equal. SmolLM2's times jump between about 60 and 80 ms
after a short reply, so ten samples can't settle that case. A GPU that lowers its clock
when it has less to do would explain all this, but we didn't measure the clock.

**Were the replies the same?** Yes, for all 32 tokens of ten prompts on each model.

**Limits.** One Mac with an Apple GPU, which was also doing other work. Other GPUs may
gain more or less.

## 17. Skipping repeated setup on the GPU

**Question.** For every token, the engine told the GPU which data each of its 512 steps
uses, although that never changes while writing. Does it help to say it only once?

**The change.** The engine keeps these descriptions ("bind groups") and uses one again
only if it names exactly the same data.

**Test.** Chromium on the M1 Max, ten rounds with three 32-token replies each, in
alternating order. All versions stayed loaded side by side in one browser, in place of a
fresh browser each time. Compare the ratios, not the speeds, with earlier experiments.

| Writing on the GPU | Before | After | After against before | 95% CI |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 102.9 tokens/s | 122.5 tokens/s | **1.21× faster** | 1.17–1.26 |
| Qwen3-0.6B, 8-bit | 68.9 tokens/s | 77.5 tokens/s | **1.13× faster** | 1.12–1.13 |
| Qwen3-0.6B, 4-bit | 70.2 tokens/s | 78.9 tokens/s | **1.13× faster** | 1.12–1.14 |

The first word took about as long as before: 1.04× (0.95–1.15) for SmolLM2, and 0.99×
(0.99–1.00) and 0.98× (0.97–1.00) for Qwen3, about 1 ms.

| SmolLM2-135M, 117-token prompt | CPU | GPU | GPU against CPU | 95% CI |
|---|---:|---:|---:|---:|
| Wait for the first word | 583 ms | 54 ms | **10.9× sooner** | 10.8–11.0 |
| Writing | 93.8 tokens/s | 122.5 tokens/s | **1.31× faster** | 1.29–1.32 |

**What it means.** On this Mac the GPU is now faster at both, for every model we tried.
This replaces the advice in experiment 12.

**Were the replies the same?** Before and after: all 30 for each model. SmolLM2 on the
CPU gave the same 32 tokens as on the GPU in 16 of 30. The two round differently, which
can change a close choice; the version before this change differed just as often.

**Limits.** As in experiment 16.

## 18. A 3-billion-parameter model in the browser

**Question.** Can the released Granite 4.2 3B (Q4_K_M, a 2.2 GB file) run in a browser,
give the right answers, and be fast enough to use?

**Test.** Chromium on the same Mac. First we compared greedy answers to five questions
with llama.cpp, token by token. Then the CPU and GPU took turns for ten rounds, each with
a 128-token prompt and 12 generated tokens.

| Granite 4.2 3B, 128-token prompt | CPU | GPU | GPU against CPU | 95% CI |
|---|---:|---:|---:|---:|
| Wait for the first word | 15.5 s | 1.0 s | **13.6× sooner** | 10.9–17.0 |
| Writing | 3.1 tokens/s | 33.2 tokens/s | **10.7× faster** | 10.5–10.9 |

**Were the answers right?** On the CPU all 147 tokens match llama.cpp. On the GPU 133 of
the 134 compared match. The other is a near-tie between "when" and "our", and we stopped
comparing that answer there. Both versions of the sentence make sense.

**What it means.** On a strong laptop GPU the model answers faster than most people read.
On the CPU it works, but 15 seconds before the first word is too slow for chat.

**Limits.** One busy Mac and one browser. Three GPU rounds waited 1.6 to 2.0 seconds for
the first word instead of about 0.9, which is why that range is wide. The page needs 2.8 GB
of WASM memory plus about 1.9 GB on the GPU, so phones and small laptops may not manage it.

## 19. Four more released models in the browser

**Question.** Do the released Qwen3.5, LFM3, Nanbeige and Gemma 4 models give the right
answers in a browser, and how fast are they? Until now we had tried only tiny test models.

**Test.** Chromium on the same Mac, with the public model files. Each model answered six
prompts, up to 64 tokens each, and we compared every token with llama.cpp until the first
difference. Then the versions took turns for ten rounds, each with a 128-token prompt and 12
generated tokens.

| Model | First word, CPU | First word, GPU | GPU against CPU (95% CI) | Writing, CPU | Writing, GPU | GPU against CPU (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5 0.8B Q8_0 | 2.8 s | 0.27 s | **10.8×** (10.1–11.4) | 17.9 tokens/s | 70.7 tokens/s | **3.9×** (3.9–4.0) |
| LFM3 1.7B Q4_K_M | 7.2 s | 0.43 s | **16.9×** (16.4–17.4) | 6.3 tokens/s | 54.2 tokens/s | **8.6×** (8.5–8.7) |
| Nanbeige 4.3 3B Q4_K_M | 29.5 s | 2.1 s | **13.8×** (13.6–14.0) | 1.7 tokens/s | 16.3 tokens/s | **9.8×** (9.6–9.9) |

Gemma 4 E2B runs only on the CPU. At first it was very slow, because the browser had no
fast code for its 4-bit format (Q4_0). We added that code and compared it with 0.6.0:

| Gemma 4 E2B Q4_0, CPU | 0.6.0 | New code | Speed-up | 95% CI |
|---|---:|---:|---:|---:|
| Wait for the first word | 32.3 s | 6.7 s | **4.9× sooner** | 4.7–5.1 |
| Writing | 1.2 tokens/s | 5.3 tokens/s | **4.4× faster** | 4.2–4.6 |

**Were the answers right?** Yes. Where a token differs, llama.cpp's own two best choices were
almost equally likely, so tiny rounding differences decide.

| Model | GPU against llama.cpp on the GPU | CPU against llama.cpp on the CPU |
|---|---:|---:|
| Qwen3.5 0.8B | 255 of 255 | 141 of 144 |
| LFM3 1.7B | 276 of 277 | 156 of 159 |
| Nanbeige 4.3 3B | 259 of 260 | 281 of 282 |
| Gemma 4 E2B | not supported then (see experiment 20) | 215 of 217, the same with the old and new code |

We compare like with like because llama.cpp rounds more on the CPU than on the GPU. Our GPU
answers against its CPU differ a little more often: the widest near-tie there is 0.20 in
log-probability, while against its GPU none is wider than 0.03.

**What it means.** Qwen3.5 and LFM3 are comfortable on this laptop's GPU. Nanbeige is usable
there, but not on the CPU. Gemma 4 is now usable for short prompts; it needed GPU support to
feel quick, which experiment 20 tests.

**Limits.** One busy Mac, one browser and six prompts per model. Page memory (WASM) with a
1,024-token context was 0.9 to 1.1 GB for Qwen3.5, 1.2 to 1.4 GB for LFM3, 3.3 to 3.7 GB for
Nanbeige and 1.7 GB for Gemma 4. Nanbeige is close to the 4 GiB limit.

## 20. Gemma 4 on the GPU in the browser

**Question.** Gemma 4 E2B now runs on the GPU. Does it still give the right answers, and how
much faster is it than on the CPU?

**Test.** Chromium on the same Mac, with the released 2.8 GB Q4_0 file. As in experiment 19,
the model answered six prompts and we compared every token with llama.cpp. Then the CPU and
the GPU took turns for ten rounds, each with a 128-token prompt and 12 generated tokens.

| Gemma 4 E2B Q4_0 | CPU | GPU | Speed-up | 95% CI |
|---|---:|---:|---:|---:|
| Wait for the first word | 6.5 s | 0.23 s | **29× sooner** | 27–31 |
| Writing | 5.4 tokens/s | 34.9 tokens/s | **6.5× faster** | 6.4–6.7 |

**Were the answers right?** Yes. All 267 tokens match llama.cpp on the GPU. The CPU and the
GPU also wrote the same 12 tokens in every round.

**What it means.** Gemma 4 went from slow to comfortable on this laptop: the first word is
almost immediate, and it writes faster than most people read.

**Limits.** One Mac in normal use, one browser and six prompts. The page used 2.0 GB of WASM
memory, against 1.7 GB on the CPU, plus about 1.5 GB of weights on the GPU. The rest of
the file, a 1.3 GB table, stays on disk and is read a little at a time.

## 21. Q4_0 files of other models in the browser

**Question.** We used to refuse Q4_0, a common 4-bit format, in browsers for every model but
Gemma 4, because of a [reported crash](https://github.com/sauravpanda/flarellm/issues/529).
Does it work now?

**Test.** We made Q4_0 files of four models from their 8-bit files with llama.cpp's own
tool. In Chromium, each answered six prompts and we compared every token with llama.cpp. For
two of them the CPU and the GPU then took turns for ten rounds, each with a 128-token prompt
and 12 generated tokens.

| Q4_0 file | Measure | CPU | GPU | Speed-up | 95% CI |
|---|---|---:|---:|---:|---:|
| Llama 3.2 1B | Wait for the first word | 10.1 s | 0.20 s | **50× sooner** | 46–53 |
| Llama 3.2 1B | Writing | 10.3 tokens/s | 97.7 tokens/s | **9.5× faster** | 9.3–9.6 |
| Qwen3 0.6B | Wait for the first word | 4.8 s | 0.11 s | **43× sooner** | 38–49 |
| Qwen3 0.6B | Writing | 20.2 tokens/s | 92.3 tokens/s | **4.6× faster** | 4.5–4.6 |

**Were the answers right?** Nothing crashed. On the GPU all 913 tokens match llama.cpp
(SmolLM2 360M, Qwen3 0.6B, Llama 3.2 1B and Qwen3.5 0.8B). The CPU sometimes picks another
word when two are almost equally likely. That is rounding: its largest error in
log-probability is 0.37, against 0.61 for the 8-bit files that we already
supported, and 0.42 between llama.cpp's own CPU and GPU answers.

**What it means.** Q4_0 now loads in browsers. It suits the GPU, where Llama 3.2 1B wrote about
98 tokens/s, against 77 for Q4_K_M and 60 for Q8_0. On the CPU those two
read the 128-token prompt in 4.7 s and 4.3 s, less than half the time. Experiment 22 closed that gap.

**Limits.** One Mac in normal use, one browser and six prompts per model. The files are our own
conversions, not downloads. The comparison with Q4_K_M and Q8_0 has three rounds, not
in turns, so treat it as a guide.

## 22. Faster Q4_0 prompts on the CPU

**Question.** Experiment 21 found that the CPU takes twice as long to read a Q4_0 prompt as a
Q8_0 or Q4_K_M one. Can we close that gap?

**What we changed.** The other formats read a prompt in blocks, several tokens at a time
(experiment 3). Q4_0 still went one token at a time. Now it uses the same block code: each
piece of the model is unpacked to 8 bits once, then used for many tokens.

**Test.** Old and new took turns for ten rounds, each with a 128-token prompt. Llama and Qwen3
ran on the browser engine in Node.js, and Gemma 4 in Chromium. "Native" is the program outside
a browser, with 8 threads.

| Model | Where | Old | New | Speed-up | 95% CI |
|---|---|---:|---:|---:|---:|
| Llama 3.2 1B | Browser engine | 10.0 s | 4.4 s | **2.29×** | 2.29–2.30 |
| Qwen3 0.6B | Browser engine | 4.8 s | 2.3 s | **2.11×** | 2.10–2.12 |
| Gemma 4 E2B | Chromium | 6.4 s | 3.2 s | **2.00×** | 1.99–2.01 |
| Llama 3.2 1B | Native | 74 tokens/s | 441 tokens/s | **5.99×** | 5.81–6.17 |

**Were the answers right?** Old and new wrote the same tokens in every browser-engine round.
Against llama.cpp on the CPU, the new code's largest error in log-probability is 0.34 (Llama),
0.48 (Qwen3) and 0.21 (Gemma 4); the old code's was 0.44, 0.49 and 0.25. Some answers still
part ways where two words are almost equally likely, and which ones do can change between
versions.

**What it means.** On the CPU, Llama's Q4_0 file now reads this prompt in 4.4 s, close to
Q8_0 (4.3 s) and Q4_K_M (4.7 s) in experiment 21. The GPU is still far quicker, at 0.2 s.

**Limits.** One Mac in normal use. Writing didn't get faster: Llama and Qwen3 wrote about 1%
slower in the browser engine (0.99×, 0.98–1.00), Gemma 4 and native showed no clear change. We didn't look
for the cause of that 1%. The comparison with Q8_0 and Q4_K_M is with an earlier run, not in turns.

## How the statistics work

1. In each round we take the median speed of each version and divide new by old.
2. We average the rounds' ratios with a geometric mean, the right average for
   ratios: 2× and 0.5× average to 1×, no change.
3. The range is a 95% interval from Student's t, calculated on the logarithms of
   the ratios. It allows for having only a few rounds.
4. For pass rates such as 11 of 16, we use the Wilson interval, which works for
   small tests.

**Limits of this method**

- Three to five rounds is few (experiments 5, 8, 9 and 11 to 22 have ten). The method assumes that the rounds vary in a
  regular, bell-shaped way, which so few can't confirm.
- We calculated many ranges. With 95% intervals, about 1 in 20 would miss the true
  value by chance, so a result close to 1× deserves caution. The speed-ups in
  experiments 1 and 3 are far from it.
- The median ratios in [BENCHMARKS.md](../BENCHMARKS.md) differ slightly from
  these, because that page doesn't average round by round.
- The results describe one computer, not every device.

## What to test next

1. Record a clean baseline on an idle machine, with at least 10 rounds.
2. Test tool calling with a larger model, to see whether the details improve.
3. Test other hardware: newer Macs, Windows and Linux PCs, and phones.

## Where the data is

| Experiment | Source |
|---|---|
| 1 | [`2026-12-24-apple-m1-max-q4km-prefill.json`](../benchmarks/native/2026-12-24-apple-m1-max-q4km-prefill.json) |
| 2 | [`2026-12-23-apple-m1-max-llama32-q4km.json`](../benchmarks/native/2026-12-23-apple-m1-max-llama32-q4km.json) |
| 3 | [BENCHMARKS.md](../BENCHMARKS.md), "CPU prefill: blocked GEMM and tiled attention" |
| 4 | [`2026-12-19-smollm2-apr-vs-oct.json`](../benchmarks/regression/2026-12-19-smollm2-apr-vs-oct.json) |
| 5 | [`2026-12-25-apple-m1-max-reuse-ttft.json`](../benchmarks/browser/2026-12-25-apple-m1-max-reuse-ttft.json), from [`reuse_ttft.mjs`](../benchmarks/reuse_ttft.mjs) |
| 6 | [QWEN3.md](../QWEN3.md), "Reference results", and [BENCHMARKS.md](../BENCHMARKS.md) |
| 7 | [TOOLS.md](../TOOLS.md#evaluation) and [`evaluations/tools/`](../evaluations/tools/) |
| 8 | [`2026-12-25-apple-m1-max-qwen3-wasm-q4km.json`](../benchmarks/browser/2026-12-25-apple-m1-max-qwen3-wasm-q4km.json), from [`wasm_quant_ab.mjs`](../benchmarks/wasm_quant_ab.mjs) |
| 9 | [`2026-12-25-apple-m1-max-qwen3-wasm-q6k-kernel.json`](../benchmarks/browser/2026-12-25-apple-m1-max-qwen3-wasm-q6k-kernel.json), [`…-q4k-kernel.json`](../benchmarks/browser/2026-12-25-apple-m1-max-qwen3-wasm-q4k-kernel.json) and [`…-q4km-after.json`](../benchmarks/browser/2026-12-25-apple-m1-max-qwen3-wasm-q4km-after.json), from the same script |
| 10 | [`results-hard-qwen3-0.6b-q8_0.json`](../evaluations/tools/results-hard-qwen3-0.6b-q8_0.json), from [`qwen3_tool_sampling.rs`](../flare-server/tests/qwen3_tool_sampling.rs) |
| 11 | [`2026-12-25-apple-m1-max-qwen3-webgpu.json`](../benchmarks/browser/2026-12-25-apple-m1-max-qwen3-webgpu.json), from `flare-web/tests/browser/run.mjs --bench` |
| 12 | [`2026-12-25-apple-m1-max-smollm2-gpu-cpu.json`](../benchmarks/browser/2026-12-25-apple-m1-max-smollm2-gpu-cpu.json), same tool |
| 13 | [`2026-12-25-apple-m1-max-qwen3-chromium-q4km.json`](../benchmarks/browser/2026-12-25-apple-m1-max-qwen3-chromium-q4km.json), same tool |
| 14 | [`2026-12-25-apple-m1-max-chromium-prompt-lengths.json`](../benchmarks/browser/2026-12-25-apple-m1-max-chromium-prompt-lengths.json), same tool |
| 15 | [`2026-12-25-apple-m1-max-qwen3-chromium-reuse.json`](../benchmarks/browser/2026-12-25-apple-m1-max-qwen3-chromium-reuse.json), from [`reuse_browser.mjs`](../benchmarks/reuse_browser.mjs) |
| 16 | [`2026-12-25-apple-m1-max-gpu-one-token-kernels.json`](../benchmarks/browser/2026-12-25-apple-m1-max-gpu-one-token-kernels.json), from the same tool as 11, plus a separate check of the delay |
| 17 | [`2026-12-25-apple-m1-max-gpu-bind-group-reuse.json`](../benchmarks/browser/2026-12-25-apple-m1-max-gpu-bind-group-reuse.json), from [`compare_browser.mjs`](../benchmarks/compare_browser.mjs) |
| 18 | [`2026-12-25-apple-m1-max-granite-3b-chromium.json`](../benchmarks/browser/2026-12-25-apple-m1-max-granite-3b-chromium.json), from [`granite_browser.mjs`](../benchmarks/granite_browser.mjs) |
| 19 | [`2026-12-25-apple-m1-max-real-models-chromium.json`](../benchmarks/browser/2026-12-25-apple-m1-max-real-models-chromium.json), from [`real_model_browser.mjs`](../benchmarks/real_model_browser.mjs) |
| 20 | [`2026-12-26-apple-m1-max-gemma4-webgpu.json`](../benchmarks/browser/2026-12-26-apple-m1-max-gemma4-webgpu.json), from [`real_model_browser.mjs`](../benchmarks/real_model_browser.mjs) |
| 21 | [`2026-12-27-apple-m1-max-q4-0-chromium.json`](../benchmarks/browser/2026-12-27-apple-m1-max-q4-0-chromium.json), same tool as 20 |
| 22 | [`2026-12-28-apple-m1-max-q4-0-cpu-prefill.json`](../benchmarks/browser/2026-12-28-apple-m1-max-q4-0-cpu-prefill.json), from the tools of 8 and 20, and `flare-bench` |
