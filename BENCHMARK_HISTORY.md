# Benchmark History

Performance log for Flare LLM. Each entry is a snapshot at a specific commit.
Baseline model: SmolLM2-135M-Instruct Q8_0 (138MB, 30 layers, dim=576).

---

### 2026-04-09 (historical) — `b6f341a` Initial working inference

**Hardware:** Apple M5 Pro, ARM64 (scalar)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Notes:** First working end-to-end inference. Naive scalar matvec.

| Metric | tok/s |
|---|---|
| Decode (estimated) | ~19 |
| Sustained (estimated) | ~19 |

### 2026-04-09 (historical) — `8aff56f` Optimize forward pass (4-wide unrolling)

**Hardware:** Apple M5 Pro, ARM64 (scalar, 4-wide unroll)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Notes:** Added 4-wide manual unrolling to matvec. +53% improvement.

| Metric | tok/s |
|---|---|
| Decode (estimated) | ~29 |
| Sustained (estimated) | ~29 |

### 2026-04-10 (historical) — `58eb62b` ARM NEON SIMD matvec

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Notes:** ARM NEON intrinsics with 4-way accumulator. 4.4x over scalar.

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 126 |
| Decode (256 tok) | 102 |
| Sustained (512 tok) | **93.7** |

### 2026-04-09 19:30 — `ac3a913 Add real e2e benchmark with SmolLM2-135M baseline (#64)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.25s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 123.8 |
| Decode (64 tok) | 120.4 |
| Decode (256 tok) | 107.3 |
| Sustained (512 tok) | **93.1** |

### 2026-04-09 20:13 — `7c9cede Add benchmark history log with --log flag (#65)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 123.6 |
| Decode (64 tok) | 120.2 |
| Decode (256 tok) | 106.8 |
| Sustained (512 tok) | **78.9** |

### 2026-04-09 20:39 — `cd1225a Cache GPU compute pipelines to avoid per-call shader comp...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 121.3 |
| Decode (64 tok) | 121.1 |
| Decode (256 tok) | 110.5 |
| Sustained (512 tok) | **93.9** |

### 2026-04-09 20:40 — `cd1225a Cache GPU compute pipelines to avoid per-call shader comp...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.87s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 13.7 |
| Decode (64 tok) | 13.4 |
| Decode (256 tok) | 12.4 |
| Sustained (512 tok) | **12.5** |

### 2026-04-09 20:54 — `f468210 Cache RoPE cos/sin tables per call (#77)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 141.1 |
| Decode (64 tok) | 133.2 |
| Decode (256 tok) | 112.9 |
| Sustained (512 tok) | **93.9** |

### 2026-04-09 20:55 — `f468210 Cache RoPE cos/sin tables per call (#77)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.90s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 18.4 |
| Decode (64 tok) | 22.7 |
| Decode (256 tok) | 23.1 |
| Sustained (512 tok) | **20.2** |

### 2026-04-13 12:34 — `46b0840 Add doc-tests for flare-core public API (closes #362) (#365)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 148.4 |
| Decode (64 tok) | 143.6 |
| Decode (256 tok) | 117.5 |
| Sustained (512 tok) | **111.2** |

### 2026-04-13 12:34 — `46b0840 Add doc-tests for flare-core public API (closes #362) (#365)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 148.3 |
| Decode (64 tok) | 144.6 |
| Decode (256 tok) | 129.8 |
| Sustained (512 tok) | **105.9** |

### 2026-04-13 13:06 — `b22e91f Merge remote-tracking branch 'origin/worktree-feat-top-k-...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.12s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 155.0 |
| Decode (64 tok) | 151.7 |
| Decode (256 tok) | 134.5 |
| Sustained (512 tok) | **116.7** |

### 2026-04-13 15:00 — `3f04928 Merge pull request #374 from sauravpanda/feat-gpu-bench-366`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 1.0 |
| Decode (64 tok) | 1.1 |
| Decode (256 tok) | 1.1 |
| Sustained (512 tok) | **1.2** |

### 2026-04-13 15:12 — `86f6afe Fix WGSL shader builtin errors and GGUF raw weight dimens...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.09s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 1.4 |
| Decode (64 tok) | 1.4 |
| Decode (256 tok) | 1.2 |
| Sustained (512 tok) | **1.2** |

### 2026-04-13 15:21 — `af233e4 Merge pull request #375 from sauravpanda/gpu-resident-for...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 7.8 |
| Decode (64 tok) | 8.1 |
| Decode (256 tok) | 7.6 |
| Sustained (512 tok) | **6.8** |

### 2026-04-13 15:22 — `af233e4 Merge pull request #375 from sauravpanda/gpu-resident-for...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.09s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 139.5 |
| Decode (64 tok) | 137.3 |
| Decode (256 tok) | 122.1 |
| Sustained (512 tok) | **105.0** |

### 2026-04-13 15:23 — `af233e4 Merge pull request #375 from sauravpanda/gpu-resident-for...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.92s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 25.8 |
| Decode (64 tok) | 25.8 |
| Decode (256 tok) | 25.0 |
| Sustained (512 tok) | **24.2** |

### 2026-04-13 15:41 — `ccad363 Merge pull request #377 from sauravpanda/fix-buffer-shard...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.90s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 2.9 |
| Decode (64 tok) | 2.8 |
| Decode (256 tok) | 2.7 |
| Sustained (512 tok) | **2.5** |

### 2026-04-13 15:56 — `c7f6ad1 Merge pull request #378 from sauravpanda/gpu-forward-pass...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 8.8 |
| Decode (64 tok) | 8.6 |
| Decode (256 tok) | 8.1 |
| Sustained (512 tok) | **7.5** |

### 2026-04-13 16:03 — `c7f6ad1 Merge pull request #378 from sauravpanda/gpu-forward-pass...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.87s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 2.9 |
| Decode (64 tok) | 2.9 |
| Decode (256 tok) | 2.8 |
| Sustained (512 tok) | **2.7** |

### 2026-04-13 16:03 — `c7f6ad1 Merge pull request #378 from sauravpanda/gpu-forward-pass...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 144.6 |
| Decode (64 tok) | 135.0 |
| Decode (256 tok) | 123.9 |
| Sustained (512 tok) | **106.7** |

### 2026-04-13 16:47 — `43a26bb Merge pull request #400 from sauravpanda/feat/kivi-2bit-k...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.13s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 130.3 |
| Decode (64 tok) | 133.0 |
| Decode (256 tok) | 119.8 |
| Sustained (512 tok) | **103.6** |

### 2026-04-13 16:49 — `43a26bb Merge pull request #400 from sauravpanda/feat/kivi-2bit-k...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 8.7 |
| Decode (64 tok) | 8.8 |
| Decode (256 tok) | 8.3 |
| Sustained (512 tok) | **7.7** |

### 2026-04-13 16:50 — `43a26bb Merge pull request #400 from sauravpanda/feat/kivi-2bit-k...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.94s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 25.8 |
| Decode (64 tok) | 25.7 |
| Decode (256 tok) | 25.0 |
| Sustained (512 tok) | **24.0** |

### 2026-04-13 17:22 — `01448a5 Escape brackets in doc comment to fix rustdoc build`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.09s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 141.4 |
| Decode (64 tok) | 138.2 |
| Decode (256 tok) | 121.1 |
| Sustained (512 tok) | **104.7** |

### 2026-04-13 17:23 — `01448a5 Escape brackets in doc comment to fix rustdoc build`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.96s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 25.9 |
| Decode (64 tok) | 25.8 |
| Decode (256 tok) | 24.8 |
| Sustained (512 tok) | **23.9** |

### 2026-04-13 17:25 — `01448a5 Escape brackets in doc comment to fix rustdoc build`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.09s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 8.9 |
| Decode (64 tok) | 8.8 |
| Decode (256 tok) | 8.3 |
| Sustained (512 tok) | **7.6** |

### 2026-04-13 17:42 — `0870941 Merge pull request #407 from sauravpanda/direct-q8-0-matvec`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 229.7 |
| Decode (64 tok) | 219.6 |
| Decode (256 tok) | 168.3 |
| Sustained (512 tok) | **150.7** |

### 2026-04-13 17:43 — `0870941 Merge pull request #407 from sauravpanda/direct-q8-0-matvec`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.95s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 24.9 |
| Decode (64 tok) | 24.6 |
| Decode (256 tok) | 23.7 |
| Sustained (512 tok) | **22.8** |

### 2026-04-13 17:47 — `0870941 Merge pull request #407 from sauravpanda/direct-q8-0-matvec`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.91s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 25.4 |
| Decode (64 tok) | 25.7 |
| Decode (256 tok) | 24.5 |
| Sustained (512 tok) | **24.1** |

### 2026-04-13 17:49 — `0870941 Merge pull request #407 from sauravpanda/direct-q8-0-matvec`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.91s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 24.3 |
| Decode (64 tok) | 22.7 |
| Decode (256 tok) | 21.4 |
| Sustained (512 tok) | **21.6** |

### 2026-04-13 17:55 — `285d905 Merge pull request #408 from sauravpanda/optimize-q8-neon...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 113.5 |
| Decode (64 tok) | 114.2 |
| Decode (256 tok) | 105.4 |
| Sustained (512 tok) | **93.1** |

### 2026-04-13 17:56 — `285d905 Merge pull request #408 from sauravpanda/optimize-q8-neon...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.89s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 25.5 |
| Decode (64 tok) | 25.6 |
| Decode (256 tok) | 24.4 |
| Sustained (512 tok) | **23.5** |

### 2026-04-13 17:56 — `285d905 Merge pull request #408 from sauravpanda/optimize-q8-neon...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 207.3 |
| Decode (64 tok) | 179.1 |
| Decode (256 tok) | 175.4 |
| Sustained (512 tok) | **147.1** |

### 2026-04-13 18:13 — `3d1c838 Merge pull request #409 from sauravpanda/q8_0-int-dot-pro...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.97s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 30.8 |
| Decode (64 tok) | 30.7 |
| Decode (256 tok) | 28.9 |
| Sustained (512 tok) | **28.5** |

### 2026-04-13 18:13 — `3d1c838 Merge pull request #409 from sauravpanda/q8_0-int-dot-pro...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.12s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 176.2 |
| Decode (64 tok) | 178.3 |
| Decode (256 tok) | 157.4 |
| Sustained (512 tok) | **134.4** |

### 2026-04-13 18:14 — `3d1c838 Merge pull request #409 from sauravpanda/q8_0-int-dot-pro...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 228.6 |
| Decode (64 tok) | 218.1 |
| Decode (256 tok) | 187.5 |
| Sustained (512 tok) | **146.6** |

### 2026-04-13 18:15 — `3d1c838 Merge pull request #409 from sauravpanda/q8_0-int-dot-pro...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.94s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 29.5 |
| Decode (64 tok) | 31.0 |
| Decode (256 tok) | 29.8 |
| Sustained (512 tok) | **28.3** |

### 2026-04-13 18:24 — `77c10a1 Use ARM SDOT inline assembly for int8 dot product (#410)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.96s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 31.8 |
| Decode (64 tok) | 31.3 |
| Decode (256 tok) | 29.7 |
| Sustained (512 tok) | **28.2** |

### 2026-04-13 18:24 — `77c10a1 Use ARM SDOT inline assembly for int8 dot product (#410)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 229.1 |
| Decode (64 tok) | 220.9 |
| Decode (256 tok) | 185.0 |
| Sustained (512 tok) | **151.1** |

### 2026-04-13 18:29 — `e99a0ff Merge pull request #411 from sauravpanda/optimize-silu-at...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.92s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 30.8 |
| Decode (64 tok) | 25.5 |
| Decode (256 tok) | 30.6 |
| Sustained (512 tok) | **24.5** |

### 2026-04-13 18:29 — `e99a0ff Merge pull request #411 from sauravpanda/optimize-silu-at...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 211.1 |
| Decode (64 tok) | 217.0 |
| Decode (256 tok) | 191.0 |
| Sustained (512 tok) | **169.1** |

### 2026-04-13 18:30 — `e99a0ff Merge pull request #411 from sauravpanda/optimize-silu-at...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.91s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 30.8 |
| Decode (64 tok) | 31.0 |
| Decode (256 tok) | 30.5 |
| Sustained (512 tok) | **29.5** |

### 2026-04-13 18:54 — `e34507b Merge pull request #412 from sauravpanda/eliminate-forwar...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.04s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 21.5 |
| Decode (64 tok) | 21.5 |
| Decode (256 tok) | 21.0 |
| Sustained (512 tok) | **20.4** |

### 2026-04-13 18:54 — `e34507b Merge pull request #412 from sauravpanda/eliminate-forwar...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 233.1 |
| Decode (64 tok) | 225.4 |
| Decode (256 tok) | 201.6 |
| Sustained (512 tok) | **172.1** |

### 2026-04-13 18:57 — `e34507b Merge pull request #412 from sauravpanda/eliminate-forwar...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.86s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 30.4 |
| Decode (64 tok) | 30.2 |
| Decode (256 tok) | 28.1 |
| Sustained (512 tok) | **25.6** |

### 2026-04-13 18:57 — `e34507b Merge pull request #412 from sauravpanda/eliminate-forwar...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 205.3 |
| Decode (64 tok) | 195.1 |
| Decode (256 tok) | 159.3 |
| Sustained (512 tok) | **152.3** |

### 2026-04-13 18:58 — `e34507b Merge pull request #412 from sauravpanda/eliminate-forwar...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 219.8 |
| Decode (64 tok) | 206.5 |
| Decode (256 tok) | 181.5 |
| Sustained (512 tok) | **156.5** |

### 2026-04-13 19:05 — `8a123d5 Merge pull request #413 from sauravpanda/optimize-q8-matv...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.88s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 30.8 |
| Decode (64 tok) | 30.4 |
| Decode (256 tok) | 29.5 |
| Sustained (512 tok) | **28.4** |

### 2026-04-13 19:05 — `8a123d5 Merge pull request #413 from sauravpanda/optimize-q8-matv...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 165.9 |
| Decode (64 tok) | 220.4 |
| Decode (256 tok) | 185.1 |
| Sustained (512 tok) | **156.9** |

### 2026-04-13 19:25 — `8b28359 Use Q8_0 for output projection matvec to reduce memory ba...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.98s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 33.0 |
| Decode (64 tok) | 32.5 |
| Decode (256 tok) | 31.3 |
| Sustained (512 tok) | **28.6** |

### 2026-04-13 19:25 — `8b28359 Use Q8_0 for output projection matvec to reduce memory ba...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 214.0 |
| Decode (64 tok) | 208.8 |
| Decode (256 tok) | 186.6 |
| Sustained (512 tok) | **165.5** |

### 2026-04-13 19:48 — `5d96610 Merge pull request #416 from sauravpanda/optimize-attenti...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.89s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 33.3 |
| Decode (64 tok) | 33.6 |
| Decode (256 tok) | 31.1 |
| Sustained (512 tok) | **30.1** |

### 2026-04-13 19:48 — `5d96610 Merge pull request #416 from sauravpanda/optimize-attenti...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 237.2 |
| Decode (64 tok) | 232.4 |
| Decode (256 tok) | 204.0 |
| Sustained (512 tok) | **187.2** |

### 2026-04-14 10:59 — `e961f13 Merge pull request #417 from sauravpanda/fuse-qkv-gate-up...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.24s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 34.1 |
| Decode (64 tok) | 16.8 |
| Decode (256 tok) | 29.2 |
| Sustained (512 tok) | **29.0** |

### 2026-04-14 10:59 — `e961f13 Merge pull request #417 from sauravpanda/fuse-qkv-gate-up...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 216.5 |
| Decode (64 tok) | 197.1 |
| Decode (256 tok) | 174.2 |
| Sustained (512 tok) | **153.5** |

### 2026-04-14 11:02 — `5b5b84b Fix clippy warnings in fused attention test`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.09s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 223.0 |
| Decode (64 tok) | 218.7 |
| Decode (256 tok) | 195.5 |
| Sustained (512 tok) | **168.4** |

### 2026-04-14 11:03 — `5b5b84b Fix clippy warnings in fused attention test`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.86s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 38.9 |
| Decode (64 tok) | 37.1 |
| Decode (256 tok) | 34.9 |
| Sustained (512 tok) | **32.7** |

### 2026-04-14 11:27 — `830790e Merge pull request #420 from sauravpanda/greedy-fused-argmax`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.86s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 38.3 |
| Decode (64 tok) | 38.4 |
| Decode (256 tok) | 32.5 |
| Sustained (512 tok) | **31.5** |

### 2026-04-14 11:27 — `830790e Merge pull request #420 from sauravpanda/greedy-fused-argmax`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.15s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 208.8 |
| Decode (64 tok) | 224.4 |
| Decode (256 tok) | 195.0 |
| Sustained (512 tok) | **173.0** |

### 2026-04-14 12:31 — `ac4031a Fix clippy div_ceil and rustfmt for shader-f16, subgroups...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.14s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 188.8 |
| Decode (64 tok) | 216.0 |
| Decode (256 tok) | 195.3 |
| Sustained (512 tok) | **172.2** |

### 2026-04-14 12:32 — `ac4031a Fix clippy div_ceil and rustfmt for shader-f16, subgroups...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.19s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 31.1 |
| Decode (64 tok) | 38.3 |
| Decode (256 tok) | 35.6 |
| Sustained (512 tok) | **33.7** |

### 2026-04-14 12:52 — `1d11b8c Fix rustfmt`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 232.4 |
| Decode (64 tok) | 231.6 |
| Decode (256 tok) | 206.2 |
| Sustained (512 tok) | **176.0** |

### 2026-04-14 12:52 — `1d11b8c Fix rustfmt`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.88s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 37.2 |
| Decode (64 tok) | 38.1 |
| Decode (256 tok) | 33.6 |
| Sustained (512 tok) | **34.1** |

### 2026-04-14 16:00 — `2d2d415 Merge pull request #434 from sauravpanda/optimize-q8-matv...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.90s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 28.4 |
| Decode (64 tok) | 45.1 |
| Decode (256 tok) | 40.9 |
| Sustained (512 tok) | **34.3** |

### 2026-04-14 16:00 — `2d2d415 Merge pull request #434 from sauravpanda/optimize-q8-matv...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 222.5 |
| Decode (64 tok) | 221.4 |
| Decode (256 tok) | 195.0 |
| Sustained (512 tok) | **170.4** |

### 2026-04-14 16:15 — `dfbb1ca Merge pull request #435 from sauravpanda/hybrid-compute-p...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.02s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 46.0 |
| Decode (64 tok) | 43.8 |
| Decode (256 tok) | 41.3 |
| Sustained (512 tok) | **38.6** |

### 2026-04-14 16:15 — `dfbb1ca Merge pull request #435 from sauravpanda/hybrid-compute-p...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.12s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 218.1 |
| Decode (64 tok) | 218.0 |
| Decode (256 tok) | 193.9 |
| Sustained (512 tok) | **176.2** |

### 2026-04-14 16:48 — `7a69d04 Fix rustfmt after hybrid Q8_0/f32 PR`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.97s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 44.5 |
| Decode (64 tok) | 43.4 |
| Decode (256 tok) | 40.5 |
| Sustained (512 tok) | **38.0** |

### 2026-04-14 16:48 — `7a69d04 Fix rustfmt after hybrid Q8_0/f32 PR`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.12s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 225.1 |
| Decode (64 tok) | 202.8 |
| Decode (256 tok) | 176.4 |
| Sustained (512 tok) | **171.1** |

### 2026-04-14 17:01 — `1c2dd6c Merge pull request #452 from sauravpanda/fused-rmsnorm-q8...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.93s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 46.5 |
| Decode (64 tok) | 44.2 |
| Decode (256 tok) | 41.2 |
| Sustained (512 tok) | **38.6** |

### 2026-04-14 17:01 — `1c2dd6c Merge pull request #452 from sauravpanda/fused-rmsnorm-q8...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.12s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 220.2 |
| Decode (64 tok) | 224.4 |
| Decode (256 tok) | 205.4 |
| Sustained (512 tok) | **178.3** |

### 2026-04-14 17:52 — `7f4c2cd` Llama-3.2-1B Q4_K_M first run (issue #441)

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048, **Q4_K_M** (785MB on disk)  
**Load time:** 1.01s  
**Notes:** First end-to-end run with a real Q4_K_M model (downloaded via
`scripts/download_q4k_model.sh`). Q4_K layer weights activate the
`use_cpu_q4k` path (direct 4-bit x f32 NEON matvec). Output projection stays
on the dequantized f32 path because `output.weight` is tied to `token_embd`
in this model (warning: "could not load raw output weight"). Inference is
numerically healthy (no garbage, no NaN).

For comparison, the same model at Q8_0 (1.3GB, tied-embedding same warning)
sustains 37.2 tok/s on this hardware — so Q4_K_M is currently ~2x slower
than Q8_0 despite having roughly half the weight-memory bandwidth. This
reflects the current scalar-ish state of the Q4_K NEON matvec vs the highly
tuned Q8_0 fused-rmsnorm path; Q4_K is functionally correct but is not yet
bandwidth-bound and has clear headroom for SIMD tuning.

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 19.0 |
| Decode (64 tok) | 17.4 |
| Decode (256 tok) | 18.5 |
| Sustained (512 tok) | **17.9** |

| Format | Size | Sustained decode |
|---|---|---|
| Llama-3.2-1B Q8_0  | 1.3GB | 37.2 tok/s |
| Llama-3.2-1B Q4_K_M | 785MB | 17.9 tok/s |

### 2026-04-14 17:55 — `b8a08fb Add Q4_K_M download script and first Llama-3.2-1B Q4_K_M ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.10s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 37.9 |
| Decode (64 tok) | 39.2 |
| Decode (256 tok) | 34.2 |
| Sustained (512 tok) | **32.0** |

### 2026-04-14 17:57 — `b8a08fb Add Q4_K_M download script and first Llama-3.2-1B Q4_K_M ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.93s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 44.2 |
| Decode (64 tok) | 24.9 |
| Decode (256 tok) | 40.0 |
| Sustained (512 tok) | **35.1** |

### 2026-04-14 17:58 — `b8a08fb Add Q4_K_M download script and first Llama-3.2-1B Q4_K_M ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.91s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 46.2 |
| Decode (64 tok) | 44.0 |
| Decode (256 tok) | 41.1 |
| Sustained (512 tok) | **38.5** |

### 2026-04-14 17:58 — `b8a08fb Add Q4_K_M download script and first Llama-3.2-1B Q4_K_M ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.13s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 163.3 |
| Decode (64 tok) | 203.8 |
| Decode (256 tok) | 190.1 |
| Sustained (512 tok) | **137.5** |

### 2026-04-14 17:59 — `b8a08fb Add Q4_K_M download script and first Llama-3.2-1B Q4_K_M ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.11s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 235.3 |
| Decode (64 tok) | 228.5 |
| Decode (256 tok) | 206.2 |
| Sustained (512 tok) | **176.0** |

### 2026-04-14 17:59 — `b8a08fb Add Q4_K_M download script and first Llama-3.2-1B Q4_K_M ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 0.94s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 46.6 |
| Decode (64 tok) | 45.4 |
| Decode (256 tok) | 37.0 |
| Sustained (512 tok) | **33.5** |

### 2026-04-14 18:12 — `dbf01e9 Tune adaptive chunk size for matvec: 64/256/1024 tiers`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.07s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 34.1 |
| Decode (64 tok) | 33.9 |
| Decode (256 tok) | 33.5 |
| Sustained (512 tok) | **32.8** |

### 2026-04-14 18:15 — `968a3fa Add Q4_K x Q8_0-input matvec path (decode 20 -> 34 tok/s ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.08s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 34.5 |
| Decode (64 tok) | 33.3 |
| Decode (256 tok) | 33.2 |
| Sustained (512 tok) | **31.9** |

### 2026-04-14 18:15 — `968a3fa Add Q4_K x Q8_0-input matvec path (decode 20 -> 34 tok/s ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.00s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 43.9 |
| Decode (64 tok) | 37.5 |
| Decode (256 tok) | 40.6 |
| Sustained (512 tok) | **38.4** |

### 2026-04-14 18:15 — `968a3fa Add Q4_K x Q8_0-input matvec path (decode 20 -> 34 tok/s ...`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.12s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 225.2 |
| Decode (64 tok) | 221.2 |
| Decode (256 tok) | 192.2 |
| Sustained (512 tok) | **177.6** |

### 2026-04-15 18:30 — `d409693 Release flare-web 0.1.1 on npm (#462)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~162M params, 30 layers, dim=576  
**Load time:** 0.13s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 202.5 |
| Decode (64 tok) | 219.4 |
| Decode (256 tok) | 198.9 |
| Sustained (512 tok) | **174.9** |

### 2026-04-15 18:31 — `d409693 Release flare-web 0.1.1 on npm (#462)`

**Hardware:** Apple M5 Pro, ARM64 (NEON SIMD)  
**Model:** Llama, ~1498M params, 16 layers, dim=2048  
**Load time:** 1.44s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 39.5 |
| Decode (64 tok) | 52.0 |
| Decode (256 tok) | 48.9 |
| Sustained (512 tok) | **45.7** |

### 2026-10-02 15:52 — Qwen3 working tree based on `4cbbeab`

**Hardware:** ARM64 (NEON SIMD)
**Model:** Llama, ~162M params, 30 layers, dim=576
**Load time:** 0.15s

| Metric | tok/s |
|---|---|
| Decode (16 tok) | 66.7 |
| Decode (64 tok) | 57.4 |
| Decode (256 tok) | 55.5 |
| Sustained (512 tok) | **54.1** |


This run measures the existing SmolLM2 benchmark with the Qwen3 changes applied.
It is an informational local throughput observation, not a stable regression
gate or native answer-quality claim. Qwen3 measurements are in `QWEN3.md`.

> **Note (2026-12-19): the drop from ~175 tok/s (April) to 54 tok/s here is not
> a code regression.** This entry was recorded on a different platform: its
> hardware line has no chip name, which `e2e_bench` writes only when
> `sysctl machdep.cpu.brand_string` fails (a non-macOS aarch64 host, without
> Accelerate), while the April entries ran on an Apple M5 Pro. Re-running
> `d409693` (April), `4cbbeab` (this entry) and current `main` on one Apple
> M1 Max shows the same single-threaded CPU time and instruction count, and
> interleaved multi-threaded sustained-decode ratios of ~1.1–1.2 against April.
> Raw data: `benchmarks/regression/2026-12-19-smollm2-apr-vs-oct.json`.
> Compare numbers only within one machine; use `flare-bench`, which records the
> hardware, thread count and load with every result (see BENCHMARKS.md).
