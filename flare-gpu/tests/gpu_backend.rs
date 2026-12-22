//! Integration tests for the GPU compute backend.
//!
//! These tests require a GPU adapter. They are ignored by default
//! and run with `cargo test -- --ignored` or on CI with GPU support.

use flare_core::model::ComputeBackend;
use flare_gpu::WebGpuBackend;

fn try_create_gpu() -> Option<WebGpuBackend> {
    let result = pollster::block_on(WebGpuBackend::new());
    if std::env::var_os("FLARE_REQUIRE_GPU").is_some() {
        Some(result.expect("FLARE_REQUIRE_GPU is set but the required adapter is unavailable"))
    } else {
        result.ok()
    }
}

#[test]
#[ignore] // requires GPU
fn optional_features_follow_the_adapter() {
    let Some(gpu) = try_create_gpu() else { return };
    let features = gpu.features();
    eprintln!("{}", features.to_json());
    let device = gpu.device().features();
    assert_eq!(
        features.shader_f16,
        device.contains(wgpu::Features::SHADER_F16)
    );
    assert_eq!(
        features.subgroups,
        device.contains(wgpu::Features::SUBGROUP)
    );
    assert_eq!(features.shader_f16, gpu.supports_shader_f16());
    // FLARE_EXPECT_GPU_FEATURES=f16,subgroups makes a missing feature a
    // failure on hardware known to support it.
    if let Ok(expected) = std::env::var("FLARE_EXPECT_GPU_FEATURES") {
        for name in expected.split(',').map(str::trim) {
            match name {
                "f16" => assert!(features.shader_f16, "shader-f16 expected"),
                "subgroups" => assert!(features.subgroups, "subgroups expected"),
                _ => {}
            }
        }
    }
}

#[test]
#[ignore] // requires GPU
fn test_gpu_matvec_identity() {
    let gpu = match try_create_gpu() {
        Some(g) => g,
        None => {
            eprintln!("No GPU adapter found, skipping");
            return;
        }
    };

    // Identity-like: [[1,0,0],[0,1,0],[0,0,1]] * [3,5,7] = [3,5,7]
    let mat = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let vec_data = vec![3.0, 5.0, 7.0];
    let result = gpu.matvec(&mat, &vec_data, 3, 3);

    assert_eq!(result.len(), 3);
    assert!((result[0] - 3.0).abs() < 1e-3, "got {}", result[0]);
    assert!((result[1] - 5.0).abs() < 1e-3, "got {}", result[1]);
    assert!((result[2] - 7.0).abs() < 1e-3, "got {}", result[2]);
}

#[test]
#[ignore] // requires GPU
fn test_gpu_matvec_basic() {
    let gpu = match try_create_gpu() {
        Some(g) => g,
        None => return,
    };

    // [[1,2],[3,4]] * [1,1] = [3, 7]
    let mat = vec![1.0, 2.0, 3.0, 4.0];
    let v = vec![1.0, 1.0];
    let result = gpu.matvec(&mat, &v, 2, 2);

    assert_eq!(result.len(), 2);
    assert!((result[0] - 3.0).abs() < 1e-3, "got {}", result[0]);
    assert!((result[1] - 7.0).abs() < 1e-3, "got {}", result[1]);
}

#[test]
#[ignore] // requires GPU
fn test_gpu_matvec_large() {
    let gpu = match try_create_gpu() {
        Some(g) => g,
        None => return,
    };

    // 256x512 matrix * 512 vector — realistic size
    let rows = 256;
    let cols = 512;
    let mat: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
        .collect();
    let v: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.1).sin()).collect();

    let gpu_result = gpu.matvec(&mat, &v, rows, cols);
    let cpu_result = flare_core::model::matvec(&mat, &v, rows, cols);

    assert_eq!(gpu_result.len(), rows);
    for i in 0..rows {
        assert!(
            (gpu_result[i] - cpu_result[i]).abs() < 0.1,
            "row {i}: gpu={} cpu={}",
            gpu_result[i],
            cpu_result[i]
        );
    }
}

#[test]
#[ignore] // requires GPU
fn test_gpu_silu_mul_vec() {
    let gpu = match try_create_gpu() {
        Some(g) => g,
        None => return,
    };

    let gate = vec![0.0, 1.0, -1.0, 10.0];
    let up = vec![1.0, 1.0, 1.0, 1.0];
    let result = gpu.silu_mul_vec(&gate, &up);
    // Exact reference: the aarch64 CPU kernel uses a polynomial sigmoid whose
    // error (~2e-3 at x = 1) exceeds this tolerance, so it is not the oracle.
    let cpu: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
        .collect();

    assert_eq!(result.len(), 4);
    for i in 0..4 {
        assert!(
            (result[i] - cpu[i]).abs() < 1e-3,
            "silu_mul[{i}]: gpu={} cpu={}",
            result[i],
            cpu[i]
        );
    }
}

/// Deterministic pseudo-random values in [-1, 1).
fn pseudo_random(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn assert_close(name: &str, gpu: &[f32], cpu: &[f32], tol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{name}: length");
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        assert!(
            (g - c).abs() <= tol * (1.0 + c.abs()),
            "{name}[{i}]: gpu={g} cpu={c}"
        );
    }
}

/// Exercises `attention.wgsl` or `attention_subgroup.wgsl`, whichever the
/// adapter selects (run with FLARE_GPU_DISABLE_FEATURES=subgroups for the
/// other), across sequence lengths that do and do not fill a workgroup.
#[test]
#[ignore] // requires GPU
fn grouped_query_attention_matches_cpu() {
    let Some(gpu) = try_create_gpu() else { return };
    let cpu = flare_core::model::CpuBackend;
    let (num_heads, num_kv_heads, head_dim) = (8, 2, 64);
    for seq_len in [1, 7, 256, 300, 1000] {
        let q = pseudo_random(num_heads * head_dim, 1);
        let k = pseudo_random(seq_len * num_kv_heads * head_dim, 2);
        let v = pseudo_random(seq_len * num_kv_heads * head_dim, 3);
        let args = (num_heads, num_kv_heads, head_dim, seq_len, 0.0);
        let g = gpu.grouped_query_attention(&q, &k, &v, args.0, args.1, args.2, args.3, args.4);
        let c = cpu.grouped_query_attention(&q, &k, &v, args.0, args.1, args.2, args.3, args.4);
        assert_close(&format!("gqa seq_len={seq_len}"), &g, &c, 1e-4);
    }
}

/// Exercises `batched_matvec.wgsl` or `batched_matvec_subgroup.wgsl`.
#[test]
#[ignore] // requires GPU
fn batched_matmul_matches_cpu() {
    let Some(gpu) = try_create_gpu() else { return };
    let cpu = flare_core::model::CpuBackend;
    for (out_rows, in_cols, batch) in [(3, 5, 1), (64, 576, 4), (130, 1000, 3)] {
        let w = pseudo_random(out_rows * in_cols, 4);
        let x = pseudo_random(in_cols * batch, 5);
        let g = gpu.batched_matmul(&w, &x, out_rows, in_cols, batch);
        let c = cpu.batched_matmul(&w, &x, out_rows, in_cols, batch);
        assert_close(
            &format!("batched {out_rows}x{in_cols}x{batch}"),
            &g,
            &c,
            1e-4,
        );
    }
}
