//! Deterministic, redistributable two-layer Qwen3 GGUF whose projections are
//! Q4_K, Q6_K and Q4_0 (the mix Q4_K_M and Q4_0 files ship), with a Q6_K
//! tied embedding. Shared by the loader and native-engine tests through
//! `#[path]`, so it has no dependencies beyond std.
//!
//! The 256-wide hidden size is the smallest that K-quant super-blocks allow.
//! Bytes are pseudo-random with f16 scales chosen so weights land in a
//! realistic range (|w| ≲ 0.5); the tests compare against the loader's f32
//! dequantization, not against fixed values.

pub const HIDDEN: usize = 256;
pub const FFN: usize = 512;
pub const HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 64;
pub const LAYERS: usize = 2;
pub const VOCAB: usize = 128; // the FlareKit tiny tokenizer's vocabulary

/// GGML type ids.
pub const F32: u32 = 0;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;
pub const Q4_K: u32 = 12;
pub const Q6_K: u32 = 14;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f16_in(&mut self, lo: u16, hi: u16) -> [u8; 2] {
        (lo + (self.next() % u32::from(hi - lo)) as u16).to_le_bytes()
    }
}

/// `rows` rows of `cols` weights in `kind`, as GGUF tensor bytes.
fn packed(rng: &mut Lcg, kind: u32, cols: usize, rows: usize) -> Vec<u8> {
    let (values, bytes) = match kind {
        Q4_0 => (32, 18),
        Q8_0 => (32, 34),
        Q4_K => (256, 144),
        Q6_K => (256, 210),
        _ => unreachable!(),
    };
    let mut out = Vec::with_capacity(rows * cols / values * bytes);
    for _ in 0..rows * cols / values {
        let mut block: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
        match kind {
            // d ≈ 0.008..0.03: |w| <= 8d
            Q4_0 => block[0..2].copy_from_slice(&rng.f16_in(0x2000, 0x2700)),
            // d ≈ 2^-10..2^-9: |w| <= 128d
            Q8_0 => block[0..2].copy_from_slice(&rng.f16_in(0x1400, 0x1800)),
            // d, dmin ≈ 2^-12..2^-10: |w| <= 63 * 15 * d
            Q4_K => {
                block[0..2].copy_from_slice(&rng.f16_in(0x0C00, 0x1400));
                block[2..4].copy_from_slice(&rng.f16_in(0x0C00, 0x1400));
            }
            // d ≈ 2^-15..2^-13: |w| <= 128 * 32 * d
            Q6_K => block[208..210].copy_from_slice(&rng.f16_in(0x0200, 0x0800)),
            _ => unreachable!(),
        }
        out.extend_from_slice(&block);
    }
    out
}

fn norm(rng: &mut Lcg, n: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|_| (0.9 + (rng.next() % 2001) as f32 / 10000.0).to_le_bytes())
        .collect()
}

fn string(s: &str) -> Vec<u8> {
    let mut out = (s.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(s.as_bytes());
    out
}

/// Build the model file. Layer 0 is Q4_K with Q6_K `attn_v`/`ffn_down` (as in
/// Q4_K_M); layer 1 is Q4_0.
pub fn model() -> Vec<u8> {
    model_with([Q4_K, Q6_K, Q4_0], Q6_K)
}

/// [`model`] with `[layer-0 main, layer-0 attn_v/ffn_down, layer-1]` and
/// embedding formats chosen by the caller.
pub fn model_with(layers: [u32; 3], embedding: u32) -> Vec<u8> {
    let mut rng = Lcg(0x5eed_0004);
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut push = |name: String, cols: usize, rows: Option<usize>, kind: u32, data: Vec<u8>| {
        let dims = match rows {
            Some(rows) => vec![cols as u64, rows as u64],
            None => vec![cols as u64],
        };
        tensors.push((name, dims, kind, data));
    };
    let embd = packed(&mut rng, embedding, HIDDEN, VOCAB);
    push(
        "token_embd.weight".into(),
        HIDDEN,
        Some(VOCAB),
        embedding,
        embd,
    );
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    for layer in 0..LAYERS {
        for kind in ["attn_norm", "ffn_norm"] {
            let data = norm(&mut rng, HIDDEN);
            push(
                format!("blk.{layer}.{kind}.weight"),
                HIDDEN,
                None,
                F32,
                data,
            );
        }
        for kind in ["attn_q_norm", "attn_k_norm"] {
            let data = norm(&mut rng, HEAD_DIM);
            push(
                format!("blk.{layer}.{kind}.weight"),
                HEAD_DIM,
                None,
                F32,
                data,
            );
        }
        for (kind, cols, rows) in [
            ("attn_q", HIDDEN, q_dim),
            ("attn_k", HIDDEN, kv_dim),
            ("attn_v", HIDDEN, kv_dim),
            ("attn_output", q_dim, HIDDEN),
            ("ffn_gate", HIDDEN, FFN),
            ("ffn_up", HIDDEN, FFN),
            ("ffn_down", FFN, HIDDEN),
        ] {
            let quant = match (layer, kind) {
                (0, "attn_v" | "ffn_down") => layers[1],
                (0, _) => layers[0],
                _ => layers[2],
            };
            let data = packed(&mut rng, quant, cols, rows);
            push(
                format!("blk.{layer}.{kind}.weight"),
                cols,
                Some(rows),
                quant,
                data,
            );
        }
    }
    let data = norm(&mut rng, HIDDEN);
    push("output_norm.weight".into(), HIDDEN, None, F32, data);
    // No output.weight: tied embedding.

    enum Value {
        Str(&'static str),
        U32(u32),
        F32(f32),
    }
    let metadata = [
        ("general.architecture", Value::Str("qwen3")),
        ("qwen3.context_length", Value::U32(256)),
        ("qwen3.embedding_length", Value::U32(HIDDEN as u32)),
        ("qwen3.block_count", Value::U32(LAYERS as u32)),
        ("qwen3.feed_forward_length", Value::U32(FFN as u32)),
        ("qwen3.attention.head_count", Value::U32(HEADS as u32)),
        ("qwen3.attention.head_count_kv", Value::U32(KV_HEADS as u32)),
        ("qwen3.rope.dimension_count", Value::U32(HEAD_DIM as u32)),
        ("qwen3.attention.key_length", Value::U32(HEAD_DIM as u32)),
        ("qwen3.attention.value_length", Value::U32(HEAD_DIM as u32)),
        ("qwen3.rope.freq_base", Value::F32(1_000_000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("qwen3.vocab_size", Value::U32(VOCAB as u32)),
        ("tokenizer.ggml.model", Value::Str("none")),
    ];
    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in &metadata {
        header.extend(string(key));
        match value {
            Value::Str(s) => {
                header.extend_from_slice(&8u32.to_le_bytes());
                header.extend(string(s));
            }
            Value::U32(v) => {
                header.extend_from_slice(&4u32.to_le_bytes());
                header.extend_from_slice(&v.to_le_bytes());
            }
            Value::F32(v) => {
                header.extend_from_slice(&6u32.to_le_bytes());
                header.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let mut body = Vec::new();
    for (name, dims, kind, data) in &tensors {
        body.resize(body.len().next_multiple_of(32), 0);
        header.extend(string(name));
        header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&kind.to_le_bytes());
        header.extend_from_slice(&(body.len() as u64).to_le_bytes());
        body.extend_from_slice(data);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(body);
    header
}
