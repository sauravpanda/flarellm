//! Quantized block decoding, checked weight by weight against ggml.
//!
//! `fixtures/ggml_blocks.json` holds random blocks and the weights ggml's own
//! `dequantize_row_*` functions decode from them (see `make_ggml_blocks.py`).
//! Uniform blocks summed against an all-ones vector cannot detect weights in
//! the wrong order, so the GPU tests recover every weight individually.

use flare_gpu::WebGpuBackend;
use flare_loader::quantize::{
    dequant_iq1s_block, dequant_iq2s_block, dequant_iq2xs_block, dequant_iq2xxs_block,
    dequant_iq3s_block, dequant_iq3xxs_block, dequant_iq4nl_block, dequant_iq4xs_block,
    dequant_q2k_block, dequant_q3k_block, dequant_q4_0_block, dequant_q4_1_block,
    dequant_q4k_block, dequant_q5_0_block, dequant_q5k_block, dequant_q6k_block,
    dequant_q8_0_block,
};

struct Reference {
    rows: usize,
    blocks_per_row: usize,
    block_values: usize,
    raw: Vec<u8>,
    weights: Vec<f32>,
}

impl Reference {
    fn load(format: &str) -> Self {
        let json: serde_json::Value =
            serde_json::from_str(include_str!("fixtures/ggml_blocks.json")).unwrap();
        let entry = &json["formats"][format];
        let number = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
        let hex = |v: &serde_json::Value| -> Vec<u8> {
            let digits = v.as_str().unwrap();
            (0..digits.len() / 2)
                .map(|i| u8::from_str_radix(&digits[2 * i..2 * i + 2], 16).unwrap())
                .collect()
        };
        let bytes = hex(&entry["weights_f32le_hex"]);
        let reference = Self {
            rows: number(&json["rows"]),
            blocks_per_row: number(&json["blocks_per_row"]),
            block_values: number(&entry["block_values"]),
            raw: hex(&entry["raw_hex"]),
            weights: (0..bytes.len() / 4)
                .map(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
                .collect(),
        };
        assert_eq!(reference.weights.len(), reference.rows * reference.cols());
        reference
    }

    fn cols(&self) -> usize {
        self.blocks_per_row * self.block_values
    }

    fn blocks(&self) -> usize {
        self.rows * self.blocks_per_row
    }

    fn assert_matches(&self, what: &str, got: &[f32]) {
        assert_eq!(got.len(), self.weights.len(), "{what}: weight count");
        let differs = |(g, e): (&f32, &f32)| (g - e).abs() > 1e-5 * e.abs().max(1.0);
        let wrong = got.iter().zip(&self.weights).filter(|&p| differs(p));
        let wrong = wrong.count();
        if let Some(i) = got.iter().zip(&self.weights).position(differs) {
            panic!(
                "{what}: {wrong} of {} weights differ from ggml; first at {i}: got {}, expected {}",
                got.len(),
                got[i],
                self.weights[i]
            );
        }
    }

    fn check_cpu<const N: usize>(&self, what: &str, decode: impl Fn(&[u8], &mut [f32; N])) {
        let mut got = Vec::new();
        for block in self.raw.chunks(self.raw.len() / self.blocks()) {
            let mut out = [0.0; N];
            decode(block, &mut out);
            got.extend_from_slice(&out);
        }
        self.assert_matches(what, &got);
    }

    /// Multiply by the identity matrix, one unit vector per batch item, so the
    /// fused shader returns each weight on its own.
    fn check_matvec(
        &self,
        what: &str,
        matvec: impl Fn(&[u8], &[f32], usize, usize, usize) -> Vec<f32>,
    ) {
        let cols = self.cols();
        let mut identity = vec![0.0; cols * cols];
        for i in 0..cols {
            identity[i * cols + i] = 1.0;
        }
        let out = matvec(&self.raw, &identity, self.rows, self.blocks_per_row, cols);
        let got: Vec<f32> = (0..self.rows)
            .flat_map(|row| (0..cols).map(move |col| (row, col)))
            .map(|(row, col)| out[col * self.rows + row])
            .collect();
        self.assert_matches(what, &got);
    }
}

fn gpu() -> WebGpuBackend {
    pollster::block_on(WebGpuBackend::new()).expect("GPU backend unavailable")
}

/// Read a `const NAME: array<u32, N>` table out of a shader. The IQ grids exist
/// only there; the CPU decoders take them as arguments.
fn shader_table(source: &str, name: &str) -> Vec<u32> {
    let declaration = source.split(&format!("const {name}:")).nth(1).unwrap();
    let body = declaration.split('=').nth(1).unwrap();
    let body = &body[body.find('(').unwrap() + 1..body.find(");").unwrap()];
    body.lines()
        .flat_map(|line| line.split("//").next().unwrap().split(','))
        .map(|token| token.trim().trim_end_matches('u'))
        .filter(|token| !token.is_empty())
        .map(|token| u32::from_str_radix(token.trim_start_matches("0x"), 16).unwrap())
        .collect()
}

/// Join the low and high halves of a grid of 8-byte entries.
fn grid_u64<const N: usize>(low: Vec<u32>, high: Vec<u32>) -> [u64; N] {
    let joined = low.iter().zip(&high);
    let joined: Vec<u64> = joined
        .map(|(&lo, &hi)| u64::from(lo) | u64::from(hi) << 32)
        .collect();
    joined.try_into().unwrap()
}

#[test]
fn cpu_decoders_match_ggml() {
    Reference::load("q2_k").check_cpu("CPU Q2_K", dequant_q2k_block);
    Reference::load("q3_k").check_cpu("CPU Q3_K", dequant_q3k_block);
    Reference::load("q4_0").check_cpu("CPU Q4_0", dequant_q4_0_block);
    Reference::load("q4_1").check_cpu("CPU Q4_1", dequant_q4_1_block);
    Reference::load("q4_k").check_cpu("CPU Q4_K", dequant_q4k_block);
    Reference::load("q5_0").check_cpu("CPU Q5_0", dequant_q5_0_block);
    Reference::load("q5_k").check_cpu("CPU Q5_K", dequant_q5k_block);
    Reference::load("q6_k").check_cpu("CPU Q6_K", dequant_q6k_block);
    Reference::load("q8_0").check_cpu("CPU Q8_0", dequant_q8_0_block);
    Reference::load("iq4_nl").check_cpu("CPU IQ4_NL", dequant_iq4nl_block);
    Reference::load("iq4_xs").check_cpu("CPU IQ4_XS", dequant_iq4xs_block);
}

#[test]
fn cpu_grid_decoders_match_ggml() {
    let shader = include_str!("../shaders/dequant_matvec_iq1s.wgsl");
    let half = |name: &str| {
        let mut table = shader_table(shader, &format!("IQ1S_GRID_{name}_0"));
        table.extend(shader_table(shader, &format!("IQ1S_GRID_{name}_1")));
        table
    };
    let grid = grid_u64(half("LO"), half("HI"));
    Reference::load("iq1_s").check_cpu("CPU IQ1_S", |b, out| dequant_iq1s_block(b, &grid, out));

    let shader = include_str!("../shaders/dequant_matvec_iq2xxs.wgsl");
    let table = |name| shader_table(shader, name);
    let grid = grid_u64(table("IQ2XXS_GRID_LO"), table("IQ2XXS_GRID_HI"));
    Reference::load("iq2_xxs")
        .check_cpu("CPU IQ2_XXS", |b, out| dequant_iq2xxs_block(b, &grid, out));

    let shader = include_str!("../shaders/dequant_matvec_iq2xs.wgsl");
    let table = |name| shader_table(shader, name);
    let grid = grid_u64(table("IQ2XS_GRID_LO"), table("IQ2XS_GRID_HI"));
    Reference::load("iq2_xs").check_cpu("CPU IQ2_XS", |b, out| dequant_iq2xs_block(b, &grid, out));

    let shader = include_str!("../shaders/dequant_matvec_iq2s.wgsl");
    let table = |name| shader_table(shader, name);
    let grid = grid_u64(table("IQ2S_GRID_LO"), table("IQ2S_GRID_HI"));
    Reference::load("iq2_s").check_cpu("CPU IQ2_S", |b, out| dequant_iq2s_block(b, &grid, out));

    let shader = include_str!("../shaders/dequant_matvec_iq3xxs.wgsl");
    let grid = shader_table(shader, "IQ3XXS_GRID").try_into().unwrap();
    Reference::load("iq3_xxs")
        .check_cpu("CPU IQ3_XXS", |b, out| dequant_iq3xxs_block(b, &grid, out));

    let shader = include_str!("../shaders/dequant_matvec_iq3s.wgsl");
    let grid = shader_table(shader, "IQ3S_GRID").try_into().unwrap();
    Reference::load("iq3_s").check_cpu("CPU IQ3_S", |b, out| dequant_iq3s_block(b, &grid, out));
}

macro_rules! gpu_dequant_tests {
    ($($test:ident: $format:literal, $kernel:ident;)*) => {$(
        #[test]
        #[ignore] // requires GPU
        fn $test() {
            let r = Reference::load($format);
            r.assert_matches(stringify!($kernel), &gpu().$kernel(&r.raw, r.blocks()));
        }
    )*};
}

gpu_dequant_tests! {
    gpu_dequant_q3k_matches_ggml: "q3_k", dequant_q3k;
    gpu_dequant_q4_1_matches_ggml: "q4_1", dequant_q4_1;
    gpu_dequant_q4k_matches_ggml: "q4_k", dequant_q4k;
    gpu_dequant_q5k_matches_ggml: "q5_k", dequant_q5k;
    gpu_dequant_q6k_matches_ggml: "q6_k", dequant_q6k;
}

macro_rules! gpu_matvec_tests {
    ($($test:ident: $format:literal, $kernel:ident;)*) => {$(
        #[test]
        #[ignore] // requires GPU
        fn $test() {
            let gpu = gpu();
            Reference::load($format).check_matvec(
                stringify!($kernel),
                |raw, x, rows, blocks, batch| gpu.$kernel(raw, x, rows, blocks, batch),
            );
        }
    )*};
}

gpu_matvec_tests! {
    gpu_matvec_q2k_matches_ggml: "q2_k", dequant_matvec_q2k;
    gpu_matvec_q3k_matches_ggml: "q3_k", dequant_matvec_q3k;
    gpu_matvec_q4_0_matches_ggml: "q4_0", dequant_matvec_q4_0;
    gpu_matvec_q4_1_matches_ggml: "q4_1", dequant_matvec_q4_1;
    gpu_matvec_q4k_matches_ggml: "q4_k", dequant_matvec_q4k;
    gpu_matvec_q5_0_matches_ggml: "q5_0", dequant_matvec_q5_0;
    gpu_matvec_q5_1_matches_ggml: "q5_1", dequant_matvec_q5_1;
    gpu_matvec_q5k_matches_ggml: "q5_k", dequant_matvec_q5k;
    gpu_matvec_q6k_matches_ggml: "q6_k", dequant_matvec_q6k;
    gpu_matvec_q8_0_matches_ggml: "q8_0", dequant_matvec_q8_0;
    gpu_matvec_iq1s_matches_ggml: "iq1_s", dequant_matvec_iq1s;
    gpu_matvec_iq2xxs_matches_ggml: "iq2_xxs", dequant_matvec_iq2xxs;
    gpu_matvec_iq2xs_matches_ggml: "iq2_xs", dequant_matvec_iq2xs;
    gpu_matvec_iq2s_matches_ggml: "iq2_s", dequant_matvec_iq2s;
    gpu_matvec_iq3xxs_matches_ggml: "iq3_xxs", dequant_matvec_iq3xxs;
    gpu_matvec_iq3s_matches_ggml: "iq3_s", dequant_matvec_iq3s;
    gpu_matvec_iq4nl_matches_ggml: "iq4_nl", dequant_matvec_iq4nl;
    gpu_matvec_iq4xs_matches_ggml: "iq4_xs", dequant_matvec_iq4xs;
}
