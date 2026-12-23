//! 4-bit block decoding, checked weight by weight against ggml.
//!
//! `fixtures/ggml_4bit.json` holds random blocks and the weights ggml's own
//! `dequantize_row_*` functions decode from them (see `make_ggml_4bit.py`).
//! Uniform blocks summed against an all-ones vector cannot detect weights in
//! the wrong order, so the GPU tests recover every weight individually.

use flare_gpu::WebGpuBackend;
use flare_loader::quantize::{
    dequant_iq4nl_block, dequant_iq4xs_block, dequant_q4_0_block, dequant_q4_1_block,
    dequant_q4k_block,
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
            serde_json::from_str(include_str!("fixtures/ggml_4bit.json")).unwrap();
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

    fn check_cpu<const N: usize>(&self, what: &str, decode: fn(&[u8], &mut [f32; N])) {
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

#[test]
fn cpu_decoders_match_ggml() {
    Reference::load("q4_0").check_cpu("CPU Q4_0", dequant_q4_0_block);
    Reference::load("q4_1").check_cpu("CPU Q4_1", dequant_q4_1_block);
    Reference::load("q4_k").check_cpu("CPU Q4_K", dequant_q4k_block);
    Reference::load("iq4_nl").check_cpu("CPU IQ4_NL", dequant_iq4nl_block);
    Reference::load("iq4_xs").check_cpu("CPU IQ4_XS", dequant_iq4xs_block);
}

#[test]
#[ignore] // requires GPU
fn gpu_dequant_q4_1_matches_ggml() {
    let r = Reference::load("q4_1");
    r.assert_matches("dequant_q4_1", &gpu().dequant_q4_1(&r.raw, r.blocks()));
}

#[test]
#[ignore] // requires GPU
fn gpu_dequant_q4k_matches_ggml() {
    let r = Reference::load("q4_k");
    r.assert_matches("dequant_q4k", &gpu().dequant_q4k(&r.raw, r.blocks()));
}

#[test]
#[ignore] // requires GPU
fn gpu_matvec_q4_0_matches_ggml() {
    let gpu = gpu();
    Reference::load("q4_0").check_matvec("dequant_matvec_q4_0", |raw, x, rows, blocks, batch| {
        gpu.dequant_matvec_q4_0(raw, x, rows, blocks, batch)
    });
}

#[test]
#[ignore] // requires GPU
fn gpu_matvec_q4_1_matches_ggml() {
    let gpu = gpu();
    Reference::load("q4_1").check_matvec("dequant_matvec_q4_1", |raw, x, rows, blocks, batch| {
        gpu.dequant_matvec_q4_1(raw, x, rows, blocks, batch)
    });
}

#[test]
#[ignore] // requires GPU
fn gpu_matvec_q4k_matches_ggml() {
    let gpu = gpu();
    Reference::load("q4_k").check_matvec("dequant_matvec_q4k", |raw, x, rows, blocks, batch| {
        gpu.dequant_matvec_q4k(raw, x, rows, blocks, batch)
    });
}

#[test]
#[ignore] // requires GPU
fn gpu_matvec_iq4nl_matches_ggml() {
    let gpu = gpu();
    Reference::load("iq4_nl")
        .check_matvec("dequant_matvec_iq4nl", |raw, x, rows, blocks, batch| {
            gpu.dequant_matvec_iq4nl(raw, x, rows, blocks, batch)
        });
}

#[test]
#[ignore] // requires GPU
fn gpu_matvec_iq4xs_matches_ggml() {
    let gpu = gpu();
    Reference::load("iq4_xs")
        .check_matvec("dequant_matvec_iq4xs", |raw, x, rows, blocks, batch| {
            gpu.dequant_matvec_iq4xs(raw, x, rows, blocks, batch)
        });
}
