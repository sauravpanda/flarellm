//! Models whose layer matrices are stored in formats without a packed CPU
//! kernel must run on every load path: Q5_0 is converted to Q8_0, F16 stays f32.
use flare_core::model::{Model, ModelWeights, RawLayerWeights, WeightFormat};
use flare_loader::{gguf::GgufFile, weights::*, GgufError};
use std::{collections::HashMap, io::Cursor, sync::Arc};

/// Two-layer Llama with Q8_0 projections and F32 everything else.
const MODEL: &[u8] = include_bytes!("fixtures/rope/gqa.gguf");
const F16: u32 = 1;
const Q5_0: u32 = 6;
const Q5_1: u32 = 7;
const PROMPT: [u32; 6] = [2, 4, 7, 11, 30, 5];

fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 112;
    if exponent <= 0 {
        return sign; // tiny weights become zero
    }
    assert!(exponent < 31, "{value} is out of range for F16");
    sign | (((exponent as u32) << 10) + (((bits & 0x7f_ffff) + 0x1000) >> 13)) as u16
}

fn encode(kind: u32, weights: &[f32]) -> Vec<u8> {
    match kind {
        F16 => weights
            .iter()
            .flat_map(|&w| f16_bits(w).to_le_bytes())
            .collect(),
        // ggml's layout: scale, 32 high bits, then the low nibbles of weights
        // j and j + 16 in byte j.
        Q5_0 => weights
            .chunks_exact(32)
            .flat_map(|block| {
                let max = block
                    .iter()
                    .fold(0f32, |m, &w| if w.abs() > m.abs() { w } else { m });
                let scale = max / -16.0;
                let q: Vec<u8> = block
                    .iter()
                    .map(|w| {
                        let q = if scale == 0.0 { 0.0 } else { w / scale };
                        (q + 16.5).clamp(0.0, 31.0) as u8
                    })
                    .collect();
                let high = (0..32).fold(0u32, |h, j| h | u32::from(q[j] >> 4) << j);
                let mut out = f16_bits(scale).to_le_bytes().to_vec();
                out.extend(high.to_le_bytes());
                out.extend((0..16).map(|j| (q[j] & 15) | (q[j + 16] & 15) << 4));
                out
            })
            .collect(),
        Q5_1 => vec![0; weights.len() / 32 * 24],
        _ => unreachable!(),
    }
}

/// [`MODEL`] with every tensor `convert` names re-encoded in that GGML type.
fn transcode(convert: impl Fn(&str) -> Option<u32>) -> Vec<u8> {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let tensors = gguf.load_all_tensors(&mut reader).unwrap();
    let entry = |name: &str| [&(name.len() as u64).to_le_bytes()[..], name.as_bytes()].concat();
    let first = entry(&gguf.tensors[0].name);
    let table = MODEL.windows(first.len()).position(|w| w == first).unwrap();
    let (mut header, mut data) = (MODEL[..table].to_vec(), Vec::new());
    let mut old = table;
    for info in &gguf.tensors {
        // name, dimension count, dimensions, type, offset
        let type_at = old + 8 + info.name.len() + 4 + 8 * info.dimensions.len();
        header.extend(&MODEL[old..type_at]);
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        match convert(&info.name) {
            Some(kind) => {
                header.extend(kind.to_le_bytes());
                header.extend((data.len() as u64).to_le_bytes());
                data.extend(encode(kind, tensors[&info.name].data()));
            }
            None => {
                header.extend(&MODEL[type_at..type_at + 4]);
                header.extend((data.len() as u64).to_le_bytes());
                data.extend(&MODEL[start..start + info.byte_size() as usize]);
            }
        }
        data.resize(data.len().next_multiple_of(32), 0);
        old = type_at + 12;
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(data);
    header
}

fn is_layer_matrix(name: &str) -> bool {
    name.contains("ffn_") && !name.contains("norm")
        || name.contains("attn_") && !name.contains("norm")
}

/// Prefill, then three decode steps of fixed tokens.
fn logits(gguf: &GgufFile, weights: ModelWeights, raw: Option<Vec<RawLayerWeights>>) -> Vec<f32> {
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    if let Some(raw) = raw {
        model.set_raw_weights(raw);
    }
    model.warmup(); // where the browser build used to trap
    let mut out = model.forward_prefill(&PROMPT).data().to_vec();
    for (i, token) in [9, 40, 3].into_iter().enumerate() {
        out.extend(model.forward(token, PROMPT.len() + i).data());
    }
    out
}

fn chunked(gguf: &GgufFile, file: &[u8]) -> (ModelWeights, Option<Vec<RawLayerWeights>>) {
    let skip = matmul_skip_set(gguf).unwrap();
    let (mut tensors, mut raw_map) = (HashMap::new(), HashMap::new());
    for info in &gguf.tensors {
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        let bytes = &file[start..start + info.byte_size() as usize];
        let skip = skip.contains(&info.name);
        let (tensor, raw) = GgufFile::decode_tensor_from_bytes(info, bytes, skip, skip).unwrap();
        tensors.insert(info.name.clone(), tensor);
        raw_map.extend(raw.map(|raw| (info.name.clone(), raw)));
    }
    assemble_model_weights_from_maps(gguf, tensors, raw_map).unwrap()
}

/// Every load path against the plain f32 model; returns the browser path's
/// layer formats, or `None` when it runs on f32.
fn check(file: &[u8], tolerance: f32) -> Option<Vec<WeightFormat>> {
    let mut reader = Cursor::new(file);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let expected = logits(&gguf, load_model_weights(&gguf, &mut reader).unwrap(), None);

    let browser = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    let formats = browser.1.as_ref().map(|layers| {
        let all = layers.iter().flat_map(|l| {
            [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].map(|w| w.format)
        });
        all.collect()
    });
    let with_raw = load_model_weights_with_raw_opt(&gguf, &mut reader, false).unwrap();
    let mapped = load_model_weights_zero_copy(&gguf, Arc::new(file.to_vec())).unwrap();
    for (label, (weights, raw)) in [
        ("browser", browser),
        ("browser, chunked", chunked(&gguf, file)),
        ("raw and f32", with_raw),
        ("zero-copy", (mapped.weights, mapped.raw_layers)),
    ] {
        let actual = logits(&gguf, weights, raw);
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() <= tolerance, "{label} logit {i}: {a} vs {e}");
        }
    }
    // Attaching packed weights again must not bring back a format without a kernel.
    let again: Vec<_> = (0..2)
        .map(|layer| load_packed_layer_weights(&gguf, &mut reader, layer).unwrap())
        .collect();
    assert_eq!(again.iter().all(Option::is_some), formats.is_some());
    for layer in again.iter().flatten() {
        assert!(flare_core::model::raw_weight_cpu_dispatchable(&layer.wq));
        assert!(flare_core::model::raw_weight_cpu_dispatchable(
            &layer.w_down
        ));
    }
    formats
}

#[test]
fn q5_0_layers_run_packed_as_q8_0() {
    // One fallback tensor, as in Q4_K_M files with odd layer sizes.
    let one = transcode(|name| (name == "blk.1.ffn_down.weight").then_some(Q5_0));
    let formats = check(&one, 0.08).expect("packed");
    assert!(formats.iter().all(|f| *f == WeightFormat::Q8_0));
    let all = transcode(|name| is_layer_matrix(name).then_some(Q5_0));
    let formats = check(&all, 0.08).expect("packed");
    assert!(formats.iter().all(|f| *f == WeightFormat::Q8_0));
}

#[test]
fn f16_layers_run_as_f32() {
    let all = transcode(|name| is_layer_matrix(name).then_some(F16));
    assert!(check(&all, 1e-4).is_none());
    // Decoding is packed for all layers or none, so one F16 matrix decides.
    let one = transcode(|name| (name == "blk.0.attn_v.weight").then_some(F16));
    assert!(check(&one, 0.08).is_none());
}

#[test]
fn a_format_without_a_decoder_is_an_error() {
    let file = transcode(|name| (name == "blk.0.ffn_up.weight").then_some(Q5_1));
    let mut reader = Cursor::new(&file[..]);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    assert!(matches!(
        load_model_weights_with_raw_opt(&gguf, &mut reader, true),
        Err(GgufError::UnsupportedQuant(_))
    ));
}
