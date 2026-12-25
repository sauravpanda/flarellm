//! 4-bit / 6-bit Qwen3 on the packed CPU kernels.
//!
//! The synthetic model mixes Q4_K, Q6_K and Q4_0 projections with a Q6_K tied
//! embedding. The packed, zero-copy model must stay borrowed from the source
//! bytes and track a reference built from the loader's f32 dequantization
//! (`dequantize_tensor`, a port of ggml's `dequantize_row_*`), which shares no
//! code with the matvec kernels.
use flare_core::model::{ByteSource, Model, ModelWeights};
use flare_core::tensor::Tensor;
use flare_loader::{gguf::GgufFile, weights::*};
use std::{io::Cursor, sync::Arc};

#[path = "support/q4_qwen3.rs"]
mod q4_qwen3;

fn empty() -> Tensor {
    Tensor::from_vec(Vec::new(), &[0]).unwrap()
}

fn packed_model(bytes: &[u8]) -> (Model, ByteSource) {
    let source: ByteSource = Arc::new(bytes.to_vec());
    let gguf = GgufFile::parse_header(&mut Cursor::new(bytes)).unwrap();
    let mut loaded = load_model_weights_zero_copy(&gguf, source.clone()).unwrap();
    let raw = loaded
        .raw_layers
        .take()
        .expect("every projection is packed");
    let weights = std::mem::replace(
        &mut loaded.weights,
        ModelWeights {
            token_embedding: empty(),
            layers: Vec::new(),
            output_norm: empty(),
            output_weight: empty(),
            rope_factors: None,
            graph: None,
        },
    );
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw);
    model
        .set_quantized_token_embedding(loaded.token_embedding.expect("packed Q6_K embedding"))
        .unwrap();
    model
        .set_quantized_output_weight(loaded.output.expect("tied output"))
        .unwrap();
    assert!(model.ensure_quantized_output_weight());
    (model, source)
}

fn f32_model(bytes: &[u8]) -> Model {
    let mut reader = Cursor::new(bytes);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    Model::new(gguf.to_model_config().unwrap(), weights)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &x)| if x > b.1 { (i, x) } else { b },
        )
        .0
}

/// RMS of `a - b` relative to the RMS of the reference `b`.
fn rms_err(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

#[test]
fn zero_copy_q4_model_borrows_every_packed_tensor() {
    let file = q4_qwen3::model();
    let source: ByteSource = Arc::new(file.clone());
    let gguf = GgufFile::parse_header(&mut Cursor::new(file.as_slice())).unwrap();
    let loaded = load_model_weights_zero_copy(&gguf, source.clone()).unwrap();
    let base = (*source).as_ref().as_ptr() as usize;
    let end = base + (*source).as_ref().len();
    let inside = |w: &flare_core::model::RawWeight| {
        let ptr = w.data.as_ptr() as usize;
        w.data.is_borrowed() && ptr >= base && ptr + w.data.len() <= end
    };
    use flare_core::model::WeightFormat::{Q4K, Q4_0, Q6K};
    let layers = loaded.raw_layers.as_ref().expect("all projections packed");
    let formats: Vec<_> = layers
        .iter()
        .map(|l| {
            for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down] {
                assert!(inside(w), "projection copied out of the source");
            }
            (l.wq.format, l.wv.format, l.w_down.format)
        })
        .collect();
    assert_eq!(formats, [(Q4K, Q6K, Q6K), (Q4_0, Q4_0, Q4_0)]);
    let embedding = loaded.token_embedding.as_ref().unwrap();
    let output = loaded.output.as_ref().unwrap();
    assert_eq!(embedding.format, Q6K);
    assert!(inside(embedding) && inside(output));
    assert_eq!(
        embedding.data.as_ptr(),
        output.data.as_ptr(),
        "tied head shares bytes"
    );
    // Nothing large was decoded: only norms are owned f32 tensors.
    assert!(loaded.weights.token_embedding.data().is_empty());
    assert!(loaded
        .weights
        .layers
        .iter()
        .all(|l| l.wq.data().is_empty() && l.w_down.data().is_empty()));
}

#[test]
fn packed_q4_q6_kernels_track_the_dequantized_f32_reference() {
    let file = q4_qwen3::model();
    let (mut packed, _source) = packed_model(&file);
    let mut reference = f32_model(&file);

    // Embedding rows dequantize exactly like the loader's table.
    for token in [0u32, 1, 100, 127] {
        assert_eq!(packed.embed_token(token), reference.embed_token(token));
    }

    // Prefill, then teacher-forced decode on the reference's greedy tokens,
    // so a single near-tie cannot desynchronize the comparison.
    let prompt = [3u32, 17, 42, 9, 120];
    let mut p = packed.forward_prefill(&prompt);
    let mut r = reference.forward_prefill(&prompt);
    let steps = 32;
    let (mut errors, mut agree) = (Vec::new(), 0);
    for step in 0..steps {
        errors.push(rms_err(p.data(), r.data()));
        let token = argmax(r.data());
        agree += usize::from(argmax(p.data()) == token);
        let pos = prompt.len() + step;
        p = packed.forward(token as u32, pos);
        r = reference.forward(token as u32, pos);
    }
    // Q8_0 activation rounding costs ~1% RMS here (the existing Q8_0
    // weights land at ~2% on the same model). Random weights make an
    // occasional position sensitive, so bound the typical step, not every
    // one. A wrong block layout gives errors near 100% at every step.
    errors.sort_by(f32::total_cmp);
    let (median, p90, worst) = (errors[steps / 2], errors[steps * 9 / 10], errors[steps - 1]);
    assert!(
        median < 0.03 && p90 < 0.06 && worst < 0.3,
        "RMS logit error median {median}, p90 {p90}, worst {worst}"
    );
    // Near-ties may flip a few greedy choices.
    assert!(agree >= steps * 3 / 4, "greedy agreement {agree}/{steps}");

    // The fused greedy path picks the same token as the full logits.
    packed.reset();
    let logits = packed.forward_prefill(&prompt);
    let first = argmax(logits.data()) as u32;
    let full = packed.forward(first, prompt.len());
    packed.reset();
    packed.forward_prefill(&prompt);
    let (greedy, value) = packed.forward_greedy(first, prompt.len());
    assert_eq!(greedy as usize, argmax(full.data()));
    assert!((value - full.data()[greedy as usize]).abs() < 1e-4);
}
