//! Core inference engine for Flare LLM.
//!
//! This crate contains everything needed to run LLM inference once model
//! weights are loaded: tensor operations, the Llama transformer forward pass,
//! KV cache, sampling strategies, tokenization, and the generation loop.
//!
//! # Quick Start
//!
//! ```rust,ignore
//! use flare_core::model::Model;
//! use flare_core::generate::Generator;
//! use flare_core::sampling::SamplingParams;
//!
//! let mut model = Model::new(config, weights);
//! let mut gen = Generator::new(&mut model, SamplingParams::default());
//! let tokens = gen.generate(&prompt, 128, None, || 0.5, |tok, _| true);
//! ```

pub mod arch;
pub mod attention;
pub mod chat;
pub mod config;
pub mod decision;
pub mod error;
pub mod gemm;
pub mod generate;
pub mod json_constraint;
pub mod kv_cache;
pub mod lora;
pub mod memory;
pub mod model;
pub mod sampling;
pub mod tensor;
pub mod tokenizer;
pub mod tools;
pub mod weight_bytes;

pub use config::ModelConfig;
pub use error::{FlareError, ModelError};
pub use generate::Generator;
pub use lora::{LoraAdapter, LoraError, LoraLayerWeights};
pub use model::CpuBackend;
pub use tensor::Tensor;
