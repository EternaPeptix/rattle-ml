// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Portable ML numeric formats, quantization block kernels, and activation functions.
//!
//! Provides software implementations of IEEE 754 `binary16` (`f16`), `bfloat16` (`bf16`),
//! OCP `fp8_e4m3fn`, OCP `fp8_e5m2`, GGML-style `Q4_0` / `Q8_0` dequantization and dot products,
//! `erf` / `erfc`, `gelu`, `silu`, `sigmoid`, `softmax`, `rmsnorm`, and software flush-to-zero
//! helpers (`ftz_f32`) for environments without hardware sub-32-bit MIR types or MXCSR FTZ/DAZ.
//!
//! This crate uses only `core` (`#![no_std]`) and compiles cleanly under both standard `rustc`
//! and Rattle's `.rs` dialect (no `unsafe`, no `const` generic arithmetic, no `union`).

#![no_std]

pub mod activations;
pub mod floats;
pub mod quant;

pub use activations::{
    erf_f32, erfc_f32, exp_f32, gelu_exact_f32, gelu_tanh_f32, rmsnorm, sigmoid_f32, silu_f32,
    softmax_inplace, sqrt_f32, tanh_f32,
};
pub use floats::{Bf16, F16, Fp8E4M3Fn, Fp8E5M2, ftz_f32};
pub use quant::{
    Q4_0_BLOCK_BYTES, Q4_0_GROUP, Q8_0_BLOCK_BYTES, Q8_0_GROUP, dequantize_q4_0, dequantize_q8_0,
    dot_q4_0_f32, dot_q8_0_q8_0, quantize_q8_0,
};
