# `ml`

Portable `#![no_std]` ML primitives for Rattle (uses only `core` implicitly via `rattle_library`, `proved = False`, `crate_edition = "2024"`):

- **`floats`**: IEEE 754 `F16` (binary16), `Bf16` (bfloat16), OCP `Fp8E4M3Fn`, OCP `Fp8E5M2` with round-to-nearest-even `f32` conversions, plus software flush-to-zero (`ftz_f32`).
- **`quant`**: GGML-compatible `Q4_0` and `Q8_0` block dequantization, `Q8_0` quantization, `dot_q4_0_f32`, and exact `i32`-accumulating `dot_q8_0_q8_0`.
- **`activations`**: `sqrt_f32`, `exp_f32`, `tanh_f32`, `sigmoid_f32`, `silu_f32`, `erf_f32`, `erfc_f32` (Cody 1969 double-precision rational evaluation), `gelu_exact_f32`, `gelu_tanh_f32`, `softmax_inplace` (explicit `-inf`/`+inf`/`NaN` handling), and `rmsnorm`.

All code avoids `unsafe`, `std`, `union`, and generic `const` arithmetic so it compiles under both `rustc` and Rattle's `.rs` dialect. Native hardware MIR types/instructions (`f16`/`bf16`/`fp8`, `vcvtdq2ps`, `vpdpbusd`) remain tracked in `rattle/docs/ML_AUDIT_RESPONSE.md`.
