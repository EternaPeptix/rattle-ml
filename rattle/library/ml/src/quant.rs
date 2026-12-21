// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Portable GGML-compatible `Q4_0` and `Q8_0` block quantization, dequantization, and dot products.

use crate::floats::{f16_bits_to_f32, f32_to_f16_bits};

pub const Q4_0_GROUP: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18; // 2-byte f16 scale + 16 packed nibble bytes

pub const Q8_0_GROUP: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34; // 2-byte f16 scale + 32 i8 weights

#[inline]
fn read_u16_le(bytes: &[u8], at: usize) -> u16 {
    (bytes[at] as u16) | ((bytes[at + 1] as u16) << 8)
}

#[inline]
fn write_u16_le(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at] = (value & 0xff) as u8;
    bytes[at + 1] = (value >> 8) as u8;
}

/// Dequantize a single 32-element `Q4_0` block (`18` bytes) into `out` (`32` floats).
/// Uses the GGML split nibble layout: low nibbles map to indices `0..16`, high nibbles to `16..32`.
pub fn dequantize_q4_0(block: &[u8], out: &mut [f32]) -> bool {
    if block.len() < Q4_0_BLOCK_BYTES || out.len() < Q4_0_GROUP {
        return false;
    }
    let scale = f16_bits_to_f32(read_u16_le(block, 0));
    let mut i = 0;
    while i < 16 {
        let packed = block[2 + i];
        let lo = ((packed & 0x0f) as i32) - 8;
        let hi = ((packed >> 4) as i32) - 8;
        out[i] = (lo as f32) * scale;
        out[i + 16] = (hi as f32) * scale;
        i += 1;
    }
    true
}

/// Dot product between a `Q4_0` block (`18` bytes) and a `32`-element `f32` activation slice.
pub fn dot_q4_0_f32(block: &[u8], x: &[f32]) -> Option<f32> {
    if block.len() < Q4_0_BLOCK_BYTES || x.len() < Q4_0_GROUP {
        return None;
    }
    let scale = f16_bits_to_f32(read_u16_le(block, 0));
    let mut acc: f32 = 0.0;
    let mut i = 0;
    while i < 16 {
        let packed = block[2 + i];
        let lo = ((packed & 0x0f) as i32) - 8;
        let hi = ((packed >> 4) as i32) - 8;
        acc += (lo as f32) * x[i];
        acc += (hi as f32) * x[i + 16];
        i += 1;
    }
    Some(acc * scale)
}

/// Quantize `32` finite `f32` values into a `Q8_0` block (`34` bytes).
///
/// Returns `false` if slices are too short or if any element is `NaN` or infinite (avoiding
/// silent corruption of `NaN` to `0` or `0.0 * Inf = NaN` across lanes on dequantization).
/// Finite `amax` values whose `amax / 127.0` exceeds `f16` max (`65504.0`) saturate the scale
/// to `65504.0`.
pub fn quantize_q8_0(src: &[f32], block: &mut [u8]) -> bool {
    if src.len() < Q8_0_GROUP || block.len() < Q8_0_BLOCK_BYTES {
        return false;
    }
    let mut amax: f32 = 0.0;
    let mut i = 0;
    while i < Q8_0_GROUP {
        let v = src[i].abs();
        if v.is_nan() || v == f32::INFINITY {
            return false;
        }
        if v > amax {
            amax = v;
        }
        i += 1;
    }
    let raw_scale = amax / 127.0;
    let scale = if raw_scale > 65504.0 { 65504.0 } else { raw_scale };
    let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    write_u16_le(block, 0, f32_to_f16_bits(scale));
    let mut j = 0;
    while j < Q8_0_GROUP {
        let scaled = src[j] * inv_scale;
        let rounded = if scaled >= 0.0 {
            scaled + 0.5
        } else {
            scaled - 0.5
        };
        let clamped = if rounded > 127.0 {
            127.0
        } else if rounded < -127.0 {
            -127.0
        } else {
            rounded
        };
        block[2 + j] = (clamped as i8) as u8;
        j += 1;
    }
    true
}

/// Dequantize a single `Q8_0` block (`34` bytes) into `32` `f32` values.
pub fn dequantize_q8_0(block: &[u8], out: &mut [f32]) -> bool {
    if block.len() < Q8_0_BLOCK_BYTES || out.len() < Q8_0_GROUP {
        return false;
    }
    let scale = f16_bits_to_f32(read_u16_le(block, 0));
    let mut i = 0;
    while i < Q8_0_GROUP {
        let q = (block[2 + i] as i8) as i32;
        out[i] = (q as f32) * scale;
        i += 1;
    }
    true
}

/// Dot product between two `Q8_0` blocks using exact `i32` accumulation (portable `vpdpbusd`
/// reference semantics).
pub fn dot_q8_0_q8_0(a: &[u8], b: &[u8]) -> Option<f32> {
    if a.len() < Q8_0_BLOCK_BYTES || b.len() < Q8_0_BLOCK_BYTES {
        return None;
    }
    let scale_a = f16_bits_to_f32(read_u16_le(a, 0));
    let scale_b = f16_bits_to_f32(read_u16_le(b, 0));
    let mut sum: i32 = 0;
    let mut i = 0;
    while i < Q8_0_GROUP {
        let qa = (a[2 + i] as i8) as i32;
        let qb = (b[2 + i] as i8) as i32;
        sum = sum.wrapping_add(qa * qb);
        i += 1;
    }
    Some((sum as f32) * (scale_a * scale_b))
}
