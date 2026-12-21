// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Sub-32-bit floating-point formats (`f16`, `bf16`, `fp8_e4m3fn`, `fp8_e5m2`) and software
//! flush-to-zero (`ftz_f32`).
//!
//! All conversions implement IEEE 754 round-to-nearest-even (`RNE`) using pure integer bit
//! manipulation with zero `unsafe`.

/// Flush IEEE 754 binary32 subnormal values to signed zero (software equivalent of MXCSR FTZ/DAZ).
#[inline]
pub fn ftz_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = bits & 0x7f80_0000;
    if exp == 0 {
        f32::from_bits(bits & 0x8000_0000)
    } else {
        x
    }
}

/// IEEE 754 binary16 (1 sign, 5 exponent, 10 mantissa, bias 15).
/// Note: derived `PartialEq`/`Eq` compare raw bit representations (`+0.0 != -0.0`, `NaN == NaN`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct F16(pub u16);

impl F16 {
    pub const ZERO: F16 = F16(0x0000);
    pub const NEG_ZERO: F16 = F16(0x8000);
    pub const ONE: F16 = F16(0x3c00);
    pub const INFINITY: F16 = F16(0x7c00);
    pub const NEG_INFINITY: F16 = F16(0xfc00);
    pub const NAN: F16 = F16(0x7e00);

    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn from_bits(bits: u16) -> F16 {
        F16(bits)
    }

    #[inline]
    pub fn from_f32(x: f32) -> F16 {
        F16(f32_to_f16_bits(x))
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        f16_bits_to_f32(self.0)
    }
}

/// Brain Floating Point 16 (1 sign, 8 exponent, 7 mantissa, bias 127).
/// Note: derived `PartialEq`/`Eq` compare raw bit representations (`+0.0 != -0.0`, `NaN == NaN`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Bf16 {
    pub const ZERO: Bf16 = Bf16(0x0000);
    pub const ONE: Bf16 = Bf16(0x3f80);
    pub const INFINITY: Bf16 = Bf16(0x7f80);
    pub const NEG_INFINITY: Bf16 = Bf16(0xff80);
    pub const NAN: Bf16 = Bf16(0x7fc0);

    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn from_bits(bits: u16) -> Bf16 {
        Bf16(bits)
    }

    #[inline]
    pub fn from_f32(x: f32) -> Bf16 {
        Bf16(f32_to_bf16_bits(x))
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        bf16_bits_to_f32(self.0)
    }
}

/// OCP FP8 E4M3FN (1 sign, 4 exponent, 3 mantissa, bias 7, finite + NaN only, max 448.0).
/// NaN encodings are `0x7f` and `0xff`; there is no infinity (`SATFINITE`: `±Inf` saturates to `±448.0`).
/// Note: derived `PartialEq`/`Eq` compare raw bit representations (`+0.0 != -0.0`, `NaN == NaN`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Fp8E4M3Fn(pub u8);

impl Fp8E4M3Fn {
    pub const ZERO: Fp8E4M3Fn = Fp8E4M3Fn(0x00);
    pub const MAX: Fp8E4M3Fn = Fp8E4M3Fn(0x7e);
    pub const NAN: Fp8E4M3Fn = Fp8E4M3Fn(0x7f);

    #[inline]
    pub const fn to_bits(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn from_bits(bits: u8) -> Fp8E4M3Fn {
        Fp8E4M3Fn(bits)
    }

    #[inline]
    pub fn from_f32(x: f32) -> Fp8E4M3Fn {
        Fp8E4M3Fn(f32_to_fp8_e4m3fn_bits(x))
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        fp8_e4m3fn_bits_to_f32(self.0)
    }
}

/// OCP FP8 E5M2 (1 sign, 5 exponent, 2 mantissa, bias 15, IEEE-style Inf and NaN).
/// Note: derived `PartialEq`/`Eq` compare raw bit representations (`+0.0 != -0.0`, `NaN == NaN`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Fp8E5M2(pub u8);

impl Fp8E5M2 {
    pub const ZERO: Fp8E5M2 = Fp8E5M2(0x00);
    pub const INFINITY: Fp8E5M2 = Fp8E5M2(0x7c);
    pub const NEG_INFINITY: Fp8E5M2 = Fp8E5M2(0xfc);
    pub const NAN: Fp8E5M2 = Fp8E5M2(0x7e);

    #[inline]
    pub const fn to_bits(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn from_bits(bits: u8) -> Fp8E5M2 {
        Fp8E5M2(bits)
    }

    #[inline]
    pub fn from_f32(x: f32) -> Fp8E5M2 {
        Fp8E5M2(f32_to_fp8_e5m2_bits(x))
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        fp8_e5m2_bits_to_f32(self.0)
    }
}

/// Convert IEEE 754 `binary16` bits to `f32`.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal f16 value.
            let mut m = mant;
            let mut e: u32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            // Canonical quiet NaN preserving sign and payload bits.
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Convert `f32` to IEEE 754 `binary16` bits with round-to-nearest-even.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7c00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_mant = (mant >> 13) as u16;
        let rem = mant & 0x1fff;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) == 1);
        return sign | ((h_exp | h_mant) + (round_up as u16));
    }

    // Subnormal or underflow to signed zero.
    if unbiased < -25 {
        return sign;
    }
    let full = mant | 0x0080_0000;
    let shift = (-14 - unbiased + 13) as u32;
    if shift >= 32 {
        return sign;
    }
    let h_mant = (full >> shift) as u16;
    let rem_mask = (1u32 << shift) - 1;
    let rem = full & rem_mask;
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && (h_mant & 1) == 1);
    sign | (h_mant + (round_up as u16))
}

/// Convert `bfloat16` bits to `f32`.
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Convert `f32` to `bfloat16` bits with round-to-nearest-even (preserving NaN as quiet NaN).
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = bits & 0x7f80_0000;
    let mant = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && mant != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Convert OCP FP8 E4M3FN bits to `f32`.
pub fn fp8_e4m3fn_bits_to_f32(v: u8) -> f32 {
    let sign = ((v as u32) & 0x80) << 24;
    let exp = ((v >> 3) & 0x0f) as u32;
    let mant = (v & 0x07) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: u32 = 127 - 7 + 1;
            while (m & 0x08) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x07;
            sign | (e << 23) | (m << 20)
        }
    } else if exp == 0x0f && mant == 0x07 {
        sign | 0x7fc0_0000
    } else {
        sign | ((exp + (127 - 7)) << 23) | (mant << 20)
    };
    f32::from_bits(bits)
}

/// Convert `f32` to OCP FP8 E4M3FN bits with round-to-nearest-even and OCP `SATFINITE`
/// saturation to `±448.0` (including `±Infinity`; `NaN` maps to `NaN`).
pub fn f32_to_fp8_e4m3fn_bits(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return if mant == 0 {
            sign | 0x7e
        } else {
            sign | 0x7f
        };
    }

    let unbiased = exp - 127;
    if unbiased > 8 {
        return sign | 0x7e;
    }
    if unbiased == 8 {
        // Max finite E4M3FN is 1.75 * 2^8 = 448.0 (mantissa 0b110).
        // Round-to-nearest-even tie between 448.0 and 480.0 (NaN slot): saturate to 448.0.
        let m3 = mant >> 20;
        if m3 >= 6 {
            return sign | 0x7e;
        }
        let rem = mant & 0x000f_ffff;
        let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) == 1);
        let q = (m3 as u8) + (round_up as u8);
        return sign | ((15u8 << 3) | q);
    }
    if unbiased >= -6 {
        let e4 = ((unbiased + 7) as u8) << 3;
        let m3 = (mant >> 20) as u8;
        let rem = mant & 0x000f_ffff;
        let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) == 1);
        return sign | ((e4 | m3) + (round_up as u8));
    }
    if unbiased < -10 {
        return sign;
    }
    let full = mant | 0x0080_0000;
    let shift = (-6 - unbiased + 20) as u32;
    if shift >= 32 {
        return sign;
    }
    let m3 = (full >> shift) as u8;
    let rem_mask = (1u32 << shift) - 1;
    let rem = full & rem_mask;
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && (m3 & 1) == 1);
    sign | (m3 + (round_up as u8))
}

/// Convert OCP FP8 E5M2 bits to `f32`.
pub fn fp8_e5m2_bits_to_f32(v: u8) -> f32 {
    let sign = ((v as u32) & 0x80) << 24;
    let exp = ((v >> 2) & 0x1f) as u32;
    let mant = (v & 0x03) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: u32 = 127 - 15 + 1;
            while (m & 0x04) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03;
            sign | (e << 23) | (m << 21)
        }
    } else if exp == 0x1f {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 21)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 21)
    };
    f32::from_bits(bits)
}

/// Convert `f32` to OCP FP8 E5M2 bits with round-to-nearest-even.
pub fn f32_to_fp8_e5m2_bits(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c;
        }
        let payload = ((mant >> 21) as u8) | 0x02;
        return sign | 0x7c | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c;
    }
    if unbiased >= -14 {
        let e5 = ((unbiased + 15) as u8) << 2;
        let m2 = (mant >> 21) as u8;
        let rem = mant & 0x001f_ffff;
        let round_up = rem > 0x0010_0000 || (rem == 0x0010_0000 && (m2 & 1) == 1);
        return sign | ((e5 | m2) + (round_up as u8));
    }
    if unbiased < -17 {
        return sign;
    }
    let full = mant | 0x0080_0000;
    let shift = (-14 - unbiased + 21) as u32;
    if shift >= 32 {
        return sign;
    }
    let m2 = (full >> shift) as u8;
    let rem_mask = (1u32 << shift) - 1;
    let rem = full & rem_mask;
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && (m2 & 1) == 1);
    sign | (m2 + (round_up as u8))
}
