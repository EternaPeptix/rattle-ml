// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Portable `#![no_std]` ML activation and normalization functions (`erf`, `erfc`, `gelu`,
//! `silu`, `sigmoid`, `tanh`, `exp`, `softmax`, `rmsnorm`).

/// Square root `sqrt(x)` in `f64` using IEEE 754 bit scaling and Newton-Raphson (`#![no_std]`).
fn sqrt_f64(xd: f64) -> f64 {
    if xd.is_nan() || xd < 0.0 {
        return f64::NAN;
    }
    if xd == 0.0 || xd == f64::INFINITY {
        return xd;
    }
    let bits = xd.to_bits();
    let guess_bits = (bits >> 1).wrapping_add(0x1ff8_0000_0000_0000);
    let mut y = f64::from_bits(guess_bits);
    let mut i = 0;
    while i < 7 {
        y = 0.5 * (y + xd / y);
        i += 1;
    }
    y
}

/// Square root `sqrt(x)` in `f32` using IEEE 754 bit scaling and Newton-Raphson in `f64`
/// (`#![no_std]` compatible without `std::f32::sqrt`).
pub fn sqrt_f32(x: f32) -> f32 {
    sqrt_f64(x as f64) as f32
}

/// Natural exponential `e^x` in `f32` via range reduction `x = k * ln(2) + r` and minimax polynomial.
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 88.722_84 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    let xd = x as f64;
    let inv_ln2: f64 = 1.442_695_040_888_963_4;
    let ln2_hi: f64 = 0.693_147_180_559_945_3;
    let kf = xd * inv_ln2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = xd - (k as f64) * ln2_hi;
    // Degree-7 Taylor polynomial over |r| <= ln(2)/2 has error < 1e-10.
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    ldexp_f64(poly, k) as f32
}

#[inline]
fn ldexp_f64(x: f64, k: i32) -> f64 {
    let mut rem = k;
    let mut val = x;
    while rem > 0 {
        let step = if rem > 1000 { 1000 } else { rem };
        val *= f64::from_bits(((step + 1023) as u64) << 52);
        rem -= step;
    }
    while rem < 0 {
        let step = if rem < -1000 { -1000 } else { rem };
        val *= f64::from_bits(((step + 1023) as u64) << 52);
        rem -= step;
    }
    val
}

/// Hyperbolic tangent `tanh(x)` in `f32`, evaluated in `f64` to avoid cancellation near zero.
pub fn tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x >= 10.0 {
        return 1.0;
    }
    if x <= -10.0 {
        return -1.0;
    }
    let ax = (x as f64).abs();
    let t = if ax < 1.0e-5 {
        let x2 = ax * ax;
        ax * (1.0 - x2 * (1.0 / 3.0))
    } else {
        let e = exp_f64(-2.0 * ax);
        (1.0 - e) / (1.0 + e)
    };
    (if x < 0.0 { -t } else { t }) as f32
}

/// Logistic sigmoid `1 / (1 + e^-x)` in `f32`.
pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + exp_f32(-x))
    } else {
        let e = exp_f32(x);
        e / (1.0 + e)
    }
}

/// SiLU / Swish activation `x * sigmoid(x)`.
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    x * sigmoid_f32(x)
}

/// Error function `erf(x)` in `f32` using Sun/fdlibm-style rational approximations evaluated in `f64`
/// (full `f32` precision, avoiding catastrophic cancellation).
pub fn erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let ax = (x as f64).abs();
    if ax >= 6.0 {
        return if x < 0.0 { -1.0 } else { 1.0 };
    }
    let y = if ax <= 0.46875 {
        erf_small_f64(ax)
    } else {
        1.0 - erfc_pos_f64(ax)
    };
    (if x < 0.0 { -y } else { y }) as f32
}

/// Complementary error function `erfc(x) = 1 - erf(x)` in `f32`, retaining tail precision.
pub fn erfc_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let xd = x as f64;
    let ax = xd.abs();
    if ax == 0.0 {
        return 1.0;
    }
    if xd < -6.0 {
        return 2.0;
    }
    if xd > 10.2 {
        return 0.0;
    }
    let y = if ax <= 0.46875 {
        let e = erf_small_f64(ax);
        if xd < 0.0 { 1.0 + e } else { 1.0 - e }
    } else {
        let c = erfc_pos_f64(ax);
        if xd < 0.0 { 2.0 - c } else { c }
    };
    y as f32
}

// Cody (1969) rational approximations in double precision (SPECFUN Horner ordering).
fn erf_small_f64(x: f64) -> f64 {
    let x2 = x * x;
    let num = (((1.857_777_061_846_031_5e-1 * x2 + 3.161_123_743_870_565_6e0) * x2
        + 1.138_641_541_510_501_6e2)
        * x2
        + 3.774_852_376_853_020_2e2)
        * x2
        + 3.209_377_589_138_469_5e3;
    let den = (((x2 + 2.360_129_095_234_412e1) * x2 + 2.440_246_379_344_441_7e2) * x2
        + 1.282_616_526_077_372_3e3)
        * x2
        + 2.844_236_833_439_170_6e3;
    x * (num / den)
}

fn erfc_pos_f64(x: f64) -> f64 {
    let exp_neg_x2 = exp_f64(-x * x);
    if x <= 4.0 {
        let num = (((((((2.153_115_354_744_038_5e-8 * x + 5.641_884_969_886_701e-1) * x
            + 8.883_149_794_388_376e0)
            * x
            + 6.611_919_063_714_163e1)
            * x
            + 2.986_351_381_974_001_3e2)
            * x
            + 8.819_522_212_417_691e2)
            * x
            + 1.712_047_612_634_070_6e3)
            * x
            + 2.051_078_377_826_071_5e3)
            * x
            + 1.230_339_354_797_997_2e3;
        let den = (((((((x + 1.574_492_611_070_983_5e1) * x + 1.176_939_508_913_125e2) * x
            + 5.371_811_018_620_099e2)
            * x
            + 1.621_389_574_566_690_2e3)
            * x
            + 3.290_799_235_733_459_6e3)
            * x
            + 4.362_619_090_143_247e3)
            * x
            + 3.439_367_674_143_721_6e3)
            * x
            + 1.230_339_354_803_749_4e3;
        exp_neg_x2 * (num / den)
    } else {
        let x2 = 1.0 / (x * x);
        let num = ((((1.631_538_713_730_209_8e-2 * x2 + 3.053_266_349_612_323_4e-1) * x2
            + 3.603_448_999_498_044_4e-1)
            * x2
            + 1.257_817_261_112_292_5e-1)
            * x2
            + 1.608_378_514_874_227_7e-2)
            * x2
            + 6.587_491_615_298_378e-4;
        let den = ((((x2 + 2.568_520_192_289_822_4e0) * x2 + 1.872_952_849_923_460_4e0) * x2
            + 5.279_051_029_514_284e-1)
            * x2
            + 6.051_834_131_244_132e-2)
            * x2
            + 2.335_204_976_268_692e-3;
        let inv_sqrt_pi: f64 = 0.564_189_583_547_756_3;
        (exp_neg_x2 / x) * (inv_sqrt_pi - x2 * (num / den))
    }
}

fn exp_f64(xd: f64) -> f64 {
    if xd < -745.0 {
        return 0.0;
    }
    if xd > 709.0 {
        return f64::INFINITY;
    }
    let inv_ln2: f64 = 1.442_695_040_888_963_4;
    let ln2_hi: f64 = 0.693_147_180_369_123_8;
    let ln2_lo: f64 = 1.908_214_929_270_587_7e-10;
    let kf = xd * inv_ln2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = (xd - (k as f64) * ln2_hi) - (k as f64) * ln2_lo;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5040.0
                                    + r * (1.0 / 40320.0
                                        + r * (1.0 / 362_880.0
                                            + r * (1.0 / 3_628_800.0
                                                + r * (1.0 / 39_916_800.0)))))))))));
    ldexp_f64(poly, k)
}

/// Exact GELU activation: `0.5 * x * (1 + erf(x / sqrt(2)))`, evaluated in `f64` using
/// `erfc` for negative inputs to avoid catastrophic cancellation.
pub fn gelu_exact_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let xd = x as f64;
    let inv_sqrt2: f64 = 0.707_106_781_186_547_6;
    let t = xd.abs() * inv_sqrt2;
    let cdf = if xd >= 0.0 {
        if t >= 6.0 {
            1.0
        } else if t <= 0.46875 {
            0.5 * (1.0 + erf_small_f64(t))
        } else {
            0.5 * (2.0 - erfc_pos_f64(t))
        }
    } else if t > 10.2 {
        0.0
    } else if t <= 0.46875 {
        0.5 * (1.0 - erf_small_f64(t))
    } else {
        0.5 * erfc_pos_f64(t)
    };
    (xd * cdf) as f32
}

/// Tanh-approximated GELU activation commonly used in transformers, evaluated in `f64` to avoid
/// cancellation for negative inputs.
pub fn gelu_tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let xd = x as f64;
    let sqrt_2_over_pi: f64 = 0.797_884_560_802_865_4;
    let inner = sqrt_2_over_pi * (xd + 0.044_715 * xd * xd * xd);
    let cdf = if inner >= 0.0 {
        if inner >= 20.0 {
            1.0
        } else {
            let e = exp_f64(-2.0 * inner);
            1.0 / (1.0 + e)
        }
    } else if inner <= -55.0 {
        0.0
    } else {
        let e = exp_f64(2.0 * inner);
        e / (1.0 + e)
    };
    (xd * cdf) as f32
}

/// Numerically stable in-place softmax over `values`.
///
/// If all entries are `-inf`, every output is set to `0.0` (avoiding `-inf - (-inf) = NaN`).
/// If any entry is `NaN`, all entries are set to `NaN`. If one or more entries are `+inf`,
/// probability mass is distributed uniformly across the `+inf` entries.
pub fn softmax_inplace(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let mut max_val = values[0];
    let mut has_nan = values[0].is_nan();
    let mut i = 1;
    while i < values.len() {
        if values[i].is_nan() {
            has_nan = true;
        } else if values[i] > max_val {
            max_val = values[i];
        }
        i += 1;
    }
    if has_nan {
        let mut j = 0;
        while j < values.len() {
            values[j] = f32::NAN;
            j += 1;
        }
        return;
    }
    if max_val == f32::NEG_INFINITY {
        let mut j = 0;
        while j < values.len() {
            values[j] = 0.0;
            j += 1;
        }
        return;
    }
    if max_val == f32::INFINITY {
        let mut pos_inf_count = 0usize;
        let mut j = 0;
        while j < values.len() {
            if values[j] == f32::INFINITY {
                pos_inf_count += 1;
            }
            j += 1;
        }
        let share = 1.0 / (pos_inf_count as f32);
        let mut k = 0;
        while k < values.len() {
            values[k] = if values[k] == f32::INFINITY { share } else { 0.0 };
            k += 1;
        }
        return;
    }
    let mut sum: f64 = 0.0;
    let mut j = 0;
    while j < values.len() {
        let e = exp_f32(values[j] - max_val);
        values[j] = e;
        sum += e as f64;
        j += 1;
    }
    if sum == 0.0 {
        return;
    }
    let inv = 1.0 / sum;
    let mut k = 0;
    while k < values.len() {
        values[k] = ((values[k] as f64) * inv) as f32;
        k += 1;
    }
}

/// RMSNorm: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
/// Accumulates mean-square in `f64` so extreme finite `f32` values do not overflow or underflow.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> bool {
    let n = x.len();
    if n == 0 || weight.len() < n || out.len() < n {
        return false;
    }
    let mut sq_sum: f64 = 0.0;
    let mut i = 0;
    while i < n {
        let xi = x[i] as f64;
        sq_sum += xi * xi;
        i += 1;
    }
    let inv_rms = 1.0 / sqrt_f64(sq_sum / (n as f64) + (eps as f64));
    let mut j = 0;
    while j < n {
        out[j] = ((x[j] as f64) * inv_rms * (weight[j] as f64)) as f32;
        j += 1;
    }
    true
}
