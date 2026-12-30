//! T-MAC bit-plane lookup-table GEMV kernels and `"TMAC\x00\x01"` mmap weight store for cold CPU MoE experts.
//!
//! Each `32`-row tile is packed into MSB-to-LSB bit-planes over groups of `G in {32, 64}` elements with
//! even-then-odd FP16 group scales (`slot(r) = ((r & 1) << 4) | (r >> 1)`) and optional FP16 affine biases.
//! Activations are quantized once per vector into `+128`-biased `u8` 4-weight sum LUTs (`4 * K` bytes),
//! enabling AVX-512VBMI (`vpermb`), AVX-512BW (`vpshufb`), or AVX2 table lookups with zero `vpgather*`.

use crate::config::ModelConfig;
use crate::model::Model;
use crate::quant::{GgmlType, dequant_row};
use half::f16;
use crate::weights::Tensor;
use anyhow::Context;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::slice;
use std::sync::Arc;

pub const TMAC_TILE_M: usize = 32;
pub const TMAC_CACHE_MAGIC: &[u8; 6] = b"TMAC\x00\x01";
const CACHE_ALIGN: usize = 4096;

/// Target bit-plane format for cold CPU experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdLutMode {
    /// Keep native bit-width class (`Q2/IQ1/IQ2 -> 2b`, `Q3/IQ3 -> 3b`, `Q4+ -> 4b`).
    Auto,
    /// Pack routed CPU experts as 2-bit T-MAC (`~2.25-3.0 bpw`) to halve DDR4 cold bandwidth.
    Q2,
    /// Pack routed CPU experts as 3-bit symmetric T-MAC (`3.5 bpw`).
    Q3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TmacFormat {
    pub bits: u8,
    pub group_size: usize,
    pub has_bias: bool,
}

impl TmacFormat {
    pub fn valid(self) -> bool {
        matches!(self.bits, 2 | 3 | 4) && matches!(self.group_size, 32 | 64)
    }

    pub fn block_bytes(self) -> usize {
        if !self.valid() {
            return 0;
        }
        let plane_bytes = (self.bits as usize) * (self.group_size / 8) * TMAC_TILE_M;
        let meta_bytes = TMAC_TILE_M * 2 * if self.has_bias { 2 } else { 1 };
        plane_bytes + meta_bytes
    }

    pub fn tile_bytes(self, cols: usize) -> usize {
        if !self.valid() || cols == 0 || !cols.is_multiple_of(self.group_size) {
            return 0;
        }
        (cols / self.group_size) * self.block_bytes()
    }

    pub fn packed_bytes(self, rows: usize, cols: usize) -> usize {
        if rows == 0 {
            return 0;
        }
        rows.div_ceil(TMAC_TILE_M) * self.tile_bytes(cols)
    }
}

fn q2_env_override() -> Option<TmacFormat> {
    let val = std::env::var("STRATA_TMAC_Q2_MODE").ok()?;
    match val.trim() {
        "g32_sym" => Some(TmacFormat { bits: 2, group_size: 32, has_bias: false }),
        "g64_sym" => Some(TmacFormat { bits: 2, group_size: 64, has_bias: false }),
        "g32_aff" => Some(TmacFormat { bits: 2, group_size: 32, has_bias: true }),
        "g64_aff" => Some(TmacFormat { bits: 2, group_size: 64, has_bias: true }),
        "" => None,
        other => {
            crate::say!("warning: STRATA_TMAC_Q2_MODE={other} ignored (use g32_sym|g64_sym|g32_aff|g64_aff)");
            None
        }
    }
}

pub fn format_for(src: GgmlType, mode: ColdLutMode) -> TmacFormat {
    match mode {
        ColdLutMode::Q2 => {
            if src == GgmlType::Q2_0 && std::env::var_os("STRATA_TMAC_Q2_MODE").is_none() {
                return TmacFormat { bits: 2, group_size: 64, has_bias: true };
            }
            q2_env_override().unwrap_or(TmacFormat { bits: 2, group_size: 32, has_bias: false })
        }
        ColdLutMode::Q3 => TmacFormat { bits: 3, group_size: 32, has_bias: false },
        ColdLutMode::Auto => match src {
            GgmlType::Q2_0 => TmacFormat { bits: 2, group_size: 64, has_bias: true },
            GgmlType::Q2K | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S | GgmlType::IQ1M => {
                TmacFormat { bits: 2, group_size: 32, has_bias: true }
            }
            GgmlType::Q3K | GgmlType::IQ3XXS | GgmlType::IQ3S => TmacFormat { bits: 3, group_size: 32, has_bias: false },
            _ => TmacFormat { bits: 4, group_size: 32, has_bias: false },
        },
    }
}

#[inline(always)]
pub fn row_scale_slot(r: usize) -> usize {
    ((r & 1) << 4) | (r >> 1)
}

fn quantize_group(w: &[f32], bits: u8, has_bias: bool, codes: &mut [u8], out_scale: &mut f32, out_bias: &mut f32) {
    let g = w.len();
    let max_lvl = (1i32 << bits) - 1;
    let fmax = max_lvl as f32;

    if !has_bias {
        *out_bias = 0.0;
        let mut sum_sq = 0.0f32;
        let mut amax = 0.0f32;
        for &v in w {
            sum_sq += v * v;
            amax = amax.max(v.abs());
        }
        if amax <= 1e-30 {
            codes.fill(0);
            *out_scale = 0.0;
            return;
        }
        if bits == 2 {
            let mut s = 0.50 * (sum_sq / g as f32).sqrt();
            if s <= 1e-30 {
                s = amax / 3.0;
            }
            for iter in 0..2 {
                let thresh = 2.0 * s;
                let (mut num, mut den) = (0.0f32, 0.0f32);
                for (i, &x) in w.iter().enumerate() {
                    let hi = usize::from(x.abs() >= thresh);
                    let qi = if x >= 0.0 { 2 + hi } else { 1 - hi };
                    if iter == 1 {
                        codes[i] = qi as u8;
                    }
                    let q = (2 * qi as i32 - 3) as f32;
                    num += x * q;
                    den += q * q;
                }
                s = if den > 0.0 { (num / den).abs() } else { 0.0 };
            }
            *out_scale = s;
            return;
        }
        let half_fmax = 0.5 * fmax;
        let mut s = (0.92 * amax) / fmax;
        for iter in 0..2 {
            let inv_s = if s > 1e-30 { 0.5 / s } else { 0.0 };
            let (mut num, mut den) = (0.0f32, 0.0f32);
            for (i, &x) in w.iter().enumerate() {
                let qi = (x * inv_s + half_fmax).clamp(0.0, fmax).round_ties_even() as i32;
                if iter == 1 {
                    codes[i] = qi as u8;
                }
                let q = (2 * qi - max_lvl) as f32;
                num += x * q;
                den += q * q;
            }
            s = if den > 0.0 { num / den } else { 0.0 };
        }
        *out_scale = s;
        return;
    }

    let mut wmin = w[0];
    let mut wmax = w[0];
    let mut wmean = 0.0f32;
    for &x in w {
        wmin = wmin.min(x);
        wmax = wmax.max(x);
        wmean += x;
    }
    wmean /= g as f32;
    if wmax - wmin <= 1e-30 {
        codes.fill(0);
        *out_scale = 0.0;
        *out_bias = wmean;
        return;
    }
    let mut m = wmean;
    let var: f32 = w.iter().map(|&x| (x - m) * (x - m)).sum();
    let mut s = if bits == 2 { 0.50 * (var / g as f32).sqrt() } else { (0.92 * 0.5 * (wmax - wmin)) / fmax };
    if s <= 1e-30 {
        s = (wmax - wmin) / (2.0 * fmax);
    }
    let half_fmax = 0.5 * fmax;
    for _ in 0..2 {
        let (mut sum_q, mut sum_qq, mut sum_wq) = (0.0f32, 0.0f32, 0.0f32);
        if bits == 2 {
            let thresh = 2.0 * s;
            for (i, &x) in w.iter().enumerate() {
                let d = x - m;
                let hi = usize::from(d.abs() >= thresh);
                let qi = if d >= 0.0 { 2 + hi } else { 1 - hi };
                codes[i] = qi as u8;
                let q = (2 * qi as i32 - 3) as f32;
                sum_q += q;
                sum_qq += q * q;
                sum_wq += x * q;
            }
        } else {
            let inv_s = if s > 1e-30 { 0.5 / s } else { 0.0 };
            for (i, &x) in w.iter().enumerate() {
                let qi = ((x - m) * inv_s + half_fmax).clamp(0.0, fmax).round_ties_even() as i32;
                codes[i] = qi as u8;
                let q = (2 * qi - max_lvl) as f32;
                sum_q += q;
                sum_qq += q * q;
                sum_wq += x * q;
            }
        }
        let qmean = sum_q / g as f32;
        let den = sum_qq - sum_q * qmean;
        let num = sum_wq - (g as f32) * wmean * qmean;
        if den > 1e-12 {
            s = num / den;
            m = wmean - s * qmean;
        } else {
            s = 0.0;
            m = wmean;
        }
    }
    *out_scale = s;
    *out_bias = m;
}

fn emit_block(dst: &mut [u8], codes: &[[u8; 64]; TMAC_TILE_M], scales: &[f32; TMAC_TILE_M], biases: &[f32; TMAC_TILE_M], fmt: TmacFormat) {
    let bits = fmt.bits;
    let np = fmt.group_size / 8;
    let mut off = 0usize;
    for p in (0..bits).rev() {
        for q in 0..np {
            let k0 = q * 8;
            for r in 0..TMAC_TILE_M {
                let rc = &codes[r][k0..k0 + 8];
                let lo = ((rc[0] >> p) & 1)
                    | (((rc[1] >> p) & 1) << 1)
                    | (((rc[2] >> p) & 1) << 2)
                    | (((rc[3] >> p) & 1) << 3);
                let hi = ((rc[4] >> p) & 1)
                    | (((rc[5] >> p) & 1) << 1)
                    | (((rc[6] >> p) & 1) << 2)
                    | (((rc[7] >> p) & 1) << 3);
                dst[off + r] = lo | (hi << 4);
            }
            off += TMAC_TILE_M;
        }
    }
    for (r, &sc) in scales.iter().enumerate() {
        let slot = row_scale_slot(r);
        let b = f16::from_f32(sc.clamp(-65504.0, 65504.0)).to_le_bytes();
        dst[off + 2 * slot..off + 2 * slot + 2].copy_from_slice(&b);
    }
    off += TMAC_TILE_M * 2;
    if fmt.has_bias {
        for (r, &bi) in biases.iter().enumerate() {
            let slot = row_scale_slot(r);
            let b = f16::from_f32(bi.clamp(-65504.0, 65504.0)).to_le_bytes();
            dst[off + 2 * slot..off + 2 * slot + 2].copy_from_slice(&b);
        }
    }
}

/// Pack a `[rows, cols]` float slice (or dequantized tensor) into `fmt` tiles in `dst` (`fmt.packed_bytes(rows, cols)` bytes).
pub fn pack_floats(src: &[f32], rows: usize, cols: usize, fmt: TmacFormat, dst: &mut [u8]) -> anyhow::Result<()> {
    anyhow::ensure!(fmt.valid() && cols > 0 && cols.is_multiple_of(fmt.group_size), "invalid T-MAC shape {rows}x{cols} {fmt:?}");
    let tile_bytes = fmt.tile_bytes(cols);
    let n_tiles = rows.div_ceil(TMAC_TILE_M);
    anyhow::ensure!(dst.len() >= n_tiles * tile_bytes && src.len() >= rows * cols, "T-MAC pack buffer too small");
    let nb = cols / fmt.group_size;
    let blk_bytes = fmt.block_bytes();

    dst[..n_tiles * tile_bytes].par_chunks_mut(tile_bytes).enumerate().for_each(|(t, td)| {
        let r0 = t * TMAC_TILE_M;
        let nr = TMAC_TILE_M.min(rows - r0);
        let mut codes = [[0u8; 64]; TMAC_TILE_M];
        let mut scales = [0.0f32; TMAC_TILE_M];
        let mut biases = [0.0f32; TMAC_TILE_M];
        for b in 0..nb {
            codes.fill([0u8; 64]);
            scales.fill(0.0);
            biases.fill(0.0);
            for r in 0..nr {
                let row = &src[(r0 + r) * cols + b * fmt.group_size..(r0 + r) * cols + (b + 1) * fmt.group_size];
                quantize_group(row, fmt.bits, fmt.has_bias, &mut codes[r][..fmt.group_size], &mut scales[r], &mut biases[r]);
            }
            emit_block(&mut td[b * blk_bytes..(b + 1) * blk_bytes], &codes, &scales, &biases, fmt);
        }
    });
    Ok(())
}

/// Pack any GGUF tensor `t` (`rows x cols`) sequentially into `fmt` tiles (used inside outer expert-parallel loops).
pub fn pack_tensor_into_seq(t: &Tensor<'_>, fmt: TmacFormat, dst: &mut [u8]) -> anyhow::Result<()> {
    let (rows, cols) = (t.rows, t.cols);
    anyhow::ensure!(fmt.valid() && cols > 0 && cols.is_multiple_of(fmt.group_size), "invalid T-MAC tensor {rows}x{cols} {fmt:?}");
    let tile_bytes = fmt.tile_bytes(cols);
    let n_tiles = rows.div_ceil(TMAC_TILE_M);
    anyhow::ensure!(dst.len() >= n_tiles * tile_bytes, "T-MAC dst buffer overflow");
    let nb = cols / fmt.group_size;
    let blk_bytes = fmt.block_bytes();
    let row_bytes = t.row_bytes();
    let mut tile_f = vec![0.0f32; TMAC_TILE_M * cols];
    let mut codes = [[0u8; 64]; TMAC_TILE_M];
    let mut scales = [0.0f32; TMAC_TILE_M];
    let mut biases = [0.0f32; TMAC_TILE_M];

    for (t_idx, td) in dst[..n_tiles * tile_bytes].chunks_exact_mut(tile_bytes).enumerate() {
        let r0 = t_idx * TMAC_TILE_M;
        let nr = TMAC_TILE_M.min(rows - r0);
        for r in 0..nr {
            let src_row = &t.data[(r0 + r) * row_bytes..(r0 + r + 1) * row_bytes];
            let dst_row = &mut tile_f[r * cols..(r + 1) * cols];
            dequant_row(t.ty, src_row, dst_row);
            if t.scale != 1.0 {
                for v in dst_row.iter_mut() {
                    *v *= t.scale;
                }
            }
        }
        for b in 0..nb {
            codes.fill([0u8; 64]);
            scales.fill(0.0);
            biases.fill(0.0);
            for r in 0..nr {
                let row = &tile_f[r * cols + b * fmt.group_size..r * cols + (b + 1) * fmt.group_size];
                quantize_group(row, fmt.bits, fmt.has_bias, &mut codes[r][..fmt.group_size], &mut scales[r], &mut biases[r]);
            }
            emit_block(&mut td[b * blk_bytes..(b + 1) * blk_bytes], &codes, &scales, &biases, fmt);
        }
    }
    Ok(())
}

/// Pack any GGUF tensor `t` (`rows x cols`) into `fmt` tiles inside `dst` without materializing an F32 full matrix.
pub fn pack_tensor_into(t: &Tensor<'_>, fmt: TmacFormat, dst: &mut [u8]) -> anyhow::Result<()> {
    let (rows, cols) = (t.rows, t.cols);
    anyhow::ensure!(fmt.valid() && cols > 0 && cols.is_multiple_of(fmt.group_size), "invalid T-MAC tensor {rows}x{cols} {fmt:?}");
    let tile_bytes = fmt.tile_bytes(cols);
    let n_tiles = rows.div_ceil(TMAC_TILE_M);
    anyhow::ensure!(dst.len() >= n_tiles * tile_bytes, "T-MAC dst buffer overflow");
    let nb = cols / fmt.group_size;
    let blk_bytes = fmt.block_bytes();
    let row_bytes = t.row_bytes();

    dst[..n_tiles * tile_bytes].par_chunks_mut(tile_bytes).enumerate().for_each_init(
        || vec![0.0f32; TMAC_TILE_M * cols],
        |tile_f, (t_idx, td)| {
            let r0 = t_idx * TMAC_TILE_M;
            let nr = TMAC_TILE_M.min(rows - r0);
            for r in 0..nr {
                let src_row = &t.data[(r0 + r) * row_bytes..(r0 + r + 1) * row_bytes];
                let dst_row = &mut tile_f[r * cols..(r + 1) * cols];
                dequant_row(t.ty, src_row, dst_row);
                if t.scale != 1.0 {
                    for v in dst_row.iter_mut() {
                        *v *= t.scale;
                    }
                }
            }
            let mut codes = [[0u8; 64]; TMAC_TILE_M];
            let mut scales = [0.0f32; TMAC_TILE_M];
            let mut biases = [0.0f32; TMAC_TILE_M];
            for b in 0..nb {
                codes.fill([0u8; 64]);
                scales.fill(0.0);
                biases.fill(0.0);
                for r in 0..nr {
                    let row = &tile_f[r * cols + b * fmt.group_size..r * cols + (b + 1) * fmt.group_size];
                    quantize_group(row, fmt.bits, fmt.has_bias, &mut codes[r][..fmt.group_size], &mut scales[r], &mut biases[r]);
                }
                emit_block(&mut td[b * blk_bytes..(b + 1) * blk_bytes], &codes, &scales, &biases, fmt);
            }
        },
    );
    Ok(())
}

/// Reusable `+128`-biased `u8` LUT activation representation for one hidden vector (`4 * K` bytes + `nb` scales/sums).
#[derive(Clone, Default)]
pub struct TmacActivation {
    pub lut: Vec<u8>,
    pub scales: Vec<f32>,
    pub xsums: Vec<f32>,
    pub cols: usize,
    pub group_size: usize,
}

impl TmacActivation {
    pub fn build(&mut self, x: &[f32], group_size: usize) {
        let cols = x.len();
        debug_assert!(cols > 0 && cols.is_multiple_of(group_size));
        let nb = cols / group_size;
        self.lut.resize(4 * cols, 0);
        self.scales.resize(nb, 0.0);
        self.xsums.resize(nb, 0.0);
        self.cols = cols;
        self.group_size = group_size;
        build_lut_u8(x, group_size, &mut self.lut, &mut self.scales, &mut self.xsums);
    }
}

/// Selected runtime ISA tier for T-MAC LUT & GEMV execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TmacIsa {
    Avx512Vbmi,
    Avx512Bw,
    Avx2,
    Scalar,
}

impl TmacIsa {
    pub fn supported(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Bw => is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") && Self::Avx2.supported(),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vbmi => is_x86_feature_detected!("avx512vbmi") && Self::Avx512Bw.supported(),
            #[cfg(not(target_arch = "x86_64"))]
            _ => false,
        }
    }
}

pub fn detect_isa() -> TmacIsa {
    static CACHED: std::sync::OnceLock<TmacIsa> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        if let Some(val) = std::env::var("STRATA_TMAC_ISA").ok().as_deref() {
            let asked = match val.trim() {
                "scalar" => Some(TmacIsa::Scalar),
                "avx2" => Some(TmacIsa::Avx2),
                "avx512bw" => Some(TmacIsa::Avx512Bw),
                "avx512vbmi" | "vbmi" => Some(TmacIsa::Avx512Vbmi),
                _ => None,
            };
            if let Some(isa) = asked.filter(|isa| isa.supported()) {
                return isa;
            }
        }
        for isa in [TmacIsa::Avx512Vbmi, TmacIsa::Avx512Bw, TmacIsa::Avx2] {
            if isa.supported() {
                return isa;
            }
        }
        TmacIsa::Scalar
    })
}

/// Build `+128`-biased `u8` 4-element LUTs for activation vector `x` (`lut` len >= `4 * x.len()`).
pub fn build_lut_u8(x: &[f32], group_size: usize, lut: &mut [u8], lut_scales: &mut [f32], x_sums: &mut [f32]) {
    debug_assert!(matches!(group_size, 32 | 64) && x.len().is_multiple_of(group_size));
    #[cfg(target_arch = "x86_64")]
    if detect_isa() != TmacIsa::Scalar && TmacIsa::Avx2.supported() {
        // Safety: runtime AVX2 detection verified above; lengths match group_size and x.len().
        unsafe { build_lut_avx2(x, group_size, lut, lut_scales, x_sums); }
        return;
    }
    build_lut_scalar(x, group_size, lut, lut_scales, x_sums);
}

pub fn build_lut_scalar(x: &[f32], group_size: usize, lut: &mut [u8], lut_scales: &mut [f32], x_sums: &mut [f32]) {
    let nb = x.len() / group_size;
    let ng = group_size / 4;
    for b in 0..nb {
        let xb = &x[b * group_size..(b + 1) * group_size];
        let mut max4 = 0.0f32;
        let mut xsum = 0.0f32;
        for g in 0..ng {
            let (x0, x1, x2, x3) = (xb[4 * g], xb[4 * g + 1], xb[4 * g + 2], xb[4 * g + 3]);
            xsum += x0 + x1 + x2 + x3;
            max4 = max4.max(x0.abs() + x1.abs() + x2.abs() + x3.abs());
        }
        x_sums[b] = xsum;
        lut_scales[b] = max4 / 127.0;
        let inv = if max4 > 0.0 { 127.0 / max4 } else { 0.0 };
        let lb = &mut lut[b * ng * 16..(b + 1) * ng * 16];
        for g in 0..ng {
            let a0 = xb[4 * g] * inv;
            let a1 = xb[4 * g + 1] * inv;
            let a2 = xb[4 * g + 2] * inv;
            let a3 = xb[4 * g + 3] * inv;
            let dst = &mut lb[g * 16..(g + 1) * 16];
            for (idx, out) in dst.iter_mut().enumerate() {
                let s0 = if (idx & 1) != 0 { a0 } else { -a0 };
                let s1 = if (idx & 2) != 0 { a1 } else { -a1 };
                let s2 = if (idx & 4) != 0 { a2 } else { -a2 };
                let s3 = if (idx & 8) != 0 { a3 } else { -a3 };
                let v = (s0 + s1 + s2 + s3).round_ties_even() as i32;
                *out = (v.clamp(-127, 127) + 128) as u8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn build_lut_avx2(x: &[f32], group_size: usize, lut: &mut [u8], lut_scales: &mut [f32], x_sums: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = x.len() / group_size;
    let ng = group_size / 4;
    let sign0 = _mm256_setr_ps(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
    let sign1 = _mm256_setr_ps(-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0);
    let sign2 = _mm256_setr_ps(-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0);
    let v128 = _mm256_set1_epi32(128);
    let vlo = _mm256_set1_epi32(1);
    let vhi = _mm256_set1_epi32(255);

    for b in 0..nb {
        let xb = &x[b * group_size..(b + 1) * group_size];
        let mut max4 = 0.0f32;
        let mut xsum = 0.0f32;
        for g in 0..ng {
            let (x0, x1, x2, x3) = (xb[4 * g], xb[4 * g + 1], xb[4 * g + 2], xb[4 * g + 3]);
            xsum += x0 + x1 + x2 + x3;
            max4 = max4.max(x0.abs() + x1.abs() + x2.abs() + x3.abs());
        }
        x_sums[b] = xsum;
        lut_scales[b] = max4 / 127.0;
        let inv = if max4 > 0.0 { 127.0 / max4 } else { 0.0 };
        let lb = &mut lut[b * ng * 16..(b + 1) * ng * 16];
        for g in 0..ng {
            let a0 = _mm256_mul_ps(_mm256_set1_ps(xb[4 * g] * inv), sign0);
            let a1 = _mm256_mul_ps(_mm256_set1_ps(xb[4 * g + 1] * inv), sign1);
            let a2 = _mm256_mul_ps(_mm256_set1_ps(xb[4 * g + 2] * inv), sign2);
            let a3 = _mm256_set1_ps(xb[4 * g + 3] * inv);
            let base = _mm256_add_ps(_mm256_add_ps(a0, a1), a2);
            let lo_f = _mm256_sub_ps(base, a3);
            let hi_f = _mm256_add_ps(base, a3);
            let mut lo_i = _mm256_add_epi32(_mm256_cvtps_epi32(lo_f), v128);
            let mut hi_i = _mm256_add_epi32(_mm256_cvtps_epi32(hi_f), v128);
            lo_i = _mm256_min_epi32(_mm256_max_epi32(lo_i, vlo), vhi);
            hi_i = _mm256_min_epi32(_mm256_max_epi32(hi_i, vlo), vhi);
            let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(lo_i, hi_i));
            let packed = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
            unsafe { _mm_storeu_si128(lb.as_mut_ptr().add(g * 16) as *mut __m128i, packed); }
        }
    }
}

/// Execute `1..=n_toks` activations against one `32`-row packed tile at runtime-selected highest ISA.
pub fn gemv_tile(
    tile: &[u8],
    cols: usize,
    fmt: TmacFormat,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
) {
    gemv_tile_with_isa(tile, cols, fmt, luts, scales, xsums, out_tiles, detect_isa());
}

/// Execute `1..=n_toks` activations against one `32`-row packed tile using an explicit [`TmacIsa`].
pub fn gemv_tile_with_isa(
    tile: &[u8],
    cols: usize,
    fmt: TmacFormat,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
    isa: TmacIsa,
) {
    let n_toks = out_tiles.len();
    debug_assert_eq!(luts.len(), n_toks);
    debug_assert_eq!(scales.len(), n_toks);
    debug_assert_eq!(xsums.len(), n_toks);
    debug_assert!(tile.len() >= fmt.tile_bytes(cols));

    #[cfg(target_arch = "x86_64")]
    match isa {
        TmacIsa::Avx512Vbmi if TmacIsa::Avx512Vbmi.supported() => {
            unsafe { gemv_tile_512_vbmi(tile, cols, fmt, luts, scales, xsums, out_tiles); }
            return;
        }
        TmacIsa::Avx512Bw | TmacIsa::Avx512Vbmi if TmacIsa::Avx512Bw.supported() => {
            unsafe { gemv_tile_512_bw(tile, cols, fmt, luts, scales, xsums, out_tiles); }
            return;
        }
        TmacIsa::Avx2 if TmacIsa::Avx2.supported() => {
            unsafe { gemv_tile_avx2(tile, cols, fmt, luts, scales, xsums, out_tiles); }
            return;
        }
        _ => {}
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;
    gemv_tile_scalar(tile, cols, fmt, luts, scales, xsums, out_tiles);
}

pub fn gemv_tile_scalar(
    tile: &[u8],
    cols: usize,
    fmt: TmacFormat,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
) {
    let nb = cols / fmt.group_size;
    let ng = fmt.group_size / 4;
    let np = ng / 2;
    let bits = fmt.bits as usize;
    let blk_bytes = fmt.block_bytes();
    let bias_sub = ((1i32 << bits) - 1) * (ng as i32) * 128;
    let n_toks = out_tiles.len();

    for out in out_tiles.iter_mut() {
        out[..TMAC_TILE_M].fill(0.0);
    }

    let mut f_sc = [0.0f32; TMAC_TILE_M];
    let mut f_bi = [0.0f32; TMAC_TILE_M];
    for b in 0..nb {
        let bp = &tile[b * blk_bytes..(b + 1) * blk_bytes];
        let sc_off = bits * np * TMAC_TILE_M;
        for r in 0..TMAC_TILE_M {
            let slot = row_scale_slot(r);
            f_sc[r] = f16::from_le_bytes([bp[sc_off + 2 * slot], bp[sc_off + 2 * slot + 1]]).to_f32();
            if fmt.has_bias {
                let bi_off = sc_off + TMAC_TILE_M * 2;
                f_bi[r] = f16::from_le_bytes([bp[bi_off + 2 * slot], bp[bi_off + 2 * slot + 1]]).to_f32();
            }
        }
        for t in 0..n_toks {
            let mut acc = [0i32; TMAC_TILE_M];
            let lb = &luts[t][b * ng * 16..(b + 1) * ng * 16];
            let mut w_off = 0usize;
            for pi in 0..bits {
                if pi > 0 {
                    for v in &mut acc {
                        *v <<= 1;
                    }
                }
                for q in 0..np {
                    let l0 = &lb[(2 * q) * 16..(2 * q + 1) * 16];
                    let l1 = &lb[(2 * q + 1) * 16..(2 * q + 2) * 16];
                    for r in 0..TMAC_TILE_M {
                        let byte = bp[w_off + r];
                        acc[r] += l0[(byte & 0x0F) as usize] as i32 + l1[(byte >> 4) as usize] as i32;
                    }
                    w_off += TMAC_TILE_M;
                }
            }
            let ls = scales[t][b];
            let xs = if fmt.has_bias { xsums[t][b] } else { 0.0 };
            let out = &mut out_tiles[t][..TMAC_TILE_M];
            for r in 0..TMAC_TILE_M {
                let s_int = acc[r] - bias_sub;
                out[r] += (f_sc[r] * ls) * (s_int as f32);
                if fmt.has_bias {
                    out[r] += f_bi[r] * xs;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn store_tile_rows_256(dst: *mut f32, fe0: std::arch::x86_64::__m256, fe1: std::arch::x86_64::__m256, fo0: std::arch::x86_64::__m256, fo1: std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    let lo0 = _mm256_unpacklo_ps(fe0, fo0);
    let hi0 = _mm256_unpackhi_ps(fe0, fo0);
    unsafe {
        _mm256_storeu_ps(dst, _mm256_permute2f128_ps::<0x20>(lo0, hi0));
        _mm256_storeu_ps(dst.add(8), _mm256_permute2f128_ps::<0x31>(lo0, hi0));
    }
    let lo1 = _mm256_unpacklo_ps(fe1, fo1);
    let hi1 = _mm256_unpackhi_ps(fe1, fo1);
    unsafe {
        _mm256_storeu_ps(dst.add(16), _mm256_permute2f128_ps::<0x20>(lo1, hi1));
        _mm256_storeu_ps(dst.add(24), _mm256_permute2f128_ps::<0x31>(lo1, hi1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn store_tile_rows_512(dst: *mut f32, fe: std::arch::x86_64::__m512, fo: std::arch::x86_64::__m512) {
    use std::arch::x86_64::*;
    let fe0 = _mm512_castps512_ps256(fe);
    let fe1 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(fe)));
    let fo0 = _mm512_castps512_ps256(fo);
    let fo1 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(fo)));
    let lo0 = _mm256_unpacklo_ps(fe0, fo0);
    let hi0 = _mm256_unpackhi_ps(fe0, fo0);
    let lo1 = _mm256_unpacklo_ps(fe1, fo1);
    let hi1 = _mm256_unpackhi_ps(fe1, fo1);
    unsafe {
        _mm256_storeu_ps(dst, _mm256_permute2f128_ps::<0x20>(lo0, hi0));
        _mm256_storeu_ps(dst.add(8), _mm256_permute2f128_ps::<0x31>(lo0, hi0));
        _mm256_storeu_ps(dst.add(16), _mm256_permute2f128_ps::<0x20>(lo1, hi1));
        _mm256_storeu_ps(dst.add(24), _mm256_permute2f128_ps::<0x31>(lo1, hi1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,f16c,avx2,fma")]
unsafe fn accumulate_block_512<const HAS_BIAS: bool, const NT: usize>(
    sc: *const u16,
    acc_e: &[std::arch::x86_64::__m512i; NT],
    acc_o: &[std::arch::x86_64::__m512i; NT],
    vbias: std::arch::x86_64::__m256i,
    scales: &[&[f32]],
    xsums: &[&[f32]],
    b: usize,
    fe: &mut [std::arch::x86_64::__m512; NT],
    fo: &mut [std::arch::x86_64::__m512; NT],
) {
    use std::arch::x86_64::*;
    let se = unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(sc as *const __m256i)) };
    let so = unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(sc.add(16) as *const __m256i)) };
    let (be, bo) = if HAS_BIAS {
        let bi = unsafe { sc.add(32) };
        (
            unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(bi as *const __m256i)) },
            unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(bi.add(16) as *const __m256i)) },
        )
    } else {
        (_mm512_setzero_ps(), _mm512_setzero_ps())
    };
    for t in 0..NT {
        let ae256 = _mm256_sub_epi16(_mm256_add_epi16(_mm512_castsi512_si256(acc_e[t]), _mm512_extracti64x4_epi64::<1>(acc_e[t])), vbias);
        let ao256 = _mm256_sub_epi16(_mm256_add_epi16(_mm512_castsi512_si256(acc_o[t]), _mm512_extracti64x4_epi64::<1>(acc_o[t])), vbias);
        let qe = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(ae256));
        let qo = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(ao256));
        let ls = _mm512_set1_ps(scales[t][b]);
        fe[t] = _mm512_fmadd_ps(_mm512_mul_ps(se, ls), qe, fe[t]);
        fo[t] = _mm512_fmadd_ps(_mm512_mul_ps(so, ls), qo, fo[t]);
        if HAS_BIAS {
            let xs = _mm512_set1_ps(xsums[t][b]);
            fe[t] = _mm512_fmadd_ps(be, xs, fe[t]);
            fo[t] = _mm512_fmadd_ps(bo, xs, fo[t]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_next_block(bp: *const u8, blk_bytes: usize) {
    use std::arch::x86_64::*;
    let pf = unsafe { bp.add(blk_bytes) as *const i8 };
    unsafe {
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf.add(64), _MM_HINT_T0);
        _mm_prefetch(pf.add(128), _MM_HINT_T0);
        _mm_prefetch(pf.add(192), _MM_HINT_T0);
        if blk_bytes > 256 {
            _mm_prefetch(pf.add(256), _MM_HINT_T0);
            _mm_prefetch(pf.add(320), _MM_HINT_T0);
        }
        if blk_bytes > 384 {
            _mm_prefetch(pf.add(384), _MM_HINT_T0);
            _mm_prefetch(pf.add(448), _MM_HINT_T0);
        }
        if blk_bytes > 512 {
            _mm_prefetch(pf.add(512), _MM_HINT_T0);
            _mm_prefetch(pf.add(576), _MM_HINT_T0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi,f16c,avx2,fma")]
unsafe fn gemv_tile_512_vbmi_impl<const BITS: usize, const G: usize, const HAS_BIAS: bool, const NT: usize>(
    tile: &[u8],
    cols: usize,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;
    let ng = G / 4;
    let nquad = ng / 4;
    let blk_bytes = BITS * (G / 8) * TMAC_TILE_M + TMAC_TILE_M * 2 * if HAS_BIAS { 2 } else { 1 };
    let bias_sub = (((1i32 << BITS) - 1) * (ng as i32) * 128) as i16;
    let nb = cols / G;

    let m0f = _mm512_set1_epi8(0x0F);
    let m00ff = _mm512_set1_epi16(0x00FF);
    let vbias = _mm256_set1_epi16(bias_sub);
    let off_even = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_setzero_si256()), _mm256_set1_epi8(0x20));
    let off_odd = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x30));

    let mut fe = [_mm512_setzero_ps(); NT];
    let mut fo = [_mm512_setzero_ps(); NT];
    let tile_ptr = tile.as_ptr();

    for b in 0..nb {
        let bp = unsafe { tile_ptr.add(b * blk_bytes) };
        if b + 1 < nb {
            unsafe { prefetch_next_block(bp, blk_bytes); }
        }
        let mut acc_e = [_mm512_setzero_si512(); NT];
        let mut acc_o = [_mm512_setzero_si512(); NT];
        let mut wp = bp;
        for pi in 0..BITS {
            if pi > 0 {
                for t in 0..NT {
                    acc_e[t] = _mm512_slli_epi16::<1>(acc_e[t]);
                    acc_o[t] = _mm512_slli_epi16::<1>(acc_o[t]);
                }
            }
            for q in 0..nquad {
                let w = unsafe { _mm512_loadu_si512(wp as *const __m512i) };
                wp = unsafe { wp.add(64) };
                let loff = (b * ng + 4 * q) * 16;
                let i_even = _mm512_ternarylogic_epi32::<0xEA>(w, m0f, off_even);
                let i_odd = _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16::<4>(w), m0f, off_odd);
                for t in 0..NT {
                    let lut64 = unsafe { _mm512_loadu_si512(luts[t].as_ptr().add(loff) as *const __m512i) };
                    let ve = _mm512_permutexvar_epi8(i_even, lut64);
                    let vo = _mm512_permutexvar_epi8(i_odd, lut64);
                    acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(ve, m00ff));
                    acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16::<8>(ve));
                    acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(vo, m00ff));
                    acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16::<8>(vo));
                }
            }
        }
        unsafe { accumulate_block_512::<HAS_BIAS, NT>(wp as *const u16, &acc_e, &acc_o, vbias, scales, xsums, b, &mut fe, &mut fo); }
    }
    for t in 0..NT {
        unsafe { store_tile_rows_512(out_tiles[t].as_mut_ptr(), fe[t], fo[t]); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,f16c,avx2,fma")]
unsafe fn gemv_tile_512_bw_impl<const BITS: usize, const G: usize, const HAS_BIAS: bool, const NT: usize>(
    tile: &[u8],
    cols: usize,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;
    let ng = G / 4;
    let nquad = ng / 4;
    let blk_bytes = BITS * (G / 8) * TMAC_TILE_M + TMAC_TILE_M * 2 * if HAS_BIAS { 2 } else { 1 };
    let bias_sub = (((1i32 << BITS) - 1) * (ng as i32) * 128) as i16;
    let nb = cols / G;

    let m0f = _mm512_set1_epi8(0x0F);
    let m00ff = _mm512_set1_epi16(0x00FF);
    let vbias = _mm256_set1_epi16(bias_sub);
    let mut fe = [_mm512_setzero_ps(); NT];
    let mut fo = [_mm512_setzero_ps(); NT];
    let tile_ptr = tile.as_ptr();

    for b in 0..nb {
        let bp = unsafe { tile_ptr.add(b * blk_bytes) };
        if b + 1 < nb {
            unsafe { prefetch_next_block(bp, blk_bytes); }
        }
        let mut acc_e = [_mm512_setzero_si512(); NT];
        let mut acc_o = [_mm512_setzero_si512(); NT];
        let mut wp = bp;
        for pi in 0..BITS {
            if pi > 0 {
                for t in 0..NT {
                    acc_e[t] = _mm512_slli_epi16::<1>(acc_e[t]);
                    acc_o[t] = _mm512_slli_epi16::<1>(acc_o[t]);
                }
            }
            for q in 0..nquad {
                let w = unsafe { _mm512_loadu_si512(wp as *const __m512i) };
                wp = unsafe { wp.add(64) };
                let loff = (b * ng + 4 * q) * 16;
                let i_even = _mm512_and_si512(w, m0f);
                let i_odd = _mm512_and_si512(_mm512_srli_epi16::<4>(w), m0f);
                for t in 0..NT {
                    let lp = unsafe { luts[t].as_ptr().add(loff) };
                    let (l0, l1, l2, l3) = unsafe {
                        (
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(lp as *const __m128i)),
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16) as *const __m128i)),
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32) as *const __m128i)),
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48) as *const __m128i)),
                        )
                    };
                    let lut_even = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l0), l2);
                    let lut_odd = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l1), l3);
                    let ve = _mm512_shuffle_epi8(lut_even, i_even);
                    let vo = _mm512_shuffle_epi8(lut_odd, i_odd);
                    acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(ve, m00ff));
                    acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16::<8>(ve));
                    acc_e[t] = _mm512_add_epi16(acc_e[t], _mm512_and_si512(vo, m00ff));
                    acc_o[t] = _mm512_add_epi16(acc_o[t], _mm512_srli_epi16::<8>(vo));
                }
            }
        }
        unsafe { accumulate_block_512::<HAS_BIAS, NT>(wp as *const u16, &acc_e, &acc_o, vbias, scales, xsums, b, &mut fe, &mut fo); }
    }
    for t in 0..NT {
        unsafe { store_tile_rows_512(out_tiles[t].as_mut_ptr(), fe[t], fo[t]); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi,f16c,avx2,fma")]
unsafe fn dispatch_nt_512_vbmi<const BITS: usize, const G: usize, const HAS_BIAS: bool>(
    tile: &[u8], cols: usize, luts: &[&[u8]], scales: &[&[f32]], xsums: &[&[f32]], out_tiles: &mut [&mut [f32]],
) {
    let n = out_tiles.len();
    let mut t = 0usize;
    while t + 4 <= n {
        unsafe { gemv_tile_512_vbmi_impl::<BITS, G, HAS_BIAS, 4>(tile, cols, &luts[t..t + 4], &scales[t..t + 4], &xsums[t..t + 4], &mut out_tiles[t..t + 4]); }
        t += 4;
    }
    while t + 2 <= n {
        unsafe { gemv_tile_512_vbmi_impl::<BITS, G, HAS_BIAS, 2>(tile, cols, &luts[t..t + 2], &scales[t..t + 2], &xsums[t..t + 2], &mut out_tiles[t..t + 2]); }
        t += 2;
    }
    if t < n {
        unsafe { gemv_tile_512_vbmi_impl::<BITS, G, HAS_BIAS, 1>(tile, cols, &luts[t..t + 1], &scales[t..t + 1], &xsums[t..t + 1], &mut out_tiles[t..t + 1]); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,f16c,avx2,fma")]
unsafe fn dispatch_nt_512_bw<const BITS: usize, const G: usize, const HAS_BIAS: bool>(
    tile: &[u8], cols: usize, luts: &[&[u8]], scales: &[&[f32]], xsums: &[&[f32]], out_tiles: &mut [&mut [f32]],
) {
    let n = out_tiles.len();
    let mut t = 0usize;
    while t + 4 <= n {
        unsafe { gemv_tile_512_bw_impl::<BITS, G, HAS_BIAS, 4>(tile, cols, &luts[t..t + 4], &scales[t..t + 4], &xsums[t..t + 4], &mut out_tiles[t..t + 4]); }
        t += 4;
    }
    while t + 2 <= n {
        unsafe { gemv_tile_512_bw_impl::<BITS, G, HAS_BIAS, 2>(tile, cols, &luts[t..t + 2], &scales[t..t + 2], &xsums[t..t + 2], &mut out_tiles[t..t + 2]); }
        t += 2;
    }
    if t < n {
        unsafe { gemv_tile_512_bw_impl::<BITS, G, HAS_BIAS, 1>(tile, cols, &luts[t..t + 1], &scales[t..t + 1], &xsums[t..t + 1], &mut out_tiles[t..t + 1]); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi,f16c,avx2,fma")]
unsafe fn gemv_tile_512_vbmi(
    tile: &[u8], cols: usize, fmt: TmacFormat, luts: &[&[u8]], scales: &[&[f32]], xsums: &[&[f32]], out_tiles: &mut [&mut [f32]],
) {
    unsafe {
        match (fmt.bits, fmt.group_size, fmt.has_bias) {
            (2, 32, false) => dispatch_nt_512_vbmi::<2, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 32, true) => dispatch_nt_512_vbmi::<2, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 64, false) => dispatch_nt_512_vbmi::<2, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 64, true) => dispatch_nt_512_vbmi::<2, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 32, false) => dispatch_nt_512_vbmi::<3, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 32, true) => dispatch_nt_512_vbmi::<3, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 64, false) => dispatch_nt_512_vbmi::<3, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 64, true) => dispatch_nt_512_vbmi::<3, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 32, false) => dispatch_nt_512_vbmi::<4, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 32, true) => dispatch_nt_512_vbmi::<4, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 64, false) => dispatch_nt_512_vbmi::<4, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 64, true) => dispatch_nt_512_vbmi::<4, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            _ => gemv_tile_scalar(tile, cols, fmt, luts, scales, xsums, out_tiles),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,f16c,avx2,fma")]
unsafe fn gemv_tile_512_bw(
    tile: &[u8], cols: usize, fmt: TmacFormat, luts: &[&[u8]], scales: &[&[f32]], xsums: &[&[f32]], out_tiles: &mut [&mut [f32]],
) {
    unsafe {
        match (fmt.bits, fmt.group_size, fmt.has_bias) {
            (2, 32, false) => dispatch_nt_512_bw::<2, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 32, true) => dispatch_nt_512_bw::<2, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 64, false) => dispatch_nt_512_bw::<2, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 64, true) => dispatch_nt_512_bw::<2, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 32, false) => dispatch_nt_512_bw::<3, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 32, true) => dispatch_nt_512_bw::<3, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 64, false) => dispatch_nt_512_bw::<3, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 64, true) => dispatch_nt_512_bw::<3, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 32, false) => dispatch_nt_512_bw::<4, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 32, true) => dispatch_nt_512_bw::<4, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 64, false) => dispatch_nt_512_bw::<4, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 64, true) => dispatch_nt_512_bw::<4, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            _ => gemv_tile_scalar(tile, cols, fmt, luts, scales, xsums, out_tiles),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn gemv_tile_avx2_impl<const BITS: usize, const G: usize, const HAS_BIAS: bool, const NT: usize>(
    tile: &[u8],
    cols: usize,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;
    let ng = G / 4;
    let np = ng / 2;
    let blk_bytes = BITS * np * TMAC_TILE_M + TMAC_TILE_M * 2 * if HAS_BIAS { 2 } else { 1 };
    let bias_sub = (((1i32 << BITS) - 1) * (ng as i32) * 128) as i16;
    let nb = cols / G;

    let m0f = _mm256_set1_epi8(0x0F);
    let m00ff = _mm256_set1_epi16(0x00FF);
    let vbias = _mm256_set1_epi16(bias_sub);
    let mut fe0 = [_mm256_setzero_ps(); NT];
    let mut fe1 = [_mm256_setzero_ps(); NT];
    let mut fo0 = [_mm256_setzero_ps(); NT];
    let mut fo1 = [_mm256_setzero_ps(); NT];
    let tile_ptr = tile.as_ptr();

    for b in 0..nb {
        let bp = unsafe { tile_ptr.add(b * blk_bytes) };
        if b + 1 < nb {
            let pf = unsafe { bp.add(blk_bytes) as *const i8 };
            unsafe {
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf.add(64), _MM_HINT_T0);
                _mm_prefetch(pf.add(128), _MM_HINT_T0);
                _mm_prefetch(pf.add(192), _MM_HINT_T0);
            }
        }
        let mut acc_e = [_mm256_setzero_si256(); NT];
        let mut acc_o = [_mm256_setzero_si256(); NT];
        let mut wp = bp;
        for pi in 0..BITS {
            if pi > 0 {
                for t in 0..NT {
                    acc_e[t] = _mm256_slli_epi16::<1>(acc_e[t]);
                    acc_o[t] = _mm256_slli_epi16::<1>(acc_o[t]);
                }
            }
            for q in 0..np {
                let w = unsafe { _mm256_loadu_si256(wp as *const __m256i) };
                wp = unsafe { wp.add(32) };
                let i0 = _mm256_and_si256(w, m0f);
                let i1 = _mm256_and_si256(_mm256_srli_epi16::<4>(w), m0f);
                let loff = (b * ng + 2 * q) * 16;
                for t in 0..NT {
                    let lp = unsafe { luts[t].as_ptr().add(loff) };
                    let lut0 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(lp as *const __m128i)) };
                    let lut1 = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16) as *const __m128i)) };
                    let v0 = _mm256_shuffle_epi8(lut0, i0);
                    let v1 = _mm256_shuffle_epi8(lut1, i1);
                    acc_e[t] = _mm256_add_epi16(acc_e[t], _mm256_and_si256(v0, m00ff));
                    acc_o[t] = _mm256_add_epi16(acc_o[t], _mm256_srli_epi16::<8>(v0));
                    acc_e[t] = _mm256_add_epi16(acc_e[t], _mm256_and_si256(v1, m00ff));
                    acc_o[t] = _mm256_add_epi16(acc_o[t], _mm256_srli_epi16::<8>(v1));
                }
            }
        }
        let sc = wp as *const u16;
        let (se0, se1, so0, so1) = unsafe {
            (
                _mm256_cvtph_ps(_mm_loadu_si128(sc as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(sc.add(8) as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(sc.add(16) as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(sc.add(24) as *const __m128i)),
            )
        };
        let (be0, be1, bo0, bo1) = if HAS_BIAS {
            let bi = unsafe { sc.add(32) };
            unsafe {
                (
                    _mm256_cvtph_ps(_mm_loadu_si128(bi as *const __m128i)),
                    _mm256_cvtph_ps(_mm_loadu_si128(bi.add(8) as *const __m128i)),
                    _mm256_cvtph_ps(_mm_loadu_si128(bi.add(16) as *const __m128i)),
                    _mm256_cvtph_ps(_mm_loadu_si128(bi.add(24) as *const __m128i)),
                )
            }
        } else {
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps())
        };
        for t in 0..NT {
            let ae = _mm256_sub_epi16(acc_e[t], vbias);
            let ao = _mm256_sub_epi16(acc_o[t], vbias);
            let ls = _mm256_set1_ps(scales[t][b]);
            let qe0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae)));
            let qe1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(ae)));
            let qo0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao)));
            let qo1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(ao)));
            fe0[t] = _mm256_fmadd_ps(_mm256_mul_ps(se0, ls), qe0, fe0[t]);
            fe1[t] = _mm256_fmadd_ps(_mm256_mul_ps(se1, ls), qe1, fe1[t]);
            fo0[t] = _mm256_fmadd_ps(_mm256_mul_ps(so0, ls), qo0, fo0[t]);
            fo1[t] = _mm256_fmadd_ps(_mm256_mul_ps(so1, ls), qo1, fo1[t]);
            if HAS_BIAS {
                let xs = _mm256_set1_ps(xsums[t][b]);
                fe0[t] = _mm256_fmadd_ps(be0, xs, fe0[t]);
                fe1[t] = _mm256_fmadd_ps(be1, xs, fe1[t]);
                fo0[t] = _mm256_fmadd_ps(bo0, xs, fo0[t]);
                fo1[t] = _mm256_fmadd_ps(bo1, xs, fo1[t]);
            }
        }
    }
    for t in 0..NT {
        unsafe { store_tile_rows_256(out_tiles[t].as_mut_ptr(), fe0[t], fe1[t], fo0[t], fo1[t]); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dispatch_nt_avx2<const BITS: usize, const G: usize, const HAS_BIAS: bool>(
    tile: &[u8],
    cols: usize,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
) {
    let n = out_tiles.len();
    let mut t = 0usize;
    while t + 2 <= n {
        unsafe { gemv_tile_avx2_impl::<BITS, G, HAS_BIAS, 2>(tile, cols, &luts[t..t + 2], &scales[t..t + 2], &xsums[t..t + 2], &mut out_tiles[t..t + 2]); }
        t += 2;
    }
    if t < n {
        unsafe { gemv_tile_avx2_impl::<BITS, G, HAS_BIAS, 1>(tile, cols, &luts[t..t + 1], &scales[t..t + 1], &xsums[t..t + 1], &mut out_tiles[t..t + 1]); }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn gemv_tile_avx2(
    tile: &[u8],
    cols: usize,
    fmt: TmacFormat,
    luts: &[&[u8]],
    scales: &[&[f32]],
    xsums: &[&[f32]],
    out_tiles: &mut [&mut [f32]],
) {
    unsafe {
        match (fmt.bits, fmt.group_size, fmt.has_bias) {
            (2, 32, false) => dispatch_nt_avx2::<2, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 32, true) => dispatch_nt_avx2::<2, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 64, false) => dispatch_nt_avx2::<2, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (2, 64, true) => dispatch_nt_avx2::<2, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 32, false) => dispatch_nt_avx2::<3, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 32, true) => dispatch_nt_avx2::<3, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 64, false) => dispatch_nt_avx2::<3, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (3, 64, true) => dispatch_nt_avx2::<3, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 32, false) => dispatch_nt_avx2::<4, 32, false>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 32, true) => dispatch_nt_avx2::<4, 32, true>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 64, false) => dispatch_nt_avx2::<4, 64, false>(tile, cols, luts, scales, xsums, out_tiles),
            (4, 64, true) => dispatch_nt_avx2::<4, 64, true>(tile, cols, luts, scales, xsums, out_tiles),
            _ => gemv_tile_scalar(tile, cols, fmt, luts, scales, xsums, out_tiles),
        }
    }
}

/// Backing memory for packed cold expert matrices (64B-aligned heap vector or read-only file mmap).
pub enum TmacStorage {
    Owned { raw: Vec<u8>, start: usize, len: usize },
    #[cfg(unix)]
    Mapped { ptr: *const u8, map_len: usize, data_off: usize, data_len: usize },
    #[cfg(not(unix))]
    MappedPlaceholder,
}

unsafe impl Send for TmacStorage {}
unsafe impl Sync for TmacStorage {}

impl Drop for TmacStorage {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let TmacStorage::Mapped { ptr, map_len, .. } = *self {
            if !ptr.is_null() && map_len > 0 {
                unsafe extern "C" { fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32; }
                unsafe { munmap(ptr as *mut _, map_len); }
            }
        }
    }
}

impl TmacStorage {
    fn alloc_aligned(len: usize) -> (Self, *mut u8) {
        let mut raw = vec![0u8; len + 64];
        let base = raw.as_mut_ptr() as usize;
        let aligned = (base + 63) & !63;
        let start = aligned - base;
        let ptr = unsafe { raw.as_mut_ptr().add(start) };
        (Self::Owned { raw, start, len }, ptr)
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned { raw, start, len } => &raw[*start..*start + *len],
            #[cfg(unix)]
            Self::Mapped { ptr, data_off, data_len, .. } => unsafe { slice::from_raw_parts(ptr.add(*data_off), *data_len) },
            #[cfg(not(unix))]
            Self::MappedPlaceholder => &[],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TmacMatrixMeta {
    pub fmt: TmacFormat,
    pub rows: usize,
    pub cols: usize,
    pub n_expert: usize,
    pub expert_bytes: usize,
    pub tile_bytes: usize,
    pub offset: usize,
    pub byte_len: usize,
}

/// Cold CPU routed-expert store (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) in T-MAC bit-plane format.
pub struct TmacColdStore {
    pub mode: ColdLutMode,
    storage: TmacStorage,
    entries: HashMap<(usize, u8), TmacMatrixMeta>,
}

impl TmacColdStore {
    pub fn build_for_model(m: &Model, mode: ColdLutMode, cache_path: Option<&Path>) -> anyhow::Result<Option<Arc<Self>>> {
        let c = &m.cfg;
        if !c.is_moe() || c.hadamard.is_some() {
            return Ok(None);
        }
        let mut specs: Vec<(usize, u8, Tensor<'_>, TmacFormat)> = Vec::new();
        let mut total_bytes = 0usize;
        let mut fp = 0xCBF2_9CE4_8422_2325u64;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01B3);
        };

        for il in 0..c.n_layer {
            if !c.is_moe_layer(il) {
                continue;
            }
            for (kind, name) in [(0u8, "ffn_gate_exps.weight"), (1u8, "ffn_up_exps.weight"), (2u8, "ffn_down_exps.weight")] {
                let Ok(t) = m.w.layer(il, name) else { continue };
                let fmt = format_for(t.ty, mode);
                let rows_per_exp = t.rows / c.n_expert;
                if !cols_ok(t.cols, fmt) || rows_per_exp == 0 {
                    continue;
                }
                let exp_bytes = fmt.packed_bytes(rows_per_exp, t.cols);
                let byte_len = exp_bytes * c.n_expert;
                mix(&mut fp, il as u64);
                mix(&mut fp, kind as u64);
                mix(&mut fp, t.ty as u64);
                mix(&mut fp, t.rows as u64);
                mix(&mut fp, t.cols as u64);
                mix(&mut fp, fmt.bits as u64);
                mix(&mut fp, fmt.group_size as u64);
                mix(&mut fp, u64::from(fmt.has_bias));
                for &b in t.data.iter().take(64) {
                    mix(&mut fp, b as u64);
                }
                specs.push((il, kind, t, fmt));
                total_bytes += byte_len;
            }
        }
        if specs.is_empty() {
            return Ok(None);
        }

        let mut entries = HashMap::new();
        let mut cursor = 0usize;
        for &(il, kind, t, fmt) in &specs {
            let rows_per_exp = t.rows / c.n_expert;
            let exp_bytes = fmt.packed_bytes(rows_per_exp, t.cols);
            let byte_len = exp_bytes * c.n_expert;
            entries.insert((il, kind), TmacMatrixMeta {
                fmt,
                rows: rows_per_exp,
                cols: t.cols,
                n_expert: c.n_expert,
                expert_bytes: exp_bytes,
                tile_bytes: fmt.tile_bytes(t.cols),
                offset: cursor,
                byte_len,
            });
            cursor += byte_len;
        }

        if let Some(path) = cache_path {
            if let Some(store) = try_mmap_cache(path, c, mode, fp, total_bytes, &entries)? {
                crate::say!("T-MAC cold LUT: mmap cache hit {} ({} MB)", path.display(), total_bytes >> 20);
                return Ok(Some(Arc::new(store)));
            }
            let tmp_path = path.with_extension("tmac.tmp");
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let (storage, ptr) = TmacStorage::alloc_aligned(total_bytes);
            pack_all(c, &specs, &entries, ptr)?;
            let slice = unsafe { slice::from_raw_parts(ptr, total_bytes) };
            write_cache_file(&tmp_path, c, fp, total_bytes, slice)?;
            std::fs::rename(&tmp_path, path)?;
            if let Some(store) = try_mmap_cache(path, c, mode, fp, total_bytes, &entries)? {
                crate::say!("T-MAC cold LUT: packed & cached {} ({} MB)", path.display(), total_bytes >> 20);
                drop(storage);
                return Ok(Some(Arc::new(store)));
            }
            return Ok(Some(Arc::new(Self { mode, storage, entries })));
        }

        let (storage, ptr) = TmacStorage::alloc_aligned(total_bytes);
        if total_bytes >= (2 << 20) {
            crate::weights::hugepage(ptr as usize, total_bytes);
        }
        pack_all(c, &specs, &entries, ptr)?;
        crate::say!("T-MAC cold LUT: packed {} expert tensors ({} MB)", specs.len(), total_bytes >> 20);
        Ok(Some(Arc::new(Self { mode, storage, entries })))
    }

    pub fn layer_gate(&self, il: usize) -> Option<&TmacMatrixMeta> { self.entries.get(&(il, 0)) }
    pub fn layer_up(&self, il: usize) -> Option<&TmacMatrixMeta> { self.entries.get(&(il, 1)) }
    pub fn layer_down(&self, il: usize) -> Option<&TmacMatrixMeta> { self.entries.get(&(il, 2)) }
    pub fn layer_mats(&self, il: usize) -> Option<(&TmacMatrixMeta, &TmacMatrixMeta, &TmacMatrixMeta)> {
        Some((self.layer_gate(il)?, self.layer_up(il)?, self.layer_down(il)?))
    }

    pub fn expert_slice(&self, meta: &TmacMatrixMeta, expert: usize) -> &[u8] {
        let start = meta.offset + expert * meta.expert_bytes;
        &self.storage.as_slice()[start..start + meta.expert_bytes]
    }

    /// Evaluate rows `r_start..r_end` of `(meta, expert)` for `acts.len()` tokens, writing per-row outputs cleanly.
    /// Outputs via `emit(tok_idx, row_idx, val)`.
    pub fn gemv_rows(
        &self,
        meta: &TmacMatrixMeta,
        expert: usize,
        r_start: usize,
        r_end: usize,
        acts: &[&TmacActivation],
        mut emit: impl FnMut(usize, usize, f32),
    ) {
        let exp_bytes = self.expert_slice(meta, expert);
        let t0 = r_start / TMAC_TILE_M;
        let t1 = r_end.div_ceil(TMAC_TILE_M);
        let n_toks = acts.len();
        let mut luts_buf: [&[u8]; 4] = [&[]; 4];
        let mut sc_buf: [&[f32]; 4] = [&[]; 4];
        let mut xs_buf: [&[f32]; 4] = [&[]; 4];
        let mut out_raw = [[0.0f32; TMAC_TILE_M]; 4];

        let mut base = 0usize;
        while base < n_toks {
            let chunk = (n_toks - base).min(4);
            for j in 0..chunk {
                luts_buf[j] = &acts[base + j].lut;
                sc_buf[j] = &acts[base + j].scales;
                xs_buf[j] = &acts[base + j].xsums;
            }
            for tile_idx in t0..t1 {
                let row0 = tile_idx * TMAC_TILE_M;
                let tile_slice = &exp_bytes[tile_idx * meta.tile_bytes..(tile_idx + 1) * meta.tile_bytes];
                let [r0, r1, r2, r3] = &mut out_raw;
                let mut refs = [&mut r0[..], &mut r1[..], &mut r2[..], &mut r3[..]];
                gemv_tile(tile_slice, meta.cols, meta.fmt, &luts_buf[..chunk], &sc_buf[..chunk], &xs_buf[..chunk], &mut refs[..chunk]);
                let lo = r_start.saturating_sub(row0);
                let hi = (r_end - row0).min(TMAC_TILE_M);
                for j in 0..chunk {
                    for local_r in lo..hi {
                        emit(base + j, row0 + local_r, out_raw[j][local_r]);
                    }
                }
            }
            base += chunk;
        }
    }
}

fn cols_ok(cols: usize, fmt: TmacFormat) -> bool {
    cols > 0 && cols.is_multiple_of(fmt.group_size)
}

fn pack_all(c: &ModelConfig, specs: &[(usize, u8, Tensor<'_>, TmacFormat)], entries: &HashMap<(usize, u8), TmacMatrixMeta>, base_ptr: *mut u8) -> anyhow::Result<()> {
    for &(il, kind, t, fmt) in specs {
        let meta = entries[&(il, kind)];
        let dst = unsafe { slice::from_raw_parts_mut(base_ptr.add(meta.offset), meta.byte_len) };
        let tasks: Vec<(usize, usize)> = (0..c.n_expert).map(|e| (e, e * meta.expert_bytes)).collect();
        tasks.into_par_iter().try_for_each(|(e, e_off)| -> anyhow::Result<()> {
            let exp_t = t.expert(e, c.n_expert);
            let dst_e = unsafe { slice::from_raw_parts_mut(dst.as_ptr().add(e_off) as *mut u8, meta.expert_bytes) };
            pack_tensor_into_seq(&exp_t, fmt, dst_e)
        })?;
    }
    Ok(())
}

fn write_cache_file(path: &Path, c: &ModelConfig, fp: u64, total_bytes: usize, payload: &[u8]) -> anyhow::Result<()> {
    let mut f = OpenOptions::new().create(true).write(true).truncate(true).open(path)
        .with_context(|| format!("create T-MAC cache {}", path.display()))?;
    let mut header = [0u8; CACHE_ALIGN];
    header[..6].copy_from_slice(TMAC_CACHE_MAGIC);
    header[6..8].copy_from_slice(&1u16.to_le_bytes());
    header[8..12].copy_from_slice(&(c.n_layer as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(c.n_expert as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(c.n_embd as u32).to_le_bytes());
    header[20..24].copy_from_slice(&(c.n_ff_exp as u32).to_le_bytes());
    header[24..32].copy_from_slice(&fp.to_le_bytes());
    header[32..40].copy_from_slice(&(total_bytes as u64).to_le_bytes());
    f.write_all(&header)?;
    f.write_all(payload)?;
    f.sync_data()?;
    Ok(())
}

fn try_mmap_cache(
    path: &Path,
    c: &ModelConfig,
    mode: ColdLutMode,
    fp: u64,
    total_bytes: usize,
    entries: &HashMap<(usize, u8), TmacMatrixMeta>,
) -> anyhow::Result<Option<TmacColdStore>> {
    #[cfg(unix)]
    {
        use std::io::Read;
        use std::os::fd::AsRawFd;
        let Ok(mut f) = File::open(path) else { return Ok(None) };
        let meta = f.metadata()?;
        if (meta.len() as usize) != CACHE_ALIGN + total_bytes {
            return Ok(None);
        }
        let mut hdr = [0u8; CACHE_ALIGN];
        if f.read_exact(&mut hdr).is_err() {
            return Ok(None);
        }
        if &hdr[..6] != TMAC_CACHE_MAGIC || u16::from_le_bytes([hdr[6], hdr[7]]) != 1 {
            return Ok(None);
        }
        let n_layer = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let n_expert = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let n_embd = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let n_ff = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
        let file_fp = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        let file_len = u64::from_le_bytes(hdr[32..40].try_into().unwrap()) as usize;
        if (n_layer, n_expert, n_embd, n_ff, file_fp, file_len) != (c.n_layer, c.n_expert, c.n_embd, c.n_ff_exp, fp, total_bytes) {
            return Ok(None);
        }
        unsafe extern "C" {
            fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
        }
        let map_len = CACHE_ALIGN + total_bytes;
        let ptr = unsafe { mmap(std::ptr::null_mut(), map_len, 1 /* PROT_READ */, 2 /* MAP_PRIVATE */, f.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Ok(None);
        }
        if total_bytes >= (2 << 20) {
            crate::weights::hugepage(ptr as usize + CACHE_ALIGN, total_bytes);
        }
        return Ok(Some(TmacColdStore {
            mode,
            storage: TmacStorage::Mapped { ptr: ptr as *const u8, map_len, data_off: CACHE_ALIGN, data_len: total_bytes },
            entries: entries.clone(),
        }));
    }
    #[cfg(not(unix))]
    {
        let _ = (path, c, mode, fp, total_bytes, entries);
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-18)) as f32
    }

    #[test]
    fn tmac_isa_equivalence_and_accuracy() {
        let (rows, cols) = (64usize, 256usize);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng % 2001) as f32 - 1000.0) * 0.0025
        };
        let w: Vec<f32> = (0..rows * cols).map(|_| next_f()).collect();
        let x_vecs: Vec<Vec<f32>> = (0..4).map(|_| (0..cols).map(|_| next_f()).collect()).collect();

        for (fmt, min_cos) in [
            (TmacFormat { bits: 2, group_size: 32, has_bias: false }, 0.90f32),
            (TmacFormat { bits: 2, group_size: 32, has_bias: true }, 0.90f32),
            (TmacFormat { bits: 2, group_size: 64, has_bias: true }, 0.88f32),
            (TmacFormat { bits: 3, group_size: 32, has_bias: false }, 0.97f32),
            (TmacFormat { bits: 4, group_size: 32, has_bias: false }, 0.99f32),
        ] {
            let mut packed = vec![0u8; fmt.packed_bytes(rows, cols)];
            pack_floats(&w, rows, cols, fmt, &mut packed).unwrap();

            let mut acts = vec![TmacActivation::default(); 4];
            let mut scalar_luts = vec![vec![0u8; 4 * cols]; 4];
            let mut scalar_sc = vec![vec![0.0f32; cols / fmt.group_size]; 4];
            let mut scalar_xs = vec![vec![0.0f32; cols / fmt.group_size]; 4];
            for (t, x) in x_vecs.iter().enumerate() {
                acts[t].build(x, fmt.group_size);
                build_lut_scalar(x, fmt.group_size, &mut scalar_luts[t], &mut scalar_sc[t], &mut scalar_xs[t]);
                let lut_diff: i32 = acts[t].lut.iter().zip(&scalar_luts[t]).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap();
                assert!(lut_diff <= 1, "AVX2 LUT differs by {lut_diff} on {fmt:?}");
            }

            let tile_bytes = fmt.tile_bytes(cols);
            let mut out_scalar = vec![vec![0.0f32; rows]; 4];
            let mut out_fast = vec![vec![0.0f32; rows]; 4];

            for tile_idx in 0..(rows / TMAC_TILE_M) {
                let tile = &packed[tile_idx * tile_bytes..(tile_idx + 1) * tile_bytes];
                let l_refs: Vec<&[u8]> = acts.iter().map(|a| a.lut.as_slice()).collect();
                let s_refs: Vec<&[f32]> = acts.iter().map(|a| a.scales.as_slice()).collect();
                let x_refs: Vec<&[f32]> = acts.iter().map(|a| a.xsums.as_slice()).collect();
                let mut o_s = [[0.0f32; TMAC_TILE_M]; 4];
                let mut o_f = [[0.0f32; TMAC_TILE_M]; 4];
                {
                    let (a, bcd) = o_s.split_at_mut(1);
                    let (b, cd) = bcd.split_at_mut(1);
                    let (c, d) = cd.split_at_mut(1);
                    let mut rs = [&mut a[0][..], &mut b[0][..], &mut c[0][..], &mut d[0][..]];
                    gemv_tile_scalar(tile, cols, fmt, &l_refs, &s_refs, &x_refs, &mut rs);
                }
                for isa in [TmacIsa::Avx512Vbmi, TmacIsa::Avx512Bw, TmacIsa::Avx2].into_iter().filter(|i| i.supported()) {
                    let mut o_f = [[0.0f32; TMAC_TILE_M]; 4];
                    let [a, b, c, d] = &mut o_f;
                    let mut rf = [&mut a[..], &mut b[..], &mut c[..], &mut d[..]];
                    gemv_tile_with_isa(tile, cols, fmt, &l_refs, &s_refs, &x_refs, &mut rf, isa);
                    for t in 0..4 {
                        let max_diff = o_s[t].iter().zip(&o_f[t]).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                        assert!(max_diff < 1e-4, "{isa:?} vs scalar drift {max_diff} for {fmt:?}");
                    }
                }
                {
                    let (a, bcd) = o_f.split_at_mut(1);
                    let (b, cd) = bcd.split_at_mut(1);
                    let (c, d) = cd.split_at_mut(1);
                    let mut rf = [&mut a[0][..], &mut b[0][..], &mut c[0][..], &mut d[0][..]];
                    gemv_tile(tile, cols, fmt, &l_refs, &s_refs, &x_refs, &mut rf);
                }
                for t in 0..4 {
                    out_scalar[t][tile_idx * TMAC_TILE_M..(tile_idx + 1) * TMAC_TILE_M].copy_from_slice(&o_s[t]);
                    out_fast[t][tile_idx * TMAC_TILE_M..(tile_idx + 1) * TMAC_TILE_M].copy_from_slice(&o_f[t]);
                }
            }

            for t in 0..4 {
                let max_isa_diff = out_scalar[t].iter().zip(&out_fast[t]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_isa_diff < 1e-4, "ISA vs scalar drift {max_isa_diff} for {fmt:?}");

                let mut ref_y = vec![0.0f32; rows];
                for r in 0..rows {
                    ref_y[r] = w[r * cols..(r + 1) * cols].iter().zip(&x_vecs[t]).map(|(a, b)| a * b).sum();
                }
                let cos = cosine(&out_fast[t], &ref_y);
                assert!(cos >= min_cos, "{fmt:?} cosine {cos} < {min_cos}");
            }
        }
    }
}
