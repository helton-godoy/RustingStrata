//! Block encoders used to reduce dense device weights at load time.

use super::{GgmlType, dequant_row, f16, tables::KVALUES_IQ4NL};
use crate::weights::Tensor;
use rayon::prelude::*;

fn peak(values: &[f32]) -> f32 {
    values.iter().copied().max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap()
}

fn scale(out: &mut [u8], value: f32) -> f32 {
    let d = f16::from_f32(value.clamp(-65504.0, 65504.0));
    out[..2].copy_from_slice(&d.to_le_bytes());
    if d.to_f32() == 0.0 { 0.0 } else { d.to_f32().recip() }
}

fn row(input: &[f32], output: &mut [u8], ty: GgmlType, block: impl Fn(&[f32], &mut [u8])) {
    assert_eq!(input.len() % 32, 0);
    assert_eq!(output.len(), ty.row_bytes(input.len() as u64));
    for (x, b) in input.as_chunks::<32>().0.iter().zip(output.chunks_exact_mut(ty.block_bytes())) {
        block(x, b);
    }
}

pub fn quantize_row_q4_0(input: &[f32], output: &mut [u8]) {
    row(input, output, GgmlType::Q4_0, |x, b| {
        let id = scale(b, peak(x) / -8.0);
        let q = |v: f32| ((v * id).round() as i32).clamp(-8, 7) as i16 + 8;
        for i in 0..16 { b[2 + i] = (q(x[i]) | (q(x[i + 16]) << 4)) as u8; }
    });
}

pub fn quantize_row_q5_0(input: &[f32], output: &mut [u8]) {
    row(input, output, GgmlType::Q5_0, |x, b| {
        let id = scale(b, peak(x) / -16.0);
        let q = |v: f32| (((v * id).round() as i32).clamp(-16, 15) + 16) as u32;
        let mut high = 0;
        for i in 0..16 {
            let (a, c) = (q(x[i]), q(x[i + 16]));
            b[6 + i] = ((a & 15) | ((c & 15) << 4)) as u8;
            high |= ((a >> 4) << i) | ((c >> 4) << (i + 16));
        }
        b[2..6].copy_from_slice(&high.to_le_bytes());
    });
}

pub fn quantize_row_q8_0(input: &[f32], output: &mut [u8]) {
    row(input, output, GgmlType::Q8_0, |x, b| {
        let id = scale(b, peak(x).abs() / 127.0);
        for (v, q) in x.iter().zip(&mut b[2..]) {
            *q = ((v * id).round() as i32).clamp(-127, 127) as i8 as u8;
        }
    });
}

pub fn quantize_row_iq4_nl(input: &[f32], output: &mut [u8]) {
    row(input, output, GgmlType::IQ4NL, |x, b| {
        let id = scale(b, peak(x) / -127.0);
        let q = |v: f32| {
            let v = v * id;
            let hi = KVALUES_IQ4NL.partition_point(|&k| (k as f32) < v).clamp(1, 15);
            let lo = hi - 1;
            if v < (KVALUES_IQ4NL[lo] as f32 + KVALUES_IQ4NL[hi] as f32) * 0.5 { lo as u8 } else { hi as u8 }
        };
        for i in 0..16 { b[2 + i] = q(x[i]) | (q(x[i + 16]) << 4); }
    });
}

/// Encodes unscaled rows. The caller keeps the source tensor's post-dequant multiplier.
pub fn quantize_tensor_to(t: &Tensor<'_>, dst: GgmlType) -> anyhow::Result<Vec<u8>> {
    let encode = match dst {
        GgmlType::Q4_0 => quantize_row_q4_0,
        GgmlType::Q5_0 => quantize_row_q5_0,
        GgmlType::Q8_0 => quantize_row_q8_0,
        GgmlType::IQ4NL => quantize_row_iq4_nl,
        _ => anyhow::bail!("unsupported dense requant type {}", dst.name()),
    };
    let stride = dst.row_bytes(t.cols as u64);
    anyhow::ensure!(stride > 0 && t.cols.is_multiple_of(dst.block_elems()), "unaligned dense requant row: {}", t.cols);
    let mut data = vec![0; t.rows * stride];
    data.par_chunks_mut(stride).zip(t.data.par_chunks(t.row_bytes())).try_for_each_init(
        || vec![0f32; t.cols],
        |values, (out, src)| {
            dequant_row(t.ty, src, values);
            anyhow::ensure!(values.iter().all(|x| x.is_finite()), "non-finite weights in dense requant");
            encode(values, out);
            Ok(())
        },
    )?;
    Ok(data)
}

#[test]
fn dense_requant_round_trip() {
    let input: Vec<_> = (0..96).map(|i| if i < 32 { 0.0 } else { ((i * 31 % 89) as f32 - 44.0) / 44.0 }).collect();
    let bytes: Vec<_> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tensor = Tensor { ty: GgmlType::F32, cols: 96, rows: 1, data: &bytes, scale: 2.0 };
    for (ty, tolerance) in [(GgmlType::Q4_0, 0.14), (GgmlType::Q5_0, 0.07), (GgmlType::Q8_0, 0.005), (GgmlType::IQ4NL, 0.15)] {
        let data = quantize_tensor_to(&tensor, ty).unwrap();
        let mut output = vec![0.0; input.len()];
        dequant_row(ty, &data, &mut output);
        assert!(output[..32].iter().all(|&x| x == 0.0));
        let errors: Vec<_> = input.iter().zip(output).map(|(x, y)| (x - y).abs()).collect();
        assert!(errors.iter().all(|&e| e <= tolerance), "{ty:?}: {errors:?}");
        assert!(errors.iter().map(|e| e * e).sum::<f32>() / (errors.len() as f32) < tolerance * tolerance / 3.0);
    }
}
