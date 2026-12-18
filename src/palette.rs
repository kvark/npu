//! Weights as indices into a palette, [`DType::P4`](crate::DType::P4), and
//! how to round values to them.
//!
//! A value rounded alone loses much of what a model knows. With the
//! [`moments`](quantize_p4) of the inputs that its row multiplies, each
//! error is made up for by the values after it, as in GPTQ (Frantar et al.,
//! 2022).

use crate::{
    cpu,
    ir::{Bf16, P4_PALETTE},
};
use std::{ops::Range, sync::Mutex};

/// Bytes of the palette, ahead of the scales.
const PALETTE_BYTES: usize = 2 * P4_PALETTE;
/// Rounds of fitting the palette and the scales to each other.
const ROUNDS: usize = 25;
/// How far the first palette reaches, in mean magnitudes of a row.
const REACH: f32 = 2.9;
/// What is added to the moments of each input, of their mean.
const DAMPING: f64 = 0.01;

/// The palette, the scales of rows and the indices of a `P4` tensor of
/// `columns`.
pub(crate) type Parts<'a> = ([f32; P4_PALETTE], &'a [[u8; 4]], &'a [u8]);

pub(crate) fn parts(data: &[u8], columns: usize) -> Parts<'_> {
    let rows = (data.len() - PALETTE_BYTES) / (4 + columns / 2);
    let (palette, rest) = data.split_at(PALETTE_BYTES);
    let (scales, indices) = rest.split_at(4 * rows);
    let palette = palette.as_chunks::<2>().0;
    let palette = std::array::from_fn(|i| Bf16(u16::from_le_bytes(palette[i])).to_f32());
    (palette, scales.as_chunks().0, indices)
}

/// The values of row `index` of [`Parts`], into `out`.
pub(crate) fn row((palette, scales, indices): Parts, index: usize, out: &mut [f32]) {
    let scale = f32::from_le_bytes(scales[index]);
    let values = palette.map(|value| scale * value);
    let indices = &indices[index * out.len() / 2..];
    for (pair, &byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(indices) {
        *pair = [values[(byte & 15) as usize], values[(byte >> 4) as usize]];
    }
}

/// The values of rows `rows` of a [`DType::P4`](crate::DType::P4) tensor of
/// `columns`, into `out`.
pub fn dequantize_p4(data: &[u8], columns: usize, rows: Range<usize>, out: &mut [f32]) {
    let parts = parts(data, columns);
    for (index, out) in rows.zip(out.chunks_exact_mut(columns)) {
        row(parts, index, out);
    }
}

/// Adds the moments of rows of `columns` inputs to `moments`, of `[columns,
/// columns]`: the products of each two inputs of a row, for
/// [`quantize_p4`].
pub fn add_moments(moments: &mut [f32], inputs: &[f32], columns: usize) {
    /// Rows that stay in the caches while each sum takes them.
    const ROWS: usize = 64;
    let k = columns;
    assert!(
        moments.len() == k * k && inputs.len().is_multiple_of(k),
        "moments of {} for rows of {k} in {}",
        moments.len(),
        inputs.len()
    );
    // Each sum with those of later inputs, then the same the other way.
    let threads = cpu::threads_for(k, inputs.len() * k / 2);
    let share = k.div_ceil(threads);
    let shares = Mutex::new(moments.chunks_mut(share * k).enumerate());
    cpu::on_threads(threads, &|_| {
        let Some((index, sums)) = shares.lock().unwrap().next() else {
            return;
        };
        for rows in inputs.chunks(ROWS * k) {
            for (i, sums) in (index * share..).zip(sums.chunks_exact_mut(k)) {
                for row in rows.chunks_exact(k) {
                    let by = row[i];
                    for (sum, value) in sums[i..].iter_mut().zip(&row[i..]) {
                        *sum += by * value;
                    }
                }
            }
        }
    });
    for i in 0..k {
        for j in 0..i {
            moments[i * k + j] = moments[j * k + i];
        }
    }
}

/// Rows of `columns` values as [`DType::P4`](crate::DType::P4).
///
/// `moments`, of `[columns, columns]`, are the sums of the products of each
/// two of the inputs that the rows are to multiply, over inputs like those
/// of their use: see [`add_moments`]. Without them each value is rounded
/// alone, which costs a model far more.
pub fn quantize_p4(values: &[f32], columns: usize, moments: Option<&[f32]>) -> Vec<u8> {
    assert!(
        columns > 0 && columns.is_multiple_of(2) && values.len().is_multiple_of(columns),
        "{} values are not rows of an even {columns}",
        values.len()
    );
    let k = columns;
    // How much the error of a column counts: by the root of the energy of
    // its input, between the errors of weights and those of results.
    let weights: Vec<f32> = match moments {
        Some(moments) => {
            assert_eq!(moments.len(), k * k, "moments of {k} inputs");
            let mean = (0..k).map(|i| moments[i * k + i]).sum::<f32>() / k as f32;
            let weight = |i: usize| (moments[i * k + i] / mean).max(1e-4).sqrt();
            (0..k).map(weight).collect()
        }
        None => vec![1.0; k],
    };
    let (palette, scales) = fit(values, k, &weights);
    let factor = moments.map(|moments| factor(moments, k));
    let middles: Vec<f32> = palette.windows(2).map(|p| (p[0] + p[1]) / 2.0).collect();

    let mut indices = vec![0u8; values.len() / 2];
    let rows = values.chunks_exact(k).zip(indices.chunks_exact_mut(k / 2));
    let rows = Mutex::new(rows.zip(&scales));
    let threads = cpu::threads_for(scales.len(), values.len() * k / 64);
    cpu::on_threads(threads, &|_| {
        let mut left = vec![0.0; k];
        loop {
            let Some(((row, indices), &scale)) = rows.lock().unwrap().next() else {
                return;
            };
            let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            left.copy_from_slice(row);
            for i in 0..k {
                let index = middles.partition_point(|&m| m < left[i] * inverse);
                indices[i / 2] |= (index as u8) << (4 * (i % 2));
                // The values after it take what this one lost.
                if let Some(ref factor) = factor {
                    let factors = &factor[i * k + i..(i + 1) * k];
                    let error = (left[i] - scale * palette[index]) / factors[0];
                    for (value, factor) in left[i + 1..].iter_mut().zip(&factors[1..]) {
                        *value -= error * factor;
                    }
                }
            }
        }
    });

    let palette = palette.iter().map(|&value| Bf16::from_f32(value).0);
    let mut bytes: Vec<u8> = palette.flat_map(u16::to_le_bytes).collect();
    bytes.extend(scales.iter().flat_map(|scale| scale.to_le_bytes()));
    bytes.extend(indices);
    bytes
}

/// A palette in rising order, as `bf16` has it, and a scale for each row of
/// `k` values, with the least error that `weights` count by column.
fn fit(values: &[f32], k: usize, weights: &[f32]) -> ([f32; P4_PALETTE], Vec<f32>) {
    let total: f32 = weights.iter().sum();
    let energy = |row: &[f32]| row.iter().zip(weights).map(|(v, w)| v * v * w).sum::<f32>();
    let rows = values.chunks_exact(k);
    let mut scales: Vec<f32> = rows.map(|row| (energy(row) / total).sqrt()).collect();
    let half = P4_PALETTE as f32 / 2.0;
    let mut palette: [f32; P4_PALETTE] =
        std::array::from_fn(|i| (i as f32 + 0.5 - half) / half * REACH);
    let threads = cpu::threads_for(scales.len(), values.len());
    let share = scales.len().div_ceil(threads);
    for _ in 0..ROUNDS {
        let middles: Vec<f32> = palette.windows(2).map(|p| (p[0] + p[1]) / 2.0).collect();
        // Of each entry: the values that took it by their scales, and the
        // squares of those.
        let sums = Mutex::new([(0f64, 0f64); P4_PALETTE]);
        let shares = scales.chunks_mut(share).zip(values.chunks(share * k));
        let shares = Mutex::new(shares);
        cpu::on_threads(threads, &|_| {
            let Some((scales, values)) = shares.lock().unwrap().next() else {
                return;
            };
            let mut own = [(0f64, 0f64); P4_PALETTE];
            for (scale, row) in scales.iter_mut().zip(values.chunks_exact(k)) {
                if *scale == 0.0 {
                    continue;
                }
                let (mut product, mut square) = (0f64, 0f64);
                for (&value, &weight) in row.iter().zip(weights) {
                    let index = middles.partition_point(|&m| m < value / *scale);
                    let entry = palette[index];
                    product += (value * entry * weight) as f64;
                    square += (entry * entry * weight) as f64;
                    own[index].0 += (value * *scale * weight) as f64;
                    own[index].1 += (*scale * *scale * weight) as f64;
                }
                if product > 0.0 && square > 0.0 {
                    *scale = (product / square) as f32;
                }
            }
            let mut sums = sums.lock().unwrap();
            for (sum, own) in sums.iter_mut().zip(own) {
                *sum = (sum.0 + own.0, sum.1 + own.1);
            }
        });
        let sums = sums.into_inner().unwrap();
        for (entry, (values, squares)) in palette.iter_mut().zip(sums) {
            if squares > 0.0 {
                *entry = (values / squares) as f32;
            }
        }
        palette.sort_by(f32::total_cmp);
    }
    (palette.map(|value| Bf16::from_f32(value).to_f32()), scales)
}

/// The upper factor `U` of the inverse of the damped `moments` of `k`
/// inputs, `U^T U`: how much each later value makes up for the error of an
/// earlier one.
fn factor(moments: &[f32], k: usize) -> Vec<f32> {
    let mut r: Vec<f64> = moments.iter().map(|&m| m as f64).collect();
    let mean = (0..k).map(|i| r[i * k + i]).sum::<f64>() / k as f64;
    for i in 0..k {
        r[i * k + i] += DAMPING * mean.max(f64::MIN_POSITIVE);
    }
    // The upper `R` of `R R^T`, from the last column to the first: its
    // inverse is `U`.
    for j in (0..k).rev() {
        let root = r[j * k + j].sqrt();
        for i in 0..=j {
            r[i * k + j] /= root;
        }
        let column: Vec<f64> = (0..j).map(|i| r[i * k + j]).collect();
        let threads = cpu::threads_for(j, j * j / 2);
        let share = j.div_ceil(threads).max(1);
        let shares = Mutex::new(r[..j * k].chunks_mut(share * k).enumerate());
        cpu::on_threads(threads, &|_| {
            let Some((index, rows)) = shares.lock().unwrap().next() else {
                return;
            };
            for (i, row) in (index * share..).zip(rows.chunks_exact_mut(k)) {
                let by = column[i];
                for (value, other) in row[i..j].iter_mut().zip(&column[i..]) {
                    *value -= by * other;
                }
            }
        });
    }
    // Each row `x` of the inverse, from `x R = e`.
    let mut inverse = vec![0f32; k * k];
    let rows = Mutex::new(inverse.chunks_exact_mut(k).enumerate());
    cpu::on_threads(cpu::threads_for(k, k * k * k / 6), &|_| {
        let mut x = vec![0f64; k];
        loop {
            let Some((i, out)) = rows.lock().unwrap().next() else {
                return;
            };
            x.fill(0.0);
            x[i] = 1.0;
            for j in i..k {
                let value = x[j] / r[j * k + j];
                x[j] = value;
                let rest = &r[j * k + j + 1..(j + 1) * k];
                for (x, r) in x[j + 1..].iter_mut().zip(rest) {
                    *x -= value * r;
                }
            }
            for (out, &x) in out.iter_mut().zip(&x) {
                *out = x as f32;
            }
        }
    });
    inverse
}

#[cfg(test)]
mod tests {
    /// With the moments of inputs that depend on each other, results are
    /// closer than those of values rounded alone.
    #[test]
    fn moments_make_up_for_errors() {
        let (n, k, samples) = (8, 32, 256);
        let mut state = 7u32;
        let mut noise = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        let w: Vec<f32> = (0..n * k).map(|_| noise()).collect();
        // Each input is most of the one before it.
        let mut x = vec![0.0; samples * k];
        for row in x.chunks_exact_mut(k) {
            let mut last = 0.0;
            for value in row {
                last = 0.9 * last + noise();
                *value = last;
            }
        }
        let error = |bytes: &[u8]| {
            let mut rounded = vec![0.0; n * k];
            super::dequantize_p4(bytes, k, 0..n, &mut rounded);
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            let rows = w.chunks_exact(k).zip(rounded.chunks_exact(k));
            let errors =
                rows.flat_map(|(w, r)| x.chunks_exact(k).map(|x| (dot(x, w) - dot(x, r)).powi(2)));
            errors.sum::<f32>()
        };
        let alone = super::quantize_p4(&w, k, None);
        assert_eq!(alone.len(), 32 + 4 * n + n * k / 2);
        let mut moments = vec![0.0; k * k];
        super::add_moments(&mut moments, &x, k);
        assert_eq!(moments[k + 3], moments[3 * k + 1]);
        let first: f32 = x.chunks_exact(k).map(|row| row[0] * row[1]).sum();
        assert!((moments[1] - first).abs() < 1e-3 * first.abs());
        let informed = super::quantize_p4(&w, k, Some(&moments));
        let (alone, informed) = (error(&alone), error(&informed));
        assert!(informed < 0.7 * alone, "{informed} against {alone}");
    }
}
