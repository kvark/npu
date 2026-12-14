//! Comparisons of a device's outputs with the CPU's.

/// The worst error of `a` against `b`, relative to the largest magnitude
/// of `b`, and where it is. Values that are not finite are infinitely off.
pub fn worst(a: &[f32], b: &[f32]) -> (usize, f32) {
    assert_eq!(a.len(), b.len(), "Lengths differ");
    let scale = (b.iter().fold(0f32, |m, v| m.max(v.abs()))).max(f32::MIN_POSITIVE);
    let error = |(a, b): (&f32, &f32)| match (a - b).abs() / scale {
        e if e.is_nan() || !a.is_finite() => f32::INFINITY,
        e => e,
    };
    let errors = a.iter().zip(b).map(error).enumerate();
    errors.fold((0, 0.0), |m, (i, e)| if e > m.1 { (i, e) } else { m })
}
