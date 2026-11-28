//! The Wilson–Hilferty approximation of `χ²` quantiles.

use minikalman::matrix::MatrixDataType;

/// The `χ²ₖ` quantile at the standard-normal quantile `z`, divided by `k`.
///
/// Wilson–Hilferty: `χ²ₖ/k` is close to normal after a cube root, so the quantile is
/// `(1 − 2/(9k) + z·√(2/(9k)))³`. In the upper tail, the relative error is below 1 % for
/// `k ≥ 3` at the usual levels; for `k = 1` the quantile is about 30 % too large. The lower
/// tail needs a larger `k`: at `z = −2.576` the error is 50 % for `k = 3`, but below 0.2 %
/// for `k ≥ 50`. The factor stays near `1`, so fixed-point types represent it well. A negative base (small `k`, negative `z`) gives `0`, the smallest
/// possible quantile. A `k` that is not positive also gives `0`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
pub(super) fn quantile_factor<T: MatrixDataType>(k: T, z: T) -> T {
    if k <= T::zero() {
        return T::zero();
    }

    let nine = T::from_u8(9).expect("representable");
    let two = T::one() + T::one();
    let v = two / (nine * k);
    let base = T::one() - v + z * v.square_root();
    if base <= T::zero() {
        return T::zero();
    }

    base * base * base
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks `k·factor` against a tabulated `χ²` quantile within `tolerance`, relative.
    fn assert_quantile(k: f64, z: f64, expected: f64, tolerance: f64) {
        let q = k * quantile_factor(k, z);
        assert!(
            (q - expected).abs() / expected < tolerance,
            "χ²({k}) at z = {z}: {q}, expected {expected}"
        );
    }

    #[test]
    fn matches_tabulated_quantiles() {
        assert_quantile(10.0, 1.645, 18.307, 0.005);
        assert_quantile(10.0, 2.326, 23.209, 0.005);
        assert_quantile(10.0, -1.645, 3.940, 0.01);
        assert_quantile(100.0, 2.576, 140.169, 0.002);
        assert_quantile(50.0, -2.576, 27.991, 0.002);
        assert_quantile(3.0, 1.645, 7.815, 0.01);
    }

    #[test]
    fn degenerate_inputs_give_zero() {
        assert_eq!(quantile_factor(0.0, 2.0), 0.0);
        assert_eq!(quantile_factor(1.0, -5.0), 0.0);
    }
}
