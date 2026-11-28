//! UD factors `P = U·D·Uᵀ` of a covariance, with Bierman's scalar measurement update.

use super::is_positive;
use minikalman::matrix::MatrixDataType;

/// The UD factors `P = U·D·Uᵀ` of a symmetric positive semi-definite matrix: `U` unit upper
/// triangular, `D` diagonal and non-negative.
///
/// Updates act on the factors, so `P` stays symmetric and `D` non-negative by construction,
/// whatever the rounding. The covariance form `P ← P − K·ψᵀ·P` has neither guarantee and can
/// turn indefinite over long runs, most of all in f32 and with poorly excited directions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct UdFactors<T, const N: usize> {
    /// `U`; only the strictly upper triangle is read, the unit diagonal is implied.
    u: [[T; N]; N],
    /// The diagonal of `D`; non-negative.
    d: [T; N],
}

impl<T: MatrixDataType, const N: usize> UdFactors<T, N> {
    /// The factors of `p0·I`: `U = I`, `D = p0·I`.
    pub(crate) fn scaled_identity(p0: T) -> Self {
        Self {
            u: [[T::zero(); N]; N],
            d: [p0; N],
        }
    }

    /// `P ← P/μ`: scales `D` alone. `O(N)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub(crate) fn forget(&mut self, mu: T) {
        if mu < T::one() {
            self.d = self.d.map(|d| d / mu);
        }
    }

    /// `tr(P) = Σⱼ dⱼ·‖uⱼ‖²` over the columns `uⱼ` of `U`. `O(N²)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub(crate) fn trace(&self) -> T {
        (0..N).zip(self.d).fold(T::zero(), |sum, (j, d)| {
            let column = self.u.iter().take(j).filter_map(|row| row.get(j));
            let norm = column.fold(T::one(), |n, &x| n + x * x);
            sum + d * norm
        })
    }

    /// The matrix `P = U·D·Uᵀ`: `Pᵢⱼ = Σₖ uᵢₖ·dₖ·uⱼₖ`. `O(N³)`.
    #[expect(
        clippy::indexing_slicing,
        reason = "i, j < N from from_fn, k < N from enumerate, and every array is N or N × N"
    )]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub(crate) fn matrix(&self) -> [[T; N]; N] {
        let u = self.unit_upper();
        core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                self.d
                    .iter()
                    .enumerate()
                    .fold(T::zero(), |sum, (k, &d)| sum + u[i][k] * d * u[j][k])
            })
        })
    }

    /// Applies Bierman's update for a scalar measurement with sensitivity `h` and noise
    /// variance `r` (Bierman 1977, §V.3), and returns the gain `K = P·h/α`.
    ///
    /// Returns `None` and keeps the factors if the innovation variance `α = hᵀ·P·h + r` is
    /// not positive or is NaN. With `r > 0`, every pivot `dⱼ` stays non-negative.
    /// `O(N²)`.
    #[expect(
        clippy::indexing_slicing,
        reason = "i < j < N from the loops, and every array is N or N × N"
    )]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub(crate) fn update(&mut self, h: &[T; N], r: T) -> Option<[T; N]> {
        let f = self.decorrelated(h);
        let total = (0..N).fold(r, |alpha, j| alpha + (self.d[j] * f[j]) * f[j]);
        if !is_positive(total) {
            return None;
        }

        // The unnormalized gain of the states processed so far.
        let mut gain = [T::zero(); N];
        let mut alpha = r;
        for j in 0..N {
            let (fj, dj) = (f[j], self.d[j]);
            let gj = dj * fj;
            let alpha_prev = alpha;
            alpha += gj * fj;
            self.d[j] = scale_pivot(dj, alpha_prev, gj * fj, alpha);

            // U[i][j] − fⱼ·(gain[i]/αⱼ₋₁): the scaled gain stays in range in fixed point.
            for i in 0..j {
                let upper = self.u[i][j];
                self.u[i][j] = upper - fj * (gain[i] / alpha_prev);
                gain[i] += gj * upper;
            }

            gain[j] = gj;
        }

        Some(gain.map(|x| x / alpha))
    }

    /// `f = Uᵀ·h`.
    #[expect(
        clippy::indexing_slicing,
        reason = "i < j < N from the loops, and every array is N or N × N"
    )]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    fn decorrelated(&self, h: &[T; N]) -> [T; N] {
        core::array::from_fn(|j| (0..j).fold(h[j], |sum, i| sum + self.u[i][j] * h[i]))
    }

    /// `U` with its unit diagonal and zero lower triangle written out.
    #[expect(
        clippy::indexing_slicing,
        reason = "i, j < N from from_fn, and u is N × N"
    )]
    fn unit_upper(&self) -> [[T; N]; N] {
        core::array::from_fn(|i| {
            core::array::from_fn(|j| match i.cmp(&j) {
                core::cmp::Ordering::Less => self.u[i][j],
                core::cmp::Ordering::Equal => T::one(),
                core::cmp::Ordering::Greater => T::zero(),
            })
        })
    }
}

/// The updated pivot `d·num/α`, where `α = num + part` with `num > 0` and `part ≥ 0`.
///
/// Divides the larger of `num` and `part` by `α` first, so that the ratio is at least `1/2`,
/// as minikalman's Bierman update does: in a fixed-point type, `r/α` alone can fall below
/// the resolution and zero the pivot.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn scale_pivot<T: MatrixDataType>(d: T, num: T, part: T, alpha: T) -> T {
    if num >= part {
        d * (num / alpha)
    } else {
        num * (d / alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dot;

    /// `P` after the covariance-form update `P − P·h·hᵀ·P/(hᵀ·P·h + r)`, for comparison.
    fn covariance_form(p: &[[f64; 3]; 3], h: &[f64; 3], r: f64) -> [[f64; 3]; 3] {
        let ph: [f64; 3] = core::array::from_fn(|i| dot(&p[i], h));
        let alpha = dot(h, &ph) + r;
        core::array::from_fn(|i| core::array::from_fn(|j| p[i][j] - ph[i] * ph[j] / alpha))
    }

    #[test]
    fn matches_the_covariance_form() {
        let mut ud = UdFactors::<f64, 3>::scaled_identity(2.0);
        let mut p = ud.matrix();
        for (h, r) in [
            ([1.0, -2.0, 0.5], 0.1),
            ([0.0, 1.0, 3.0], 1.0),
            ([2.0, 0.0, -1.0], 0.5),
        ] {
            let ph: [f64; 3] = core::array::from_fn(|i| dot(&p[i], &h));
            let alpha = dot(&h, &ph) + r;
            let gain = ud.update(&h, r).unwrap();
            p = covariance_form(&p, &h, r);
            ud.forget(0.9);
            p = p.map(|row| row.map(|x| x / 0.9));

            for (k, expected) in gain.iter().zip(ph.map(|x| x / alpha)) {
                assert!((k - expected).abs() < 1e-12, "gain {gain:?}");
            }
        }

        for (a, b) in ud.matrix().as_flattened().iter().zip(p.as_flattened()) {
            assert!((a - b).abs() < 1e-12, "{:?} vs {p:?}", ud.matrix());
        }
        assert!((ud.trace() - (p[0][0] + p[1][1] + p[2][2])).abs() < 1e-12);
    }

    #[test]
    fn rejects_a_nan_measurement_and_keeps_the_factors() {
        let mut ud = UdFactors::<f64, 2>::scaled_identity(1.0);
        assert!(ud.update(&[f64::NAN, 0.0], 1.0).is_none());
        assert_eq!(ud, UdFactors::scaled_identity(1.0));
    }
}
