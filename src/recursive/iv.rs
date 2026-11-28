//! Recursive instrumental variables.

use minikalman::matrix::MatrixDataType;

/// Recursive instrumental-variable estimator of `N` parameters in `yₖ = φₖᵀ·θ + vₖ`.
///
/// With a forgetting factor `μ` and an instrument `ζₖ`, each update is
///
/// ```text
/// eₖ = yₖ − φₖᵀ·θ          Kₖ = P·ζₖ / (μ + φₖᵀ·P·ζₖ)
/// θ ← θ + Kₖ·eₖ           P ← (P − Kₖ·φₖᵀ·P) / μ
/// ```
///
/// With `ζ = φ`, this is recursive least squares. The estimate is consistent if the
/// instrument correlates with `φ`, so that `E[ζ·φᵀ]` is regular, and does not correlate with
/// the noise `vₖ`. For a model with past outputs in `φ` and coloured noise, two common
/// choices are:
///
/// - **delayed inputs**: `ζ = [uₖ₋ₙ₋₁, …, uₖ₋₁]` in place of the output entries, for an
///   input that is independent of the noise (open loop);
/// - **an auxiliary model**: the output entries of `ζ` taken from the noise-free simulation
///   `x̂ₖ = φ̂ₖᵀ·θ̂` of the current estimate, which is closer to `φ` and so gives a smaller
///   variance.
///
/// ## The matrix `P`
///
/// `P` is the inverse of `Σ μᵏ·ζ·φᵀ`, which is not symmetric, and it is not the covariance
/// of the estimate. Do not judge it with
/// [`Identifiability`](crate::identifiability::Identifiability); judge the excitation of
/// the instrument with [`ExcitationMonitor`](crate::excitation::ExcitationMonitor) instead.
///
/// `update` costs `O(N²)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecursiveIv<T, const N: usize> {
    /// The estimate `θ`.
    theta: [T; N],
    /// `(Σ μᵏ·ζ·φᵀ)⁻¹`, initially `p0·I`; not symmetric.
    p: [[T; N]; N],
    /// Forgetting factor `μ`, in `(0, 1]`.
    mu: T,
}

impl<T: MatrixDataType, const N: usize> RecursiveIv<T, N> {
    /// Starts at `θ = theta0` with `P = p0·I`, or `None` if `p0` is not positive or
    /// `mu ∉ (0, 1]`. A large `p0` (e.g. `100`) lets the data dominate quickly.
    #[must_use]
    pub fn try_new(theta0: [T; N], p0: T, mu: T) -> Option<Self> {
        let valid = p0 > T::zero() && mu > T::zero() && mu <= T::one();
        valid.then(|| Self {
            theta: theta0,
            p: scaled_identity(p0),
            mu,
        })
    }

    /// The estimate `θ`.
    #[must_use]
    pub fn parameters(&self) -> &[T; N] {
        &self.theta
    }

    /// The model output `φᵀ·θ` for the regressor `phi`.
    #[must_use]
    pub fn predict(&self, phi: &[T; N]) -> T {
        dot(phi, &self.theta)
    }

    /// The forgetting factor `μ`.
    #[must_use]
    pub fn forgetting_factor(&self) -> T {
        self.mu
    }

    /// Restarts at `θ = theta0` with `P = p0·I`. A `p0` that is not positive is ignored and
    /// keeps the previous `P`.
    pub fn reset(&mut self, theta0: [T; N], p0: T) {
        self.theta = theta0;
        if p0 > T::zero() {
            self.p = scaled_identity(p0);
        }
    }

    /// Updates the estimate with the sample `y = φᵀ·θ + v` and the instrument `zeta`, and
    /// returns the innovation `e = y − φᵀ·θ` before the update.
    ///
    /// Skips the update and returns `None` if the denominator `μ + φᵀ·P·ζ` is not positive
    /// or is NaN: the instrument is then (locally) uncorrelated with the regressor, or `P`
    /// has diverged. `O(N²)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn update(&mut self, phi: &[T; N], zeta: &[T; N], y: T) -> Option<T> {
        let p_zeta = multiply(&self.p, zeta);
        let denominator = self.mu + dot(phi, &p_zeta);
        if !is_positive(denominator) {
            return None;
        }

        let e = y - self.predict(phi);
        let gain = p_zeta.map(|x| x / denominator);
        for (theta, &k) in self.theta.iter_mut().zip(&gain) {
            *theta += k * e;
        }

        let phi_p = multiply_left(phi, &self.p);
        for (row, &k) in self.p.iter_mut().zip(&gain) {
            for (x, &q) in row.iter_mut().zip(&phi_p) {
                *x = (*x - k * q) / self.mu;
            }
        }

        Some(e)
    }
}

/// `c·I`.
fn scaled_identity<T: MatrixDataType, const N: usize>(c: T) -> [[T; N]; N] {
    let mut m = [[T::zero(); N]; N];
    for (i, row) in m.iter_mut().enumerate() {
        if let Some(x) = row.get_mut(i) {
            *x = c;
        }
    }

    m
}

/// `M·v`.
fn multiply<T: MatrixDataType, const N: usize>(m: &[[T; N]; N], v: &[T; N]) -> [T; N] {
    m.map(|row| dot(&row, v))
}

/// `vᵀ·M`, as a row.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn multiply_left<T: MatrixDataType, const N: usize>(v: &[T; N], m: &[[T; N]; N]) -> [T; N] {
    let mut out = [T::zero(); N];
    for (&vi, row) in v.iter().zip(m) {
        for (o, &x) in out.iter_mut().zip(row) {
            *o += vi * x;
        }
    }

    out
}

/// `aᵀ·b`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn dot<T: MatrixDataType, const N: usize>(a: &[T; N], b: &[T; N]) -> T {
    a.iter().zip(b).fold(T::zero(), |sum, (&x, &y)| sum + x * y)
}

/// `x > 0`, and `false` for NaN.
fn is_positive<T: MatrixDataType>(x: T) -> bool {
    matches!(
        x.partial_cmp(&T::zero()),
        Some(core::cmp::Ordering::Greater)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_settings() {
        assert!(RecursiveIv::<f64, 2>::try_new([0.0; 2], 0.0, 1.0).is_none());
        assert!(RecursiveIv::<f64, 2>::try_new([0.0; 2], 1.0, 0.0).is_none());
        assert!(RecursiveIv::<f64, 2>::try_new([0.0; 2], 1.0, 1.1).is_none());
        assert!(RecursiveIv::<f64, 2>::try_new([0.0; 2], f64::NAN, 1.0).is_none());
    }

    #[test]
    fn instrument_equal_to_regressor_is_least_squares() {
        // Noise-free y = 2·φ₀ − φ₁: both converge to the truth, and IV with ζ = φ follows
        // the RLS recursion with P = (p0⁻¹·I + Σ φ·φᵀ)⁻¹.
        let mut iv = RecursiveIv::<f64, 2>::try_new([0.0; 2], 1000.0, 1.0).unwrap();
        for phi in [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0], [0.5, 3.0]] {
            let y = 2.0 * phi[0] - phi[1];
            assert!(iv.update(&phi, &phi, y).is_some());
        }
        let theta = iv.parameters();
        assert!(
            (theta[0] - 2.0).abs() < 1e-2 && (theta[1] + 1.0).abs() < 1e-2,
            "{theta:?}"
        );
    }

    #[test]
    fn uncorrelated_instrument_is_skipped() {
        let mut iv = RecursiveIv::try_new([0.0; 2], 1.0, 1.0).unwrap();
        // φᵀ·P·ζ = −1 makes the denominator 0.
        assert_eq!(iv.update(&[1.0, 0.0], &[-1.0, 0.0], 1.0), None);
        assert_eq!(iv.parameters(), &[0.0, 0.0]);
        assert_eq!(iv.update(&[f64::NAN, 0.0], &[1.0, 0.0], 1.0), None);
    }

    #[test]
    fn reset_restores_the_start() {
        let mut iv = RecursiveIv::try_new([0.0; 2], 10.0, 0.99).unwrap();
        let _ = iv.update(&[1.0, 2.0], &[1.0, 2.0], 3.0);
        iv.reset([0.0; 2], 10.0);
        assert_eq!(iv, RecursiveIv::try_new([0.0; 2], 10.0, 0.99).unwrap());
        assert_eq!(iv.forgetting_factor(), 0.99);
    }
}
