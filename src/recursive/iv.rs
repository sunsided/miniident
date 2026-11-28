//! Recursive instrumental variables.

use super::{effective_forgetting, initial_trace_bound};
use crate::linalg::{dot, is_nan, multiply, scaled_identity, trace};
use minikalman::matrix::MatrixDataType;

/// Recursive instrumental-variable estimator of `N` parameters in `yₖ = φₖᵀ·θ + vₖ`.
///
/// With a forgetting factor `μ` and an instrument `ζₖ`, each update is
///
/// ```text
/// eₖ = yₖ − φₖᵀ·θ          Kₖ = P·ζₖ / (μₖ + φₖᵀ·P·ζₖ)
/// θ ← θ + Kₖ·eₖ           P ← (P − Kₖ·φₖᵀ·P) / μₖ
/// ```
///
/// `μₖ` is `μ` slowed down by the windup guard (see the [module docs](super)).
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
    /// Trace bound `c` of the windup guard, or `None` if the guard is off.
    trace_bound: Option<T>,
}

impl<T: MatrixDataType, const N: usize> RecursiveIv<T, N> {
    /// Starts at `θ = theta0` with `P = p0·I`, or `None` if `p0` is not positive or
    /// `mu ∉ (0, 1]`. A large `p0` (e.g. `100`) lets the data dominate quickly. The windup
    /// guard starts at the trace bound `N·p0`.
    #[must_use]
    pub fn try_new(theta0: [T; N], p0: T, mu: T) -> Option<Self> {
        let valid = p0 > T::zero() && mu > T::zero() && mu <= T::one();
        valid.then(|| Self {
            theta: theta0,
            p: scaled_identity(p0),
            mu,
            trace_bound: Some(initial_trace_bound::<T, N>(p0)),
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

    /// The trace bound `c` of the windup guard, or `None` if the guard is off.
    #[must_use]
    pub fn trace_bound(&self) -> Option<T> {
        self.trace_bound
    }

    /// Sets the trace bound `c` of the windup guard, or turns the guard off with `None`.
    ///
    /// Forgetting slows down as `tr(P)` approaches `c` and stops at `c`.
    pub fn set_trace_bound(&mut self, bound: Option<T>) {
        self.trace_bound = bound;
    }

    /// Restarts at `θ = theta0` with `P = p0·I`, keeping the trace bound. A `p0` that is not
    /// positive is ignored and keeps the previous `P`.
    pub fn reset(&mut self, theta0: [T; N], p0: T) {
        self.theta = theta0;
        if p0 > T::zero() {
            self.p = scaled_identity(p0);
        }
    }

    /// Updates the estimate with the sample `y = φᵀ·θ + v` and the instrument `zeta`, and
    /// returns the innovation `e = y − φᵀ·θ` before the update.
    ///
    /// Skips the update and returns `None` if the denominator `μₖ + φᵀ·P·ζ` is zero or NaN:
    /// the instrument is then (locally) uncorrelated with the regressor, or `P` has
    /// diverged. A negative denominator is valid: `P` is not symmetric, and an instrument
    /// that correlates negatively with the regressor, e.g. the delayed input of a plant with
    /// negative gain, makes it negative. `O(N²)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn update(&mut self, phi: &[T; N], zeta: &[T; N], y: T) -> Option<T> {
        let mu = effective_forgetting(self.mu, trace(&self.p), self.trace_bound);
        let p_zeta = multiply(&self.p, zeta);
        let denominator = mu + dot(phi, &p_zeta);
        if denominator == T::zero() || is_nan(denominator) {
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
                *x = (*x - k * q) / mu;
            }
        }

        Some(e)
    }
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

    /// Runs `yₖ = 0.8·yₖ₋₁ + b·uₖ₋₁` without noise under PRBS input, with the delayed-input
    /// instrument `ζ = [uₖ₋₂, uₖ₋₁]`, and returns the estimate and the number of skipped
    /// updates.
    fn delayed_input_run(b: f64, mu: f64, samples: usize) -> ([f64; 2], usize) {
        let mut iv = RecursiveIv::try_new([0.0; 2], 100.0, mu).unwrap();
        let mut prbs = crate::prbs::Prbs::new(9, 1).unwrap();
        let (mut y1, mut u1, mut u2) = (0.0, 0.0, 0.0);
        let mut skipped = 0usize;
        for _ in 0..samples {
            let y = 0.8 * y1 + b * u1;
            if iv.update(&[y1, u1], &[u2, u1], y).is_none() {
                skipped = skipped.saturating_add(1);
            }

            (u2, u1, y1) = (u1, prbs.next_level(1.0), y);
        }

        (*iv.parameters(), skipped)
    }

    #[test]
    fn negatively_correlated_instrument_is_used() {
        // b < 0 makes E[uₖ₋₂·yₖ₋₁] negative, and with it the denominator of some updates.
        let (theta, skipped) = delayed_input_run(-0.5, 1.0, 2000);
        assert_eq!(skipped, 0);
        assert!(
            (theta[0] - 0.8).abs() < 1e-3 && (theta[1] + 0.5).abs() < 1e-3,
            "{theta:?}"
        );
    }

    #[test]
    fn forgetting_converges_over_a_long_run() {
        let (theta, skipped) = delayed_input_run(0.5, 0.99, 20_000);
        assert_eq!(skipped, 0);
        assert!(
            (theta[0] - 0.8).abs() < 1e-6 && (theta[1] - 0.5).abs() < 1e-6,
            "{theta:?}"
        );
    }

    #[test]
    fn trace_bound_defaults_to_the_prior_trace_and_can_be_turned_off() {
        let mut estimator = RecursiveIv::<f64, 2>::try_new([0.0; 2], 100.0, 0.99).unwrap();
        assert_eq!(estimator.trace_bound(), Some(200.0));
        estimator.set_trace_bound(None);
        assert_eq!(estimator.trace_bound(), None);
    }

    #[test]
    fn windup_guard_bounds_the_trace() {
        let mut iv = RecursiveIv::<f32, 2>::try_new([0.0; 2], 100.0, 0.99).unwrap();
        // Only the first direction is excited, for longer than an unguarded f32 P survives.
        for _ in 0..20_000 {
            assert!(iv.update(&[1.0, 0.0], &[1.0, 0.0], 0.5).is_some());
        }

        assert!(iv.p.as_flattened().iter().all(|x| x.is_finite()));
        assert!(crate::linalg::trace(&iv.p) <= 200.0, "{:?}", iv.p);
        assert!((iv.parameters()[0] - 0.5).abs() < 1e-3);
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
