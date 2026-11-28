//! The recursive prediction-error method.

use super::{effective_forgetting, initial_trace_bound};
use crate::linalg::UdFactors;
use minikalman::matrix::MatrixDataType;

/// Recursive prediction-error estimator (Gauss–Newton) of `N` parameters of any predictor
/// `ŷₖ(θ)` with a scalar output.
///
/// The caller runs the predictor with the current estimate and supplies, per sample, the
/// prediction error `eₖ = yₖ − ŷₖ(θ̂)` and the predictor sensitivity `ψₖ = ∂ŷₖ/∂θ`. The
/// update is then the RLS step with `ψ` in place of the regressor:
///
/// ```text
/// P ← P/μₖ       α = ψᵀ·P·ψ + r        K = P·ψ/α
/// θ ← θ + K·e    P ← P − K·ψᵀ·P
/// ```
///
/// `μₖ` is `μ` slowed down by the windup guard (see the [module docs](super)). `P` is kept
/// as its UD factors `P = U·D·Uᵀ` and updated with Bierman's algorithm, as minikalman's
/// factored RLS does, so it stays symmetric and positive semi-definite whatever the
/// rounding. In the covariance form, rounding turns `P` indefinite over long runs, most of
/// all in f32 and with nearly collinear `ψ`, and then every update is refused.
///
/// For a linear regression, `ψ = φ` and this is RLS. For a model whose predictor depends on
/// its own past predictions, such as an output-error or ARMAX model, `ψ` is propagated
/// alongside the predictor: [`Sensitivity`](crate::sensitivity::Sensitivity) does that from
/// the model's Jacobians, open loop for a simulation predictor, or through the filter gain
/// with [`Sensitivity::correct`](crate::sensitivity::Sensitivity) for a Kalman predictor. The
/// estimate is consistent where RLS on the same model is biased by coloured equation error.
///
/// ## Stability
///
/// The predictor and its sensitivity are recursions in `θ`. An estimate outside the region
/// where they are stable makes both diverge. [`update_within`](Self::update_within) rejects
/// such a step with a caller-supplied test, the usual projection of RPEM.
///
/// ## Covariance
///
/// With `r` the variance of the prediction error, `P` approximates the covariance of the
/// estimate, as the RLS covariance does. Judge it with
/// [`Identifiability::assess_array`](crate::identifiability::Identifiability::assess_array).
/// `update` costs `O(N²)`, [`covariance`](Self::covariance) `O(N³)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rpem<T, const N: usize> {
    /// The estimate `θ`.
    theta: [T; N],
    /// The UD factors of the covariance approximation `P`.
    p: UdFactors<T, N>,
    /// Forgetting factor `μ`, in `(0, 1]`.
    mu: T,
    /// Variance `r` of the prediction error; positive.
    r: T,
    /// Trace bound `c` of the windup guard, or `None` if the guard is off.
    trace_bound: Option<T>,
}

impl<T: MatrixDataType, const N: usize> Rpem<T, N> {
    /// Starts at `θ = theta0` with `P = p0·I`, or `None` if `p0` or `r` is not positive or
    /// `mu ∉ (0, 1]`. The windup guard starts at the trace bound `N·p0`.
    #[must_use]
    pub fn try_new(theta0: [T; N], p0: T, mu: T, r: T) -> Option<Self> {
        let valid = p0 > T::zero() && r > T::zero() && mu > T::zero() && mu <= T::one();
        valid.then(|| Self {
            theta: theta0,
            p: UdFactors::scaled_identity(p0),
            mu,
            r,
            trace_bound: Some(initial_trace_bound::<T, N>(p0)),
        })
    }

    /// The estimate `θ`.
    #[must_use]
    pub fn parameters(&self) -> &[T; N] {
        &self.theta
    }

    /// The covariance approximation `P`, multiplied out from its UD factors. `O(N³)`.
    #[must_use]
    pub fn covariance(&self) -> [[T; N]; N] {
        self.p.matrix()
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

    /// Updates the estimate with the prediction error `e` and the predictor sensitivity
    /// `psi` of the same sample. Skips the update and returns `false` if `α` is not positive
    /// or is NaN. `O(N²)`.
    pub fn update(&mut self, psi: &[T; N], e: T) -> bool {
        self.update_within(psi, e, |_| true)
    }

    /// [`update`](Self::update), but keeps the previous `θ` if `admissible` rejects the new
    /// one, e.g. because it would make the predictor unstable. Returns whether `θ` changed.
    ///
    /// On every step whose `α` is positive, `P` is forgotten and updated, also when
    /// `admissible` rejects the step, because the information in `ψ` is real. A step whose
    /// `α` is not positive or is NaN changes nothing, neither `θ` nor `P`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn update_within(
        &mut self,
        psi: &[T; N],
        e: T,
        admissible: impl FnOnce(&[T; N]) -> bool,
    ) -> bool {
        let mut p = self.p;
        p.forget(effective_forgetting(self.mu, p.trace(), self.trace_bound));
        let Some(gain) = p.update(psi, self.r) else {
            return false;
        };

        let mut candidate = self.theta;
        for (theta, &k) in candidate.iter_mut().zip(&gain) {
            *theta += k * e;
        }

        self.p = p;

        let accepted = admissible(&candidate);
        if accepted {
            self.theta = candidate;
        }

        accepted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dot;

    #[test]
    fn rejects_invalid_settings() {
        assert!(Rpem::<f64, 1>::try_new([0.0], 0.0, 1.0, 1.0).is_none());
        assert!(Rpem::<f64, 1>::try_new([0.0], 1.0, 1.0, 0.0).is_none());
        assert!(Rpem::<f64, 1>::try_new([0.0], 1.0, 1.1, 1.0).is_none());
        assert!(Rpem::<f64, 1>::try_new([0.0], 1.0, 1.0, 1.0).is_some());
    }

    #[test]
    fn linear_regression_is_least_squares() {
        // ψ = φ and e = y − φᵀ·θ̂: the RLS posterior P = (p0⁻¹·I + Σ φ·φᵀ/r)⁻¹.
        let mut rpem = Rpem::<f64, 2>::try_new([0.0; 2], 1.0, 1.0, 1.0).unwrap();
        for phi in [[1.0, 0.0], [0.0, 2.0]] {
            let e = 3.0 * phi[0] - phi[1] - dot(&phi, rpem.parameters());
            assert!(rpem.update(&phi, e));
        }
        let p = rpem.covariance();
        assert!(
            (p[0][0] - 0.5).abs() < 1e-12 && (p[1][1] - 0.2).abs() < 1e-12,
            "{p:?}"
        );
        assert!(p[0][1].abs() < 1e-12);
    }

    #[test]
    fn forgetting_keeps_updating_over_a_long_run() {
        // Without symmetrization, the antisymmetric rounding error grows as μ⁻ᵏ, and P
        // turned indefinite after about 2500 samples.
        let mut rpem = Rpem::<f64, 3>::try_new([0.0; 3], 100.0, 0.99, 0.01).unwrap();
        let mut prbs = [1, 77, 1234].map(|seed| crate::prbs::Prbs::with_seed(11, 1, seed).unwrap());
        for _ in 0..20_000 {
            let psi = prbs.each_mut().map(|p| p.next_level(1.0));
            assert!(rpem.update(&psi, 0.0));
        }

        let p = rpem.covariance();
        assert!(crate::linalg::symmetric_eigen(&p).values[0] > 0.0, "{p:?}");
    }

    #[test]
    fn collinear_sensitivities_stay_positive_in_f32() {
        // In the covariance form, P turned indefinite after about 240 000 such samples, and
        // every later update was refused.
        let mut rpem = Rpem::<f32, 3>::try_new([0.0; 3], 100.0, 1.0, 0.01).unwrap();
        let mut prbs = crate::prbs::Prbs::new(11, 1).unwrap();
        let (mut u1, mut u2) = (0.0, 0.0);
        for _ in 0..300_000 {
            let u = prbs.next_level(1.0);
            let psi = [u, 0.98 * u + 0.02 * u1, 0.97 * u + 0.03 * u2];
            assert!(rpem.update(&psi, 0.0));
            (u2, u1) = (u1, u);
        }

        let p = rpem.covariance();
        assert!(crate::linalg::symmetric_eigen(&p).values[0] > 0.0, "{p:?}");
    }

    #[test]
    fn trace_bound_defaults_to_the_prior_trace_and_can_be_turned_off() {
        let mut estimator = Rpem::<f64, 2>::try_new([0.0; 2], 100.0, 0.99, 0.01).unwrap();
        assert_eq!(estimator.trace_bound(), Some(200.0));
        estimator.set_trace_bound(None);
        assert_eq!(estimator.trace_bound(), None);
    }

    #[test]
    fn windup_guard_bounds_the_trace() {
        let mut rpem = Rpem::<f32, 2>::try_new([0.0; 2], 100.0, 0.99, 0.01).unwrap();
        // Only the first direction is excited, for longer than an unguarded f32 P survives.
        for _ in 0..20_000 {
            assert!(rpem.update(&[1.0, 0.0], 0.0));
        }

        let p = rpem.covariance();
        assert!(p.as_flattened().iter().all(|x| x.is_finite()), "{p:?}");
        assert!(crate::linalg::trace(&p) <= 200.0, "{p:?}");
    }

    #[test]
    fn rejected_steps_keep_theta_but_learn() {
        let mut rpem = Rpem::<f64, 1>::try_new([0.5], 10.0, 1.0, 1.0).unwrap();
        assert!(!rpem.update_within(&[1.0], 10.0, |theta| theta[0] < 1.0));
        assert_eq!(rpem.parameters(), &[0.5]);
        assert!(rpem.covariance()[0][0] < 10.0);
        assert!(!rpem.update(&[f64::NAN], 1.0));
    }
}
