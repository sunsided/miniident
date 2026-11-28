//! The recursive prediction-error method.

use minikalman::matrix::MatrixDataType;

/// Recursive prediction-error estimator (Gauss–Newton) of `N` parameters of any predictor
/// `ŷₖ(θ)` with a scalar output.
///
/// The caller runs the predictor with the current estimate and supplies, per sample, the
/// prediction error `eₖ = yₖ − ŷₖ(θ̂)` and the predictor sensitivity `ψₖ = ∂ŷₖ/∂θ`. The
/// update is then the RLS step with `ψ` in place of the regressor:
///
/// ```text
/// P ← P/μ        α = ψᵀ·P·ψ + r        K = P·ψ/α
/// θ ← θ + K·e    P ← P − K·ψᵀ·P
/// ```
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
/// `update` costs `O(N²)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rpem<T, const N: usize> {
    /// The estimate `θ`.
    theta: [T; N],
    /// The covariance approximation `P`; symmetric.
    p: [[T; N]; N],
    /// Forgetting factor `μ`, in `(0, 1]`.
    mu: T,
    /// Variance `r` of the prediction error; positive.
    r: T,
}

impl<T: MatrixDataType, const N: usize> Rpem<T, N> {
    /// Starts at `θ = theta0` with `P = p0·I`, or `None` if `p0` or `r` is not positive or
    /// `mu ∉ (0, 1]`.
    #[must_use]
    pub fn try_new(theta0: [T; N], p0: T, mu: T, r: T) -> Option<Self> {
        let valid = p0 > T::zero() && r > T::zero() && mu > T::zero() && mu <= T::one();
        valid.then(|| Self {
            theta: theta0,
            p: scaled_identity(p0),
            mu,
            r,
        })
    }

    /// The estimate `θ`.
    #[must_use]
    pub fn parameters(&self) -> &[T; N] {
        &self.theta
    }

    /// The covariance approximation `P`.
    #[must_use]
    pub fn covariance(&self) -> &[[T; N]; N] {
        &self.p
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
        let p = self.p.map(|row| row.map(|x| x / self.mu));
        let p_psi = multiply(&p, psi);
        let alpha = dot(psi, &p_psi) + self.r;
        if !is_positive(alpha) {
            return false;
        }

        let gain = p_psi.map(|x| x / alpha);
        let mut candidate = self.theta;
        for (theta, &k) in candidate.iter_mut().zip(&gain) {
            *theta += k * e;
        }

        self.p = p;
        for (row, &k) in self.p.iter_mut().zip(&gain) {
            for (x, &q) in row.iter_mut().zip(&p_psi) {
                *x -= k * q;
            }
        }

        let accepted = admissible(&candidate);
        if accepted {
            self.theta = candidate;
        }

        accepted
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
    fn rejected_steps_keep_theta_but_learn() {
        let mut rpem = Rpem::<f64, 1>::try_new([0.5], 10.0, 1.0, 1.0).unwrap();
        assert!(!rpem.update_within(&[1.0], 10.0, |theta| theta[0] < 1.0));
        assert_eq!(rpem.parameters(), &[0.5]);
        assert!(rpem.covariance()[0][0] < 10.0);
        assert!(!rpem.update(&[f64::NAN], 1.0));
    }
}
