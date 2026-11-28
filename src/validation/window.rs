//! Exponential forgetting weights and the effective number of samples they give.

use minikalman::matrix::MatrixDataType;

/// The weights `wⱼ = μᵏ⁻ʲ` of an exponentially forgetting window, as the sums `Σw` and `Σw²`.
///
/// A weighted mean over the window has the variance of a plain mean over
/// [`effective_samples`](Self::effective_samples) samples, `(Σw)²/Σw²`. This is the `n` of
/// the `χ²` and normal bounds. `Σw` alone overstates it by up to a factor of two.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Window<T> {
    /// Forgetting factor `μ`, in `(0, 1]`.
    mu: T,
    /// `Σw`; saturates at `1/(1 − μ)`.
    sum: T,
    /// `Σw²`; saturates at `1/(1 − μ²)`.
    sum_sq: T,
}

impl<T: MatrixDataType> Window<T> {
    /// Creates an empty window.
    ///
    /// # Panics
    /// If `mu ∉ (0, 1]`.
    pub(super) fn new(mu: T) -> Self {
        assert!(
            mu > T::zero() && mu <= T::one(),
            "forgetting factor must be in (0, 1]"
        );

        Self {
            mu,
            sum: T::zero(),
            sum_sq: T::zero(),
        }
    }

    /// The forgetting factor `μ`.
    pub(super) fn forgetting_factor(&self) -> T {
        self.mu
    }

    /// Forgets the old weights by `μ` and adds one sample of unit weight.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub(super) fn advance(&mut self) {
        self.sum = self.sum * self.mu + T::one();
        self.sum_sq = self.sum_sq * self.mu * self.mu + T::one();
    }

    /// `x·μ`: one step of forgetting for a sum over the window.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub(super) fn decay(&self, x: T) -> T {
        x * self.mu
    }

    /// `Σw`: divides a weighted sum to give a weighted mean.
    pub(super) fn weight(&self) -> T {
        self.sum
    }

    /// Effective number of samples `(Σw)²/Σw²`; `0` for an empty window.
    ///
    /// Computed as `Σw / (Σw²/Σw)`, so that no intermediate grows with `n²`. This matters
    /// for fixed-point types with `μ = 1`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub(super) fn effective_samples(&self) -> T {
        if self.sum == T::zero() {
            return T::zero();
        }

        self.sum / (self.sum_sq / self.sum)
    }

    /// Discards all weights.
    pub(super) fn reset(&mut self) {
        self.sum = T::zero();
        self.sum_sq = T::zero();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_forgetting_counts_samples() {
        let mut w = Window::new(1.0_f64);
        for _ in 0..10 {
            w.advance();
        }
        assert_eq!(w.effective_samples(), 10.0);
    }

    #[test]
    fn forgetting_saturates_at_one_plus_mu_over_one_minus_mu() {
        let mut w = Window::new(0.9_f64);
        for _ in 0..1000 {
            w.advance();
        }
        assert!((w.effective_samples() - 19.0).abs() < 1e-9);
        assert!((w.weight() - 10.0).abs() < 1e-9);
    }

    #[test]
    #[should_panic(expected = "forgetting factor")]
    fn rejects_zero_forgetting() {
        let _ = Window::new(0.0_f64);
    }
}
