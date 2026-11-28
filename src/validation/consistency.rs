//! NIS and NEES consistency against their `χ²` bounds.

use super::chi_square::quantile_factor;
use super::window::Window;
use super::{ValidationThresholds, is_at_most, ratio};
use minikalman::matrix::MatrixDataType;

/// Online consistency test of a normalized squared error: the NIS `yᵀ·S⁻¹·y` of an
/// estimator, or the NEES `x̃ᵀ·P⁻¹·x̃` in a simulation where the true state is known.
///
/// For a consistent estimator, each value is `χ²` distributed with `dof` degrees of freedom:
/// the number of outputs for the NIS, the number of states for the NEES. The weighted mean
/// over `n` effective samples is then close to `χ²_(n·dof) / n`, and the test compares it
/// with the two-sided quantiles of that distribution.
///
/// - A mean above the upper bound means that the estimator is **overconfident**: the actual
///   errors are larger than `S` (or `P`) claims. The usual causes are a measurement or
///   process noise that is set too small, or a model error.
/// - A mean below the lower bound means that the estimator is **underconfident**: the noise
///   is set too large, and the estimator discards information.
///
/// `update` and `assess` cost `O(1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Consistency<T> {
    /// The forgetting weights.
    window: Window<T>,
    /// `Σ w·x` of the statistic.
    sum: T,
    /// Degrees of freedom of one value.
    dof: T,
    /// The thresholds the verdict applies.
    thresholds: ValidationThresholds<T>,
}

/// Consistency verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConsistencyStatus {
    /// Not enough samples yet to judge.
    Warmup,
    /// The mean is within its `χ²` bounds.
    Consistent,
    /// The mean is above the upper bound: the errors are larger than the estimator claims. A
    /// NaN mean also gives this verdict.
    Overconfident,
    /// The mean is below the lower bound: the errors are smaller than the estimator claims.
    Underconfident,
}

/// Snapshot of the consistency test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsistencyReport<T> {
    /// The verdict.
    pub status: ConsistencyStatus,
    /// The weighted mean of the statistic; `dof` for a consistent estimator.
    pub mean: T,
    /// The lower bound of the mean.
    pub lower_bound: T,
    /// The upper bound of the mean.
    pub upper_bound: T,
    /// Effective samples in the window.
    pub effective_samples: T,
}

impl<T: MatrixDataType> Consistency<T> {
    /// Creates a test with forgetting factor `mu` for values with `dof` degrees of freedom.
    ///
    /// # Panics
    /// If `mu ∉ (0, 1]`, if `dof` is zero, or if `T` cannot represent `dof`.
    pub fn new(mu: T, dof: usize, thresholds: ValidationThresholds<T>) -> Self {
        assert!(dof > 0, "degrees of freedom must be positive");

        Self {
            window: Window::new(mu),
            sum: T::zero(),
            dof: T::from_usize(dof).expect("degrees of freedom must fit in T"),
            thresholds,
        }
    }

    /// Adds one value of the statistic, e.g. the NIS of the last correction. `O(1)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn update(&mut self, value: T) {
        self.window.advance();
        self.sum = self.window.decay(self.sum) + value;
    }

    /// Computes the verdict. `O(1)`.
    #[must_use]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn assess(&self) -> ConsistencyReport<T> {
        let n = self.window.effective_samples();
        let mean = ratio(self.sum, self.window.weight());
        let k = n * self.dof;
        let z = self.thresholds.z;
        let lower_bound = self.dof * quantile_factor(k, -z);
        let upper_bound = self.dof * quantile_factor(k, z);

        let status = if n < self.thresholds.min_samples {
            ConsistencyStatus::Warmup
        } else if !is_at_most(mean, upper_bound) {
            ConsistencyStatus::Overconfident
        } else if mean < lower_bound {
            ConsistencyStatus::Underconfident
        } else {
            ConsistencyStatus::Consistent
        };

        ConsistencyReport {
            status,
            mean,
            lower_bound,
            upper_bound,
            effective_samples: n,
        }
    }

    /// The forgetting factor `μ`.
    pub fn forgetting_factor(&self) -> T {
        self.window.forgetting_factor()
    }

    /// The thresholds.
    pub fn thresholds(&self) -> &ValidationThresholds<T> {
        &self.thresholds
    }

    /// Replaces the thresholds, keeping the accumulated statistics.
    pub fn set_thresholds(&mut self, thresholds: ValidationThresholds<T>) {
        self.thresholds = thresholds;
    }

    /// Discards all accumulated statistics.
    pub fn reset(&mut self) {
        self.window.reset();
        self.sum = T::zero();
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_noise::Gaussian;
    use super::*;

    /// Feeds `steps` NIS values of `dof` scaled standard normals into a fresh test.
    fn run(mu: f64, dof: usize, scale: f64, seed: u64) -> ConsistencyReport<f64> {
        let mut g = Gaussian::new(seed);
        let mut c = Consistency::new(mu, dof, ValidationThresholds::default());
        for _ in 0..2000 {
            let nis: f64 = (0..dof).map(|_| (scale * g.sample()).powi(2)).sum();
            c.update(nis);
        }
        c.assess()
    }

    #[test]
    fn consistent_noise_passes() {
        for dof in [1, 3] {
            assert_eq!(
                run(0.99, dof, 1.0, 21).status,
                ConsistencyStatus::Consistent
            );
        }
    }

    #[test]
    fn understated_noise_is_overconfident() {
        assert_eq!(
            run(0.99, 2, 1.5, 23).status,
            ConsistencyStatus::Overconfident
        );
    }

    #[test]
    fn overstated_noise_is_underconfident() {
        assert_eq!(
            run(0.99, 2, 0.6, 25).status,
            ConsistencyStatus::Underconfident
        );
    }

    #[test]
    fn bounds_bracket_dof() {
        // n saturates at 199 for μ = 0.99. The mean of n χ²₁ values is χ²ₙ/n, with the 0.5 %
        // and 99.5 % quantiles 0.7607 and 1.2771 for n = 199 (χ²₁₉₉: 151.37, 254.13).
        let r = run(0.99, 1, 1.0, 21);
        assert!((r.effective_samples - 199.0).abs() < 0.01, "{r:?}");
        assert!((r.lower_bound - 0.7607).abs() < 0.001, "{r:?}");
        assert!((r.upper_bound - 1.2771).abs() < 0.001, "{r:?}");
    }

    #[test]
    fn nan_is_overconfident() {
        let mut c = Consistency::new(1.0, 1, ValidationThresholds::default());
        for _ in 0..100 {
            c.update(f64::NAN);
        }
        assert_eq!(c.assess().status, ConsistencyStatus::Overconfident);
    }

    #[test]
    fn calibrated_with_forgetting() {
        let seeds: u32 = 400;
        let reports: std::vec::Vec<_> = (1..=seeds)
            .map(|s| run(0.98, 1, 1.0, u64::from(s)))
            .collect();

        // The mean of χ²₁ values has the variance 2/n. With Σw as n, n·(mean − 1)²/2
        // averages to about 0.5 instead of 1.
        let scaled_variance = reports
            .iter()
            .map(|r| r.effective_samples * (r.mean - 1.0).powi(2) / 2.0)
            .sum::<f64>()
            / f64::from(seeds);
        assert!(
            (scaled_variance - 1.0).abs() < 0.2,
            "n·(mean − 1)²/2 averages to {scaled_variance}"
        );

        // Two-sided 99 %: 1 % nominal.
        let rejected = reports
            .iter()
            .filter(|r| r.status != ConsistencyStatus::Consistent)
            .count();
        assert!(rejected < 12, "{rejected} of {seeds} rejected");
    }
}
