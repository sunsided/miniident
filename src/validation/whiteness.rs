//! Whiteness of the innovations over a lag window.

use super::chi_square::quantile_factor;
use super::window::Window;
use super::{CorrelationStatus, ValidationThresholds, is_at_most, push_front, ratio};
use minikalman::matrix::MatrixDataType;

/// Online whiteness test of a scalar innovation over the lags `1..=L`.
///
/// It tracks the exponentially weighted autocovariances `cₗ = Σ eₖ·eₖ₋ₗ` and the
/// autocorrelations `rₗ = cₗ/c₀`. The Box–Pierce statistic `Q = n·Σ rₗ²` is `χ²_L`
/// distributed for white innovations, with `n` the effective samples. A `Q` above the `χ²_L`
/// quantile means that the innovations are correlated. The autocovariances include the mean,
/// so a bias in the innovations also shows as correlation at every lag.
///
/// The `χ²` quantile comes from the Wilson–Hilferty approximation, which is coarse for
/// `L < 3`. Use a window of 5 to 20 lags: long enough to see slow residual dynamics, short
/// against the effective samples. `update` costs `O(L)`, `assess` costs `O(L)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Whiteness<T, const L: usize> {
    /// The forgetting weights.
    window: Window<T>,
    /// The previous `L` innovations; `history[l]` is from `l + 1` samples ago.
    history: [T; L],
    /// `c₀ = Σ eₖ²`.
    power: T,
    /// `cₗ` for `l = 1..=L`, at index `l − 1`.
    autocovariance: [T; L],
    /// The thresholds the verdict applies.
    thresholds: ValidationThresholds<T>,
    /// The lag count `L` in `T`.
    lags: T,
}

/// Snapshot of the whiteness test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhitenessReport<T, const L: usize> {
    /// The verdict.
    pub status: CorrelationStatus,
    /// The Box–Pierce statistic `Q = n·Σ rₗ²`.
    pub statistic: T,
    /// The `χ²_L` quantile that `Q` must not exceed.
    pub bound: T,
    /// The autocorrelations `rₗ` for `l = 1..=L`, at index `l − 1`. For white innovations,
    /// each is within about `±z/√n`.
    pub autocorrelation: [T; L],
    /// Effective samples in the window.
    pub effective_samples: T,
}

impl<T: MatrixDataType, const L: usize> Whiteness<T, L> {
    /// Creates a test with forgetting factor `mu`.
    ///
    /// # Panics
    /// If `mu ∉ (0, 1]`, or if `T` cannot represent `L`.
    pub fn new(mu: T, thresholds: ValidationThresholds<T>) -> Self {
        Self {
            window: Window::new(mu),
            history: [T::zero(); L],
            power: T::zero(),
            autocovariance: [T::zero(); L],
            thresholds,
            lags: T::from_usize(L).expect("lag window must fit in T"),
        }
    }

    /// Adds one innovation. `O(L)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn update(&mut self, e: T) {
        self.window.advance();
        self.power = self.window.decay(self.power) + e * e;
        for (c, &past) in self.autocovariance.iter_mut().zip(&self.history) {
            *c = self.window.decay(*c) + e * past;
        }

        push_front(&mut self.history, e);
    }

    /// Computes the verdict. `O(L)`.
    #[must_use]
    pub fn assess(&self) -> WhitenessReport<T, L> {
        let n = self.window.effective_samples();
        let autocorrelation = self.autocovariance.map(|c| ratio(c, self.power));
        let statistic = box_pierce(n, &autocorrelation);
        let bound = self.bound();

        let status = if n < self.thresholds.min_samples || n <= self.lags {
            CorrelationStatus::Warmup
        } else if is_at_most(statistic, bound) {
            CorrelationStatus::Uncorrelated
        } else {
            CorrelationStatus::Correlated
        };

        WhitenessReport {
            status,
            statistic,
            bound,
            autocorrelation,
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
        self.history = [T::zero(); L];
        self.power = T::zero();
        self.autocovariance = [T::zero(); L];
    }

    /// The `χ²_L` quantile at the threshold's `z`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    fn bound(&self) -> T {
        self.lags * quantile_factor(self.lags, self.thresholds.z)
    }
}

/// The Box–Pierce statistic `n·Σ rₗ²`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn box_pierce<T: MatrixDataType, const L: usize>(n: T, autocorrelation: &[T; L]) -> T {
    n * autocorrelation.iter().map(|&r| r * r).sum::<T>()
}

#[cfg(test)]
mod tests {
    use super::super::test_noise::Gaussian;
    use super::*;

    /// Lag window of the tests.
    const LAGS: usize = 10;

    /// Feeds `steps` samples of `next` into a fresh test and returns its report.
    fn run(mu: f64, steps: usize, mut next: impl FnMut() -> f64) -> WhitenessReport<f64, LAGS> {
        let mut w = Whiteness::<f64, LAGS>::new(mu, ValidationThresholds::default());
        for _ in 0..steps {
            w.update(next());
        }
        w.assess()
    }

    #[test]
    fn warmup_until_min_samples() {
        let mut g = Gaussian::new(1);
        assert_eq!(
            run(1.0, 15, || g.sample()).status,
            CorrelationStatus::Warmup
        );
    }

    #[test]
    fn white_noise_passes() {
        let mut g = Gaussian::new(7);
        let r = run(1.0, 2000, || g.sample());
        assert_eq!(r.status, CorrelationStatus::Uncorrelated);
    }

    #[test]
    fn ar1_is_correlated() {
        let mut g = Gaussian::new(3);
        let mut x = 0.0;
        let r = run(0.99, 2000, || {
            x = 0.5 * x + g.sample();
            x
        });
        assert_eq!(r.status, CorrelationStatus::Correlated);
        assert!(r.autocorrelation[0] > 0.3, "r₁ = {}", r.autocorrelation[0]);
    }

    #[test]
    fn bias_is_correlated() {
        let mut g = Gaussian::new(5);
        let r = run(0.99, 2000, || 1.0 + g.sample());
        assert_eq!(r.status, CorrelationStatus::Correlated);
    }

    #[test]
    fn nan_is_correlated() {
        let mut g = Gaussian::new(9);
        let mut w = Whiteness::<f64, LAGS>::new(1.0, ValidationThresholds::default());
        for step in 0..200 {
            w.update(if step == 100 { f64::NAN } else { g.sample() });
        }
        assert_eq!(w.assess().status, CorrelationStatus::Correlated);
    }

    /// Mean of `Q` and rejection rate over many seeds for white noise. Both must be near
    /// their nominal values, `L` and `1 − Φ(z)`, with and without forgetting.
    fn calibration(mu: f64, steps: usize) -> (f64, f64) {
        let seeds: u32 = 400;
        let reports: std::vec::Vec<_> = (1..=seeds)
            .map(|seed| {
                let mut g = Gaussian::new(u64::from(seed));
                run(mu, steps, || g.sample())
            })
            .collect();
        let q_sum: f64 = reports.iter().map(|r| r.statistic).sum();
        let rejected = reports
            .iter()
            .filter(|r| r.status == CorrelationStatus::Correlated)
            .count();
        let rejected = u32::try_from(rejected).unwrap();

        (
            q_sum / f64::from(seeds),
            f64::from(rejected) / f64::from(seeds),
        )
    }

    /// Asserts mean `Q` within 6 % of `L` and a rejection rate below 1.5 %, three times the
    /// nominal 0.5 % of `z = 2.576`; 400 seeds give a binomial spread of about 0.35 %.
    fn assert_calibrated(mu: f64, steps: usize) {
        let (mean_q, rate) = calibration(mu, steps);
        assert!((mean_q - 10.0).abs() < 0.6, "μ = {mu}: mean Q = {mean_q}");
        assert!(rate < 0.015, "μ = {mu}: rejection rate {rate}");
    }

    #[test]
    fn calibrated_without_forgetting() {
        assert_calibrated(1.0, 1000);
    }

    #[test]
    fn calibrated_with_forgetting() {
        assert_calibrated(0.98, 1000);
        assert_calibrated(0.995, 3000);
    }
}
