//! Cross-correlation between the input and the innovations over a lag window.

use super::window::Window;
use super::{CorrelationStatus, ValidationThresholds, is_at_most, push_front, ratio};
use crate::linalg::{abs, is_nan, sqrt_clamped};
use minikalman::matrix::MatrixDataType;

/// Online test for correlation between a scalar input and the innovations over the lags
/// `0..L`.
///
/// For a correct model, the innovation `eₖ` carries no information about the inputs
/// `uₖ, uₖ₋₁, …`, so the normalized cross-correlations
/// `rₗ = Σ uₖ₋ₗ·eₖ / √(Σ u² · Σ e²)` are within about `±z/√n` at every lag `l`. A larger
/// value at lag `l` means that the model misses how the input `l` samples ago acts on the
/// output: a missing pole, a dead time that is too short, or a missing input.
///
/// The test checks each lag on its own and does not sum them. With a coloured input such as
/// a slow PRBS, the `rₗ` of neighbouring lags are correlated, and a sum over the lags would
/// not be `χ²` distributed. The band `±z/√n` holds for any input as long as the innovations
/// are white. Only lags `l ≥ 0` are tested: a correlation of the innovations with *future*
/// inputs comes from feedback, not from a model error.
///
/// Use one test per input. `update` and `assess` cost `O(L)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossCorrelation<T, const L: usize> {
    /// The forgetting weights.
    window: Window<T>,
    /// The current and previous inputs; `inputs[l]` is from `l` samples ago.
    inputs: [T; L],
    /// `Σ uₖ²`.
    input_power: T,
    /// `Σ eₖ²`.
    residual_power: T,
    /// `Σ uₖ₋ₗ·eₖ` for `l = 0..L`.
    cross: [T; L],
    /// The thresholds the verdict applies.
    thresholds: ValidationThresholds<T>,
}

/// Snapshot of the cross-correlation test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossCorrelationReport<T, const L: usize> {
    /// The verdict.
    pub status: CorrelationStatus,
    /// The normalized cross-correlations `rₗ` for `l = 0..L`.
    pub correlation: [T; L],
    /// The lag with the largest `|rₗ|`, or `None` for `L = 0`. A NaN correlation counts as
    /// the largest.
    pub peak_lag: Option<usize>,
    /// The band `z/√n` that every `|rₗ|` must stay within.
    pub bound: T,
    /// Effective samples in the window.
    pub effective_samples: T,
}

impl<T: MatrixDataType, const L: usize> CrossCorrelation<T, L> {
    /// Creates a test with forgetting factor `mu`.
    ///
    /// # Panics
    /// If `mu ∉ (0, 1]`.
    pub fn new(mu: T, thresholds: ValidationThresholds<T>) -> Self {
        Self {
            window: Window::new(mu),
            inputs: [T::zero(); L],
            input_power: T::zero(),
            residual_power: T::zero(),
            cross: [T::zero(); L],
            thresholds,
        }
    }

    /// Adds the input `u` of the current sample and the innovation `e` it produced. `O(L)`.
    ///
    /// For an RLS model with the input in the regressor, `u` is the input entry of the same
    /// `φ` that the update used.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn update(&mut self, u: T, e: T) {
        push_front(&mut self.inputs, u);
        self.window.advance();
        self.input_power = self.window.decay(self.input_power) + u * u;
        self.residual_power = self.window.decay(self.residual_power) + e * e;
        for (c, &past) in self.cross.iter_mut().zip(&self.inputs) {
            *c = self.window.decay(*c) + past * e;
        }
    }

    /// Computes the verdict. `O(L)`.
    #[must_use]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn assess(&self) -> CrossCorrelationReport<T, L> {
        let n = self.window.effective_samples();
        // √a·√b instead of √(a·b): the product grows with n² and overflows fixed point.
        let scale = sqrt_clamped(self.input_power) * sqrt_clamped(self.residual_power);
        let correlation = self.cross.map(|c| ratio(c, scale));
        let bound = ratio(self.thresholds.z, sqrt_clamped(n));

        let status = if n < self.thresholds.min_samples {
            CorrelationStatus::Warmup
        } else if correlation.iter().all(|&r| is_at_most(abs(r), bound)) {
            CorrelationStatus::Uncorrelated
        } else {
            CorrelationStatus::Correlated
        };

        CrossCorrelationReport {
            status,
            correlation,
            peak_lag: peak_lag(&correlation),
            bound,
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
        self.inputs = [T::zero(); L];
        self.input_power = T::zero();
        self.residual_power = T::zero();
        self.cross = [T::zero(); L];
    }
}

/// The index of the largest `|rₗ|`; a NaN wins over every number.
fn peak_lag<T: MatrixDataType, const L: usize>(correlation: &[T; L]) -> Option<usize> {
    let mut peak: Option<(usize, T)> = None;
    for (lag, &r) in correlation.iter().enumerate() {
        let magnitude = abs(r);
        let larger = match peak {
            None => true,
            Some((_, best)) => !is_nan(best) && (is_nan(magnitude) || magnitude > best),
        };
        if larger {
            peak = Some((lag, magnitude));
        }
    }

    peak.map(|(lag, _)| lag)
}

#[cfg(test)]
mod tests {
    use super::super::test_noise::Gaussian;
    use super::*;

    /// Lag window of the tests.
    const LAGS: usize = 5;

    #[test]
    fn independent_input_passes() {
        let mut g = Gaussian::new(11);
        let mut x = CrossCorrelation::<f64, LAGS>::new(1.0, ValidationThresholds::default());
        let mut u = 0.0;
        for _ in 0..2000 {
            // A coloured input: neighbouring lags are correlated, the band still holds.
            u = 0.9 * u + g.sample();
            x.update(u, g.sample());
        }
        assert_eq!(x.assess().status, CorrelationStatus::Uncorrelated);
    }

    #[test]
    fn missed_input_lag_is_found() {
        let mut g = Gaussian::new(13);
        let mut x = CrossCorrelation::<f64, LAGS>::new(0.99, ValidationThresholds::default());
        let mut inputs = [0.0; LAGS];
        for _ in 0..2000 {
            push_front(&mut inputs, g.sample());
            // The residual still contains the input from two samples ago.
            x.update(inputs[0], 0.5 * inputs[2] + g.sample());
        }
        let r = x.assess();
        assert_eq!(r.status, CorrelationStatus::Correlated);
        assert_eq!(r.peak_lag, Some(2));
    }

    /// The report after 1000 samples of a coloured input and independent white innovations.
    fn independent_run(mu: f64, seed: u32) -> CrossCorrelationReport<f64, LAGS> {
        let mut g = Gaussian::new(u64::from(seed));
        let mut x = CrossCorrelation::<f64, LAGS>::new(mu, ValidationThresholds::default());
        let mut u = 0.0;
        for _ in 0..1000 {
            u = 0.9 * u + g.sample();
            x.update(u, g.sample());
        }
        x.assess()
    }

    #[test]
    fn calibrated_with_forgetting() {
        let seeds: u32 = 400;
        let reports: std::vec::Vec<_> = (1..=seeds).map(|s| independent_run(0.98, s)).collect();

        // n·r₀² averages to 1 if n is the right sample count. With Σw as n, it is about 0.5.
        let scaled_variance = reports
            .iter()
            .map(|r| r.effective_samples * r.correlation[0] * r.correlation[0])
            .sum::<f64>()
            / f64::from(seeds);
        assert!(
            (scaled_variance - 1.0).abs() < 0.2,
            "n·r₀² averages to {scaled_variance}"
        );

        // 1 % per lag, two-sided: at most L·1 % = 5 % over the window.
        let rejected = reports
            .iter()
            .filter(|r| r.status == CorrelationStatus::Correlated)
            .count();
        assert!(rejected < 24, "{rejected} of {seeds} rejected");
    }

    #[test]
    fn peak_lag_prefers_nan() {
        assert_eq!(peak_lag(&[0.1, -0.5, 0.2]), Some(1));
        assert_eq!(peak_lag(&[0.1, f64::NAN, 0.9]), Some(1));
        assert_eq!(peak_lag::<f64, 0>(&[]), None);
    }
}
