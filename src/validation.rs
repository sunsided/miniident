//! Model validation on the innovations: is the *model* right?
//!
//! An estimator can be identified and still wrong. A misspecified model gives a tight
//! covariance around the wrong `θ`. The innovations that minikalman already computes show
//! this: for a correct model with a consistent noise model, they are white, they carry no
//! information about past inputs, and their normalized squares follow a `χ²` distribution.
//!
//! - [`Whiteness`] tests the autocorrelation of the innovations over `L` lags with a
//!   Box–Pierce statistic. Correlated innovations mean that the model leaves predictable
//!   structure in the data: missing dynamics, a wrong noise model or a bias.
//! - [`CrossCorrelation`] tests the correlation between past inputs and the innovations over
//!   `L` lags. Correlation means unmodelled input dynamics: a missing pole, a dead time that is
//!   too short, or an input gain that the model structure cannot express. With a white
//!   input such as a fast PRBS, a missing input term is white too, so only this test finds
//!   it.
//! - [`Consistency`] tests the windowed average of the NIS (or of the NEES, in a simulation
//!   where the true state is known) against its `χ²` bounds. Too large means that the filter
//!   is overconfident; too small means that it is underconfident.
//!
//! ```mermaid
//! flowchart LR
//!   est["minikalman estimator"] -- "innovation e" --> white["Whiteness"]
//!   est -- "innovation e" --> cross["CrossCorrelation"]
//!   input["input u"] --> cross
//!   est -- "NIS" --> cons["Consistency"]
//! ```
//!
//! ## Which innovation
//!
//! The correlation tests are scale invariant, so any scalar innovation works. The innovation
//! of a recursive least-squares estimator is `e = y − φᵀ·θ̂`, from
//! [`predict`](minikalman::rls::RecursiveLeastSquares::predict) *before* the update. Its
//! variance changes while `P` converges, so prefer the normalized innovation
//! `e/√α` from [`normalized_innovation`]. For a filter with `M` outputs, use one monitor per
//! component of the innovation vector, or of the whitened innovation `S^(-1/2)·y`.
//!
//! The statistics forget with a factor `μ` like the estimator, so they judge a recent window.
//! The [effective number of samples](ValidationThresholds::min_samples) is `(Σw)²/Σw²` for
//! the weights `w = μᵏ`. It saturates at `(1 + μ)/(1 − μ)`.
//!
//! ## Example
//!
//! The order of the calls matters: compute the innovation before the update, read the NIS
//! after it, and skip a sample that the estimator did not process.
//!
//! ```
//! use miniident::prelude::*;
//! use minikalman::prelude::*;
//! use minikalman::rls::EstimatorStorage;
//!
//! let mut storage = EstimatorStorage::<2, f64>::new(0.0);
//! let mut rls = storage.build(10.0);
//! rls.set_forgetting_factor(0.99);
//! rls.set_measurement_variance(0.01);
//!
//! let th = ValidationThresholds::default();
//! let mut whiteness = Whiteness::<f64, 10>::new(0.99, th);
//! let mut cross = CrossCorrelation::<f64, 5>::new(0.99, th);
//! let mut nis = Consistency::new(0.99, 1, th);
//!
//! let mut prbs = Prbs::new(7, 1).unwrap();
//! let (mut y, mut u, mut noise) = (0.0, 0.0, 0.0f64);
//! for _ in 0..500 {
//!     let phi = [y, u];
//!     noise = (noise * 7.31 + 0.17).fract(); // stand-in for measurement noise
//!     y = 0.9 * y + 0.5 * u + 0.1 * (noise - 0.5);
//!
//!     let e = y - rls.predict(&phi);
//!     if rls.update(&phi, y) != CorrectionStatus::NotPositiveDefinite {
//!         let e_n = normalized_innovation(e, rls.nis());
//!         whiteness.update(e_n);
//!         cross.update(phi[1], e_n);
//!         nis.update(rls.nis());
//!     }
//!
//!     u = prbs.next_level(1.0);
//! }
//!
//! assert_ne!(whiteness.assess().status, CorrelationStatus::Warmup);
//! ```
//!
//! Gated samples ([`CorrectionStatus::Gated`](minikalman::prelude::CorrectionStatus::Gated))
//! are still innovations of the model, and the example counts them. A model that produces
//! many outliers is not consistent, and the tests show it. Skip them if the gate rejects
//! sensor faults that are not the model's concern.

mod chi_square;
mod consistency;
mod cross_correlation;
mod whiteness;
mod window;

#[cfg(test)]
mod test_noise;

pub use consistency::{Consistency, ConsistencyReport, ConsistencyStatus};
pub use cross_correlation::{CrossCorrelation, CrossCorrelationReport};
pub use whiteness::{Whiteness, WhitenessReport};

use crate::linalg::sqrt_clamped;
use minikalman::matrix::MatrixDataType;

/// Thresholds for the validation verdicts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValidationThresholds<T> {
    /// Standard-normal quantile `z` of each test.
    ///
    /// [`Whiteness`] compares its statistic with the `χ²` quantile at the one-sided level
    /// that `z` gives. [`CrossCorrelation`] compares the correlation at *each* lag with
    /// `±z/√n`. [`Consistency`] uses `z` for both bounds. The default `2.576` is the
    /// two-sided 99 % level. With `L` lags, the cross-correlation test checks `L` values,
    /// so its false-alarm rate is up to `L` times the rate of one lag.
    pub z: T,
    /// Effective samples required before any verdict other than `Warmup`. [`Whiteness`]
    /// also waits until the effective samples exceed its lag window `L`.
    ///
    /// With forgetting, the effective samples saturate at `(1 + μ)/(1 − μ)`: 19 for
    /// `μ = 0.9`, 39 for `μ = 0.95`, 199 for `μ = 0.99`. A value above that limit keeps the
    /// verdict at `Warmup` forever. The default `20` needs `μ ≥ 0.905`.
    pub min_samples: T,
}

impl<T: MatrixDataType> Default for ValidationThresholds<T> {
    fn default() -> Self {
        Self {
            z: T::from_f64(2.576).expect("representable"),
            min_samples: T::from_f64(20.0).expect("representable"),
        }
    }
}

/// Verdict of a correlation test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorrelationStatus {
    /// Not enough samples yet to judge.
    Warmup,
    /// No significant correlation: the test finds no fault in the model.
    Uncorrelated,
    /// Significant correlation: the model leaves structure in the innovations. A NaN
    /// statistic also gives this verdict.
    Correlated,
}

/// The normalized innovation `e/√α` of a scalar update, from the raw innovation `e` and the
/// NIS `e²/α` the estimator reports.
///
/// [`RecursiveLeastSquares`](minikalman::rls::RecursiveLeastSquares) reports the NIS but not
/// the signed innovation. `e = y − φᵀ·θ̂` from
/// [`predict`](minikalman::rls::RecursiveLeastSquares::predict) before the update gives the
/// sign. The result has unit variance for a consistent estimator, also while `P` converges.
#[must_use]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "negation of a non-negative square root cannot overflow"
)]
pub fn normalized_innovation<T: MatrixDataType>(e: T, nis: T) -> T {
    let magnitude = sqrt_clamped(nis);
    if e < T::zero() { -magnitude } else { magnitude }
}

/// `value ≤ bound`, and `false` for NaN, so that a NaN statistic fails the test.
fn is_at_most<T: MatrixDataType>(value: T, bound: T) -> bool {
    matches!(
        value.partial_cmp(&bound),
        Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
    )
}

/// `numerator / denominator`, or zero if the denominator is zero. A NaN stays NaN.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn ratio<T: MatrixDataType>(numerator: T, denominator: T) -> T {
    if denominator == T::zero() {
        T::zero()
    } else {
        numerator / denominator
    }
}

/// Moves every value one place back and puts `x` first, so that `history[l]` is the value
/// from `l` samples ago. The oldest value drops out. `O(L)`.
fn push_front<T: Copy, const L: usize>(history: &mut [T; L], x: T) {
    if history.is_empty() {
        return;
    }

    history.rotate_right(1);
    if let Some(first) = history.first_mut() {
        *first = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_innovation_keeps_sign_of_e() {
        assert_eq!(normalized_innovation(-2.0, 4.0), -2.0);
        assert_eq!(normalized_innovation(3.0, 9.0), 3.0);
        assert_eq!(normalized_innovation(0.0, 0.0), 0.0);
    }

    #[test]
    fn push_front_shifts_history() {
        let mut h = [1, 2, 3];
        push_front(&mut h, 0);
        assert_eq!(h, [0, 1, 2]);

        let mut empty: [i32; 0] = [];
        push_front(&mut empty, 0);
    }

    #[test]
    #[cfg(feature = "fixed")]
    fn fixed_point_verdicts() {
        use minikalman::prelude::I16F16;
        let f = I16F16::from_num;
        let th = ValidationThresholds::default();
        let mut white = Whiteness::<I16F16, 5>::new(f(0.98), th);
        let mut alternating = Whiteness::<I16F16, 5>::new(f(0.98), th);
        let mut nis = Consistency::new(f(0.98), 1, th);
        let mut g = test_noise::Gaussian::new(17);
        let mut sign = 1.0;
        for _ in 0..1000 {
            let e = g.sample();
            white.update(f(e));
            alternating.update(f(sign + 0.3 * e));
            nis.update(f(e * e));
            sign = -sign;
        }

        assert_eq!(white.assess().status, CorrelationStatus::Uncorrelated);
        assert_eq!(alternating.assess().status, CorrelationStatus::Correlated);
        assert_eq!(nis.assess().status, ConsistencyStatus::Consistent);
    }

    #[test]
    fn reset_restores_a_fresh_monitor() {
        let th = ValidationThresholds::default();
        let mut w = Whiteness::<f64, 3>::new(0.9, th);
        let mut x = CrossCorrelation::<f64, 3>::new(0.9, th);
        let mut c = Consistency::new(0.9, 2, th);
        for k in [1.0, -2.0, 0.5, 3.0] {
            w.update(k);
            x.update(k, -k);
            c.update(k * k);
        }

        w.reset();
        x.reset();
        c.reset();
        assert_eq!(w, Whiteness::new(0.9, th));
        assert_eq!(x, CrossCorrelation::new(0.9, th));
        assert_eq!(c, Consistency::new(0.9, 2, th));
    }

    #[test]
    fn thresholds_and_forgetting_round_trip() {
        let th = ValidationThresholds::default();
        let strict = ValidationThresholds {
            z: 3.0,
            min_samples: 5.0,
        };
        let mut w = Whiteness::<f64, 3>::new(0.95, th);
        let mut x = CrossCorrelation::<f64, 3>::new(0.95, th);
        let mut c = Consistency::new(0.95, 1, th);
        w.set_thresholds(strict);
        x.set_thresholds(strict);
        c.set_thresholds(strict);
        assert_eq!(*w.thresholds(), strict);
        assert_eq!(*x.thresholds(), strict);
        assert_eq!(*c.thresholds(), strict);
        assert_eq!(w.forgetting_factor(), 0.95);
        assert_eq!(x.forgetting_factor(), 0.95);
        assert_eq!(c.forgetting_factor(), 0.95);
    }

    #[test]
    fn default_thresholds_leave_warmup_at_mu_095() {
        let th = ValidationThresholds::default();
        let mut w = Whiteness::<f64, 10>::new(0.95, th);
        let mut x = CrossCorrelation::<f64, 10>::new(0.95, th);
        let mut c = Consistency::new(0.95, 1, th);
        let mut noise = test_noise::Gaussian::new(19);
        for _ in 0..500 {
            let (input, e) = (noise.sample(), noise.sample());
            w.update(e);
            x.update(input, e);
            c.update(e * e);
        }

        assert_ne!(w.assess().status, CorrelationStatus::Warmup);
        assert_ne!(x.assess().status, CorrelationStatus::Warmup);
        assert_ne!(c.assess().status, ConsistencyStatus::Warmup);
    }

    #[test]
    fn nan_fails_the_bound() {
        assert!(!is_at_most(f64::NAN, 1.0));
        assert!(is_at_most(1.0, 1.0));
    }
}
