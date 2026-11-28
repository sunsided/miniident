//! Model validation on the innovations of a real minikalman RLS estimator.
//!
//! The plant is `yₖ = a·yₖ₋₁ + b·uₖ₋₁ + c·uₖ₋₃ + vₖ`, excited by a PRBS. The model is
//! always `φ = [yₖ₋₁, uₖ₋₁]`, so it is correct for `c = 0` and misses an input lag otherwise.

use miniident::prbs::Prbs;
use miniident::validation::{
    Consistency, ConsistencyStatus, CorrelationStatus, CrossCorrelation, ValidationThresholds,
    Whiteness, normalized_innovation,
};
use minikalman::prelude::CorrectionStatus;
use minikalman::rls::EstimatorStorage;

/// Pole `a` of the plant.
const A: f64 = 0.9;
/// Gain `b` of the input one sample ago.
const B: f64 = 0.5;
/// Standard deviation of the equation noise `vₖ`.
const SIGMA: f64 = 0.1;
/// Forgetting factor of the estimator.
const ESTIMATOR_MU: f64 = 0.99;
/// Forgetting factor of the validation tests: a longer window than the estimator's.
const MONITOR_MU: f64 = 0.995;
/// Simulated steps.
const STEPS: usize = 3000;
/// Lag window of the correlation tests.
const LAGS: usize = 8;
/// `2⁵³`: the scale that maps 53 random bits to `[0, 1)`.
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

/// The verdicts at the end of a run.
#[derive(Debug)]
struct Verdicts {
    /// Whiteness of the normalized innovations.
    whiteness: CorrelationStatus,
    /// Cross-correlation of `uₖ₋₁` with the normalized innovations.
    cross: CorrelationStatus,
    /// The lag of the largest cross-correlation.
    cross_peak: Option<usize>,
    /// NIS consistency.
    nis: ConsistencyStatus,
}

/// Runs the plant with the missing gain `c`, and the estimator with the measurement
/// variance `r_scale·σ²`.
fn run(c: f64, r_scale: f64, seed: u64) -> Verdicts {
    let mut storage = EstimatorStorage::<2, f64>::new(0.0);
    let mut rls = storage.build(100.0);
    rls.set_forgetting_factor(ESTIMATOR_MU);
    rls.set_measurement_variance(r_scale * SIGMA * SIGMA);

    let th = ValidationThresholds::default();
    let mut whiteness = Whiteness::<f64, LAGS>::new(MONITOR_MU, th);
    let mut cross = CrossCorrelation::<f64, LAGS>::new(MONITOR_MU, th);
    let mut nis = Consistency::new(MONITOR_MU, 1, th);

    let mut prbs = Prbs::new(9, 1).unwrap();
    let mut noise = Gaussian::new(seed);
    let mut u = [0.0; 3];
    let mut y = 0.0;
    for _ in 0..STEPS {
        let phi = [y, u[0]];
        y = A * y + B * u[0] + c * u[2] + SIGMA * noise.sample();

        let e = y - rls.predict(&phi);
        if rls.update(&phi, y) != CorrectionStatus::NotPositiveDefinite {
            let e_n = normalized_innovation(e, rls.nis());
            whiteness.update(e_n);
            cross.update(phi[1], e_n);
            nis.update(rls.nis());
        }

        u = [prbs.next_level(1.0), u[0], u[1]];
    }

    let cross = cross.assess();
    Verdicts {
        whiteness: whiteness.assess().status,
        cross: cross.status,
        cross_peak: cross.peak_lag,
        nis: nis.assess().status,
    }
}

#[test]
fn correct_model_passes() {
    for seed in 1..=5 {
        let v = run(0.0, 1.0, seed);
        assert_eq!(v.whiteness, CorrelationStatus::Uncorrelated, "{v:?}");
        assert_eq!(v.cross, CorrelationStatus::Uncorrelated, "{v:?}");
        assert_eq!(v.nis, ConsistencyStatus::Consistent, "{v:?}");
    }
}

#[test]
fn missing_input_lag_is_found() {
    let v = run(0.3, 1.0, 1);
    assert_eq!(v.cross, CorrelationStatus::Correlated, "{v:?}");
    // uₖ₋₃ is two samples behind uₖ₋₁, the input the test sees.
    assert_eq!(v.cross_peak, Some(2), "{v:?}");
    // The extra variance makes the NIS too large.
    assert_eq!(v.nis, ConsistencyStatus::Overconfident, "{v:?}");
    // The PRBS is white, so the missing term `c·uₖ₋₃` is white too. Only the input
    // correlation shows it.
    assert_eq!(v.whiteness, CorrelationStatus::Uncorrelated, "{v:?}");
}

#[test]
fn understated_noise_is_overconfident() {
    assert_eq!(run(0.0, 0.25, 1).nis, ConsistencyStatus::Overconfident);
}

#[test]
fn overstated_noise_is_underconfident() {
    assert_eq!(run(0.0, 4.0, 1).nis, ConsistencyStatus::Underconfident);
}

/// Seeded standard normal samples (xorshift64* and Box–Muller).
struct Gaussian(u64);

impl Gaussian {
    /// Creates the generator; a zero seed becomes 1, because xorshift stays at zero.
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    /// A uniform sample in `(0, 1)`, never 0, so that its logarithm is finite.
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (top_53_bits(x) + 0.5) / TWO_POW_53
    }

    /// A standard normal sample.
    fn sample(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

/// The 53 high bits of `x` as an `f64`.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "x >> 11 is below 2⁵³, so f64 represents it exactly"
)]
fn top_53_bits(x: u64) -> f64 {
    (x >> 11) as f64
}
