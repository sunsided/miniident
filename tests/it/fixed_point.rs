//! The RLS example plant end to end in fixed point, against the same run in `f64`.
//!
//! The plant `yₖ = a·yₖ₋₁ + b·uₖ₋₁ + vₖ` runs in `f64`, like a sensor. Its samples are
//! quantized to the estimator's type, so each run sees the same data up to the resolution
//! of that type. The checks compare the estimate, the identifiability verdict, the prior
//! ratios and a propagated sensitivity with the `f64` run.

use miniident::identifiability::{
    Identifiability, IdentifiabilityReport, IdentifiabilityStatus, PriorReport, prior_ratio_rls,
};
use miniident::prbs::Prbs;
use miniident::sensitivity::Sensitivity;
use minikalman::matrix::{Matrix, MatrixDataType};
use minikalman::prelude::{I16F16, I32F32};
use minikalman::rls::EstimatorStorage;

/// Pole `a` of the plant.
const A: f64 = 0.9;
/// Input gain `b` of the plant.
const B: f64 = 0.5;
/// A problem scale: the noise of the plant and the tolerances of the verdict.
///
/// `P` scales with the measurement variance `r = σ²`, and the verdict compares it with the
/// squared tolerances. So the scale decides whether `P` stays above the resolution of the
/// estimator's type.
#[derive(Debug, Clone, Copy)]
struct Scale {
    /// Standard deviation `σ` of the equation noise.
    sigma: f64,
    /// Tolerances of `a` and `b`.
    tolerance: [f64; 2],
}

/// A precise sensor: `P` converges to about `6·10⁻⁵`, 4 LSB of `I16F16`.
const PRECISE: Scale = Scale {
    sigma: 0.05,
    tolerance: [0.05, 0.1],
};

/// The same problem with a ten times noisier sensor and ten times wider tolerances: the
/// same verdicts, with `P` a hundred times larger.
const COARSE: Scale = Scale {
    sigma: 0.5,
    tolerance: [0.5, 1.0],
};
/// Forgetting factor of the estimator.
const MU: f64 = 0.98;
/// Prior variance `p0`.
const P0: f64 = 10.0;
/// Steps of the run.
const STEPS: usize = 600;
/// Steps of the excitation phase; the rest of the run holds the input.
const EXCITATION: usize = 300;

/// The outcome of one run, converted to `f64`.
#[derive(Debug)]
struct Outcome {
    /// The estimate `θ̂ = [â, b̂]` after the excitation phase.
    excited_theta: [f64; 2],
    /// The verdict after the excitation phase.
    excited: IdentifiabilityStatus,
    /// The largest relative standard deviation after the excitation phase.
    excited_worst: f64,
    /// The worst prior ratio after the excitation phase.
    excited_prior_ratio: f64,
    /// The verdict after the rest.
    rested: IdentifiabilityStatus,
    /// The verdict after every step.
    verdicts: Vec<IdentifiabilityStatus>,
}

/// Seeded noise in `[−√3, √3)` with unit variance (xorshift64*, uniform).
struct Noise(u64);

impl Noise {
    /// A uniform sample with unit variance.
    fn sample(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        let unit = f64::from(u32::try_from(bits).unwrap()) / f64::from(1u32 << 24);
        (unit - 0.5) * 12.0_f64.sqrt()
    }
}

/// Runs the plant and an RLS estimator in `T`; `to_f64` converts back for the checks.
fn run<T: MatrixDataType>(scale: Scale, to_f64: impl Fn(T) -> f64) -> Outcome {
    let t = |x: f64| T::from_f64(x).unwrap();
    let mut storage = EstimatorStorage::<2, T>::new(T::zero());
    let mut rls = storage.build(t(P0));
    rls.set_forgetting_factor(t(MU));
    rls.set_measurement_variance(t(scale.sigma * scale.sigma));
    let identifiability = Identifiability::new(scale.tolerance.map(t), t(0.95));

    let mut prbs = Prbs::new(9, 2).unwrap();
    let mut noise = Noise(7);
    let (mut y, mut u) = (0.0, 1.0);
    let mut excited: Option<(IdentifiabilityReport<T, 2>, PriorReport<T, 2>, [f64; 2])> = None;
    let mut verdicts = Vec::with_capacity(STEPS);

    for step in 1..=STEPS {
        let phi = [y, u];
        y = A * y + B * u + scale.sigma * noise.sample();
        rls.update(&phi.map(t), t(y));
        verdicts.push(identifiability.assess_rls(&rls).status);

        u = if step <= EXCITATION {
            prbs.next_around(1.0, 0.5)
        } else {
            1.0
        };
        if step == EXCITATION {
            let theta = rls.parameters();
            excited = Some((
                identifiability.assess_rls(&rls),
                prior_ratio_rls(&rls, t(P0)).unwrap(),
                [to_f64(theta.get(0, 0)), to_f64(theta.get(1, 0))],
            ));
        }
    }

    let (report, prior, excited_theta) = excited.unwrap();
    Outcome {
        excited_theta,
        excited: report.status,
        excited_worst: to_f64(report.worst_relative_std_dev),
        excited_prior_ratio: to_f64(prior.worst_ratio),
        rested: identifiability.assess_rls(&rls).status,
        verdicts,
    }
}

/// Asserts that a fixed-point outcome matches the `f64` one within `tolerance`, relative
/// for the figures and exact for the verdicts.
fn assert_matches(fixed: &Outcome, reference: &Outcome, tolerance: f64) {
    let close = |a: f64, b: f64| (a - b).abs() <= tolerance * b.abs().max(1e-3);
    assert_eq!(
        fixed.excited, reference.excited,
        "{fixed:?} vs {reference:?}"
    );
    assert_eq!(fixed.rested, reference.rested, "{fixed:?} vs {reference:?}");
    for (step, (f, r)) in fixed.verdicts.iter().zip(&reference.verdicts).enumerate() {
        assert_eq!(f, r, "verdict at step {step}");
    }
    for (f, r) in fixed.excited_theta.iter().zip(&reference.excited_theta) {
        assert!((f - r).abs() < 0.01, "θ: {fixed:?} vs {reference:?}");
    }
    assert!(
        close(fixed.excited_worst, reference.excited_worst),
        "{fixed:?} vs {reference:?}"
    );
    assert!(
        close(fixed.excited_prior_ratio, reference.excited_prior_ratio),
        "{fixed:?} vs {reference:?}"
    );
}

#[test]
fn reference_runs_identify_then_lose_the_estimate() {
    for scale in [PRECISE, COARSE] {
        let reference = run::<f64>(scale, |x| x);
        assert_eq!(
            reference.excited,
            IdentifiabilityStatus::Identified,
            "{reference:?}"
        );
        assert_ne!(
            reference.rested,
            IdentifiabilityStatus::Identified,
            "{reference:?}"
        );
        assert!(reference.excited_prior_ratio < 0.01, "{reference:?}");
    }
}

#[test]
fn i32f32_matches_f64() {
    for scale in [PRECISE, COARSE] {
        let reference = run::<f64>(scale, |x| x);
        let fixed = run::<I32F32>(scale, I32F32::to_num);
        assert_matches(&fixed, &reference, 1e-3);
    }
}

/// At the coarse scale, `P` stays above the resolution of `I16F16`, and the run is usable,
/// but not precise: 16 fractional bits in the UD update move `θ̂` by up to about 0.15, and a
/// verdict near the correlation limit can flip between `Identified` and `Correlated`. The
/// covariance still grows at rest, so the estimate does not stay trusted.
#[test]
fn i16f16_tracks_f64_at_a_coarse_scale() {
    let reference = run::<f64>(COARSE, |x| x);
    let fixed = run::<I16F16>(COARSE, I16F16::to_num);
    assert_ne!(
        fixed.excited,
        IdentifiabilityStatus::Unidentified,
        "{fixed:?}"
    );
    assert_ne!(fixed.rested, IdentifiabilityStatus::Identified, "{fixed:?}");
    for (f, r) in fixed.excited_theta.iter().zip(&reference.excited_theta) {
        assert!((f - r).abs() < 0.15, "θ: {fixed:?} vs {reference:?}");
    }
    let ratio = fixed.excited_worst / reference.excited_worst;
    assert!((0.75..1.25).contains(&ratio), "{fixed:?} vs {reference:?}");
}

/// At the precise scale, `P` drops below the resolution of `I16F16` and rounds to zero.
/// Forgetting cannot grow a zero `P` back, so the verdict stays `Identified` through the
/// rest, where the `f64` run turns `Unidentified`. This pins the hazard that the
/// identifiability docs describe.
#[test]
fn i16f16_loses_the_covariance_at_a_precise_scale() {
    let reference = run::<f64>(PRECISE, |x| x);
    let fixed = run::<I16F16>(PRECISE, I16F16::to_num);
    assert_eq!(fixed.excited_worst, 0.0, "{fixed:?}");
    assert_eq!(fixed.rested, IdentifiabilityStatus::Identified, "{fixed:?}");
    assert_ne!(
        reference.rested,
        IdentifiabilityStatus::Identified,
        "{reference:?}"
    );
}

/// `x_{k+1} = a·x_k + b·u_k`, `y = x`: the sensitivity in `T` with analytic Jacobians.
fn propagated_sensitivity<T: MatrixDataType>(to_f64: impl Fn(T) -> f64) -> [f64; 2] {
    let t = |x: f64| T::from_f64(x).unwrap();
    let mut prbs = Prbs::new(7, 1).unwrap();
    let mut sensitivity = Sensitivity::<T, 1, 2>::new();
    let (mut x, mut out) = (0.0, [T::zero(); 2]);
    for _ in 0..100 {
        out = sensitivity.output(&[[T::one()]], &[[T::zero(); 2]])[0];
        let u = prbs.next_level(1.0);
        sensitivity.step(&[[t(A)]], &[[t(x), t(u)]]);
        x = A * x + B * u;
    }
    out.map(to_f64)
}

#[test]
fn sensitivity_matches_f64() {
    let reference = propagated_sensitivity::<f64>(|x| x);
    for (fixed, tolerance) in [
        (propagated_sensitivity::<I32F32>(I32F32::to_num), 1e-6),
        (propagated_sensitivity::<I16F16>(I16F16::to_num), 2e-3),
    ] {
        for (f, r) in fixed.iter().zip(&reference) {
            assert!(
                (f - r).abs() <= tolerance * r.abs().max(1.0),
                "{fixed:?} vs {reference:?}"
            );
        }
    }
}
