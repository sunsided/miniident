//! Properties of the identifiability verdict on arbitrary positive-definite covariances.

use crate::strategies::{N, positive_definite, tolerances};
use miniident::identifiability::{
    Identifiability, IdentifiabilityStatus, IdentifiabilityTracker, prior_ratio,
};
use proptest::prelude::*;

/// Correlation limit the properties use.
const MAX_CORRELATION: f64 = 0.95;

/// Severity rank of a verdict: higher is worse.
fn severity(status: IdentifiabilityStatus) -> u8 {
    match status {
        IdentifiabilityStatus::Identified => 0,
        IdentifiabilityStatus::Correlated => 1,
        IdentifiabilityStatus::Unidentified => 2,
    }
}

/// Builds the criteria, or fails the case if a generated tolerance is not positive.
fn criteria(tolerance: [f64; N]) -> Result<Identifiability<f64, N>, TestCaseError> {
    Identifiability::try_new(tolerance, MAX_CORRELATION)
        .ok_or_else(|| TestCaseError::fail("generated tolerances are positive"))
}

proptest! {
    /// A looser tolerance never makes the verdict worse.
    #[test]
    fn looser_tolerance_never_worsens_the_verdict(
        p in positive_definite(),
        tolerance in tolerances(),
        factor in 1.0..100.0_f64,
    ) {
        let loose = tolerance.map(|t| t * factor);
        let strict = criteria(tolerance)?.assess_array(&p);
        let relaxed = criteria(loose)?.assess_array(&p);

        prop_assert!(severity(relaxed.status) <= severity(strict.status), "{:?} then {:?}", strict.status, relaxed.status);
    }

    /// The worst combination is at least as uncertain as the worst single parameter.
    #[test]
    fn worst_combination_bounds_every_parameter(p in positive_definite(), tolerance in tolerances()) {
        let r = criteria(tolerance)?.assess_array(&p);
        let worst_single = r.relative_std_dev.iter().copied().fold(0.0, f64::max);

        prop_assert!(r.worst_relative_std_dev >= worst_single * (1.0 - 1e-9), "{} < {worst_single}", r.worst_relative_std_dev);
        prop_assert!(r.relative_std_dev[r.least_identified] >= worst_single, "least_identified points at the maximum");
    }

    /// Scaling a parameter's units scales its standard deviation and leaves the relative
    /// figures unchanged.
    #[test]
    fn relative_figures_do_not_depend_on_units(
        p in positive_definite(),
        tolerance in tolerances(),
        scale in proptest::array::uniform4(0.1..10.0_f64),
    ) {
        let mut scaled_p = p;
        for (i, row) in scaled_p.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x *= scale[i] * scale[j];
            }
        }
        let scaled_tolerance: [f64; N] = core::array::from_fn(|i| tolerance[i] * scale[i]);

        let a = criteria(tolerance)?.assess_array(&p);
        let b = criteria(scaled_tolerance)?.assess_array(&scaled_p);

        for (x, y) in a.relative_std_dev.iter().zip(&b.relative_std_dev) {
            prop_assert!((x - y).abs() <= 1e-9 * x.max(1.0), "{x} vs {y}");
        }
        prop_assert!(
            (a.worst_relative_std_dev - b.worst_relative_std_dev).abs() <= 1e-9 * a.worst_relative_std_dev.max(1.0),
            "{} vs {}", a.worst_relative_std_dev, b.worst_relative_std_dev,
        );
    }
}

proptest! {
    /// The prior ratio of the prior itself is one in every direction, and scaling `P` scales
    /// every ratio by the same factor.
    #[test]
    fn prior_ratio_of_the_prior_is_one(
        prior in tolerances(),
        factor in 0.01..100.0_f64,
    ) {
        let variance = prior.map(|t| t * t);
        let mut p = [[0.0; N]; N];
        for (i, row) in p.iter_mut().enumerate() {
            row[i] = variance[i] * factor;
        }

        let r = prior_ratio(&p, &variance).ok_or_else(|| TestCaseError::fail("prior is positive"))?;
        for v in r.variance_ratio {
            prop_assert!((v - factor).abs() < 1e-9 * factor, "{v} vs {factor}");
        }
        prop_assert!((r.worst_ratio - factor).abs() < 1e-9 * factor, "{} vs {factor}", r.worst_ratio);
    }

    /// The least-informed combination is at least as uninformed as any single parameter.
    #[test]
    fn worst_prior_ratio_bounds_every_parameter(p in positive_definite(), prior in tolerances()) {
        let r = prior_ratio(&p, &prior.map(|t| t * t)).ok_or_else(|| TestCaseError::fail("prior is positive"))?;
        let worst_single = r.variance_ratio.iter().copied().fold(0.0, f64::max);

        prop_assert!(r.worst_ratio >= worst_single * (1.0 - 1e-9), "{} < {worst_single}", r.worst_ratio);
        prop_assert!(r.variance_ratio[r.least_informed] >= worst_single, "least_informed points at the maximum");
    }
}

proptest! {
    /// On a fixed covariance, repeated tracker calls converge to the Jacobi reference, and
    /// the verdict is the reference's from the first call on.
    #[test]
    fn tracker_converges_to_the_reference(p in positive_definite(), tolerance in tolerances()) {
        let criteria = criteria(tolerance)?;
        let reference = criteria.assess_array(&p);
        let mut tracker = IdentifiabilityTracker::new(criteria, 4);
        let mut fast = tracker.assess_array(&p);
        prop_assert_eq!(fast.status, reference.status);
        for _ in 0..50 {
            fast = tracker.assess_array(&p);
            prop_assert_eq!(fast.status, reference.status);
        }

        let (f, r) = (fast.worst_relative_std_dev, reference.worst_relative_std_dev);
        prop_assert!(f <= r * (1.0 + 1e-12), "{} above {}", f, r);
        prop_assert!((r - f) <= 1e-6 * r, "{} vs {}", f, r);
    }
}

/// The tracker against the Jacobi reference at every step of a real RLS run: PRBS, rest,
/// PRBS again, so `P` shrinks, grows and shrinks.
#[test]
fn tracker_follows_an_rls_run() {
    use miniident::prbs::Prbs;
    use minikalman::rls::EstimatorStorage;

    let mut storage = EstimatorStorage::<2, f64>::new(0.0);
    let mut rls = storage.build(10.0);
    rls.set_forgetting_factor(0.98);
    rls.set_measurement_variance(0.0004);
    let criteria = Identifiability::new([0.02, 0.05], 0.95);
    let mut tracker = IdentifiabilityTracker::new(criteria, 2);
    let mut prbs = Prbs::new(9, 4).unwrap();

    let (mut y, mut u) = (0.0, 0.0);
    for step in 0..900 {
        let phi = [y, u];
        y = 0.9 * y + 0.5 * u;
        rls.update(&phi, y);
        u = if (300..600).contains(&step) {
            1.0
        } else {
            prbs.next_around(1.0, 0.5)
        };

        let (fast, reference) = (tracker.assess_rls(&rls), criteria.assess_rls(&rls));
        assert_eq!(fast.status, reference.status, "step {step}");
        let (f, r) = (
            fast.worst_relative_std_dev,
            reference.worst_relative_std_dev,
        );
        assert!((r - f).abs() <= 1e-3 * r, "step {step}: {f} vs {r}");
    }
}
