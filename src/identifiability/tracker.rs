//! An `O(N²)` identifiability assessment that tracks the extreme eigenpairs over time.

use super::{Identifiability, IdentifiabilityReport, rls_covariance};
use crate::linalg::{abs, is_nan, sqrt_clamped, symmetric_eigen};
use minikalman::matrix::{MatrixDataType, MatrixMut};
use minikalman::rls::{Forgetting, RecursiveLeastSquares};

/// [`Identifiability`] for repeated calls on a slowly changing covariance, at `O(N²)` per
/// call instead of `O(N³)`.
///
/// The verdict needs only two eigenvalues of the tolerance-scaled covariance `P̃`: the
/// largest, for the worst combination, and the smallest, to detect a broken covariance.
/// The tracker finds both by power iteration, started from the eigenvectors of the
/// previous call:
///
/// - the worst combination by iteration on `P̃`;
/// - the smallest eigenvalue by iteration on `σ·I − P̃`, where `σ`, the largest absolute
///   row sum of `P̃`, bounds every eigenvalue from above.
///
/// Each iteration costs `O(N²)`. The first call, and the first call after
/// [`reset`](Self::reset), runs the full Jacobi decomposition of
/// [`Identifiability::assess_array`] instead, so the iteration always starts from the right
/// eigenvectors. Between two samples of an estimator, `P` changes little, and a few
/// iterations keep the vectors converged.
///
/// ## Cost
///
/// With three iterations on an x86-64 host, a call costs about the same as Jacobi at
/// `N = 4`, and 2.6 times less at `N = 8` (`benches/assess.rs`). Below `N = 4` Jacobi
/// converges in one or two sweeps and is faster; use the tracker for larger `N`, or where a
/// bounded cost per call matters more than the average.
///
/// ## Accuracy
///
/// The per-parameter figures, the correlation and the tolerance verdict are exact: they do
/// not depend on the eigenvalues. The eigenvalues come from Rayleigh quotients, whose error
/// falls with the square of the vector error. After a jump in `P`, the reported
/// [`worst_relative_std_dev`](IdentifiabilityReport::worst_relative_std_dev) can be
/// slightly too small for a few calls, and a broken covariance can take a few calls to be
/// detected. The smallest eigenvalue is also capped by the smallest diagonal entry of `P̃`,
/// so a negative variance is detected at once. Two nearly equal largest eigenvalues slow
/// the convergence of the vector, but not of the value. Call [`reset`](Self::reset) where
/// `P` jumps, e.g. after the estimator is reset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdentifiabilityTracker<T, const N: usize> {
    /// What is required of the estimate.
    criteria: Identifiability<T, N>,
    /// Power iterations per call and per eigenpair.
    iterations: usize,
    /// The eigenvectors of the previous call; `None` until the first call, after a reset,
    /// and after a call that produced NaN.
    vectors: Option<Extremes<T, N>>,
}

/// Unit eigenvectors of the largest and the smallest eigenvalue.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Extremes<T, const N: usize> {
    /// The eigenvector of the largest eigenvalue: the worst combination.
    worst: [T; N],
    /// The eigenvector of the smallest eigenvalue.
    weakest: [T; N],
}

impl<T: MatrixDataType, const N: usize> IdentifiabilityTracker<T, N> {
    /// Creates a tracker that judges by `criteria` with `iterations` power iterations per
    /// call; 2 to 4 suit a covariance that is updated at every call.
    #[must_use]
    pub fn new(criteria: Identifiability<T, N>, iterations: usize) -> Self {
        Self {
            criteria,
            iterations,
            vectors: None,
        }
    }

    /// The criteria the verdict applies.
    #[must_use]
    pub fn criteria(&self) -> &Identifiability<T, N> {
        &self.criteria
    }

    /// Drops the tracked eigenvectors, so that the next call runs the full decomposition.
    pub fn reset(&mut self) {
        self.vectors = None;
    }

    /// Judges the covariance of a [`RecursiveLeastSquares`] estimator. `O(N²)` after the
    /// first call.
    #[must_use]
    pub fn assess_rls<Theta, P, TempF, TempK, F>(
        &mut self,
        rls: &RecursiveLeastSquares<N, T, Theta, P, TempF, TempK, F>,
    ) -> IdentifiabilityReport<T, N>
    where
        Theta: MatrixMut<N, 1, T>,
        P: MatrixMut<N, N, T>,
        TempF: MatrixMut<N, 1, T>,
        TempK: MatrixMut<N, 1, T>,
        F: Forgetting,
    {
        self.assess_array(&rls_covariance(rls))
    }

    /// Judges a covariance given as an array, as [`Identifiability::assess_array`] does.
    /// `O(N²)` after the first call.
    #[must_use]
    pub fn assess_array(&mut self, p: &[[T; N]; N]) -> IdentifiabilityReport<T, N> {
        let scaled = self.criteria.scaled(p);
        let Some(previous) = self.vectors else {
            return self.seed(p, &scaled);
        };

        let (Some(worst), Some(weakest)) = (
            power_iterate(&scaled, previous.worst, self.iterations),
            power_iterate(&shifted(&scaled), previous.weakest, self.iterations),
        ) else {
            return self.seed(p, &scaled);
        };
        let largest = rayleigh(&scaled, &worst);
        let smallest = rayleigh(&scaled, &weakest);
        let smallest = min_diagonal(&scaled).map_or(smallest, |d| min(smallest, d));

        self.vectors = Some(Extremes { worst, weakest }).filter(|e| !has_nan(e));
        self.criteria
            .report(p, Some((largest, worst)), Some(smallest))
    }

    /// Runs the full decomposition, keeps its extreme eigenvectors, and reports from it.
    fn seed(&mut self, p: &[[T; N]; N], scaled: &[[T; N]; N]) -> IdentifiabilityReport<T, N> {
        let e = symmetric_eigen(scaled);

        // The eigenvalues ascend. N = 0 has no eigenpair, and nothing to track.
        let worst = e.values.last().copied().zip(e.vectors.last().copied());
        // The decomposition of a NaN covariance is meaningless, even where its vectors are
        // finite: keep nothing, so that the next call seeds again.
        let meaningful = !e.values.iter().any(|&v| is_nan(v));
        self.vectors = match (e.vectors.last(), e.vectors.first()) {
            (Some(&worst), Some(&weakest)) if meaningful => {
                Some(Extremes { worst, weakest }).filter(|e| !has_nan(e))
            }
            _ => None,
        };

        self.criteria.report(p, worst, e.values.first().copied())
    }
}

/// `v` after `iterations` steps `v ← M·v / ‖M·v‖`, or `None` if the iteration stalls or
/// `‖M·v‖` is NaN.
///
/// `M·v = 0` means that `v` lies in the null space of `M`. For `M = 0`, every vector is an
/// eigenvector, and `v` is kept. Otherwise `v` is an eigenvector of the eigenvalue `0`,
/// which a positive semi-definite `M` has as its *smallest*, and the iteration cannot leave
/// it: the caller must re-seed. This happens when the tracked vector of the previous call is
/// exactly the eigenvector of the other extreme of the new covariance.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn power_iterate<T: MatrixDataType, const N: usize>(
    m: &[[T; N]; N],
    mut v: [T; N],
    iterations: usize,
) -> Option<[T; N]> {
    for _ in 0..iterations {
        let w = multiply(m, &v);
        let norm = sqrt_clamped(dot(&w, &w));
        if is_nan(norm) {
            // An overflowed or NaN product: the vector says nothing, re-seed.
            return None;
        }

        if norm <= T::zero() {
            return is_zero(m).then_some(v);
        }

        v = w.map(|x| x / norm);
    }

    Some(v)
}

/// `true` if every entry of `m` is zero.
fn is_zero<T: MatrixDataType, const N: usize>(m: &[[T; N]; N]) -> bool {
    m.as_flattened().iter().all(|&x| x == T::zero())
}

/// The Rayleigh quotient `vᵀ·M·v` of a unit vector `v`.
fn rayleigh<T: MatrixDataType, const N: usize>(m: &[[T; N]; N], v: &[T; N]) -> T {
    dot(v, &multiply(m, v))
}

/// `σ·I − M`, with `σ` the largest absolute row sum of `M`. Every eigenvalue of `M` is at
/// most `σ` (Gershgorin), so the result is positive semi-definite for a symmetric `M`, and
/// its largest eigenvalue belongs to the smallest eigenvalue of `M`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn shifted<T: MatrixDataType, const N: usize>(m: &[[T; N]; N]) -> [[T; N]; N] {
    let sigma = m
        .iter()
        .map(|row| row.iter().map(|&x| abs(x)).sum::<T>())
        .fold(T::zero(), max);

    let mut out = m.map(|row| row.map(|x| -x));
    for (i, row) in out.iter_mut().enumerate() {
        if let Some(x) = row.get_mut(i) {
            *x += sigma;
        }
    }

    out
}

/// The smallest diagonal entry, or `None` for `N = 0`. A NaN entry wins.
fn min_diagonal<T: MatrixDataType, const N: usize>(m: &[[T; N]; N]) -> Option<T> {
    m.iter()
        .enumerate()
        .filter_map(|(i, row)| row.get(i).copied())
        .reduce(min)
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

/// The smaller of two values; a NaN wins, so that it stays visible.
fn min<T: MatrixDataType>(a: T, b: T) -> T {
    if is_nan(a) || a < b { a } else { b }
}

/// The larger of two values; a NaN wins, so that it stays visible.
fn max<T: MatrixDataType>(a: T, b: T) -> T {
    if is_nan(a) || a > b { a } else { b }
}

/// `true` if a tracked vector has a NaN entry; it must not seed the next call.
fn has_nan<T: MatrixDataType, const N: usize>(e: &Extremes<T, N>) -> bool {
    e.worst.iter().chain(&e.weakest).any(|&x| is_nan(x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identifiability::IdentifiabilityStatus;

    /// A covariance that drifts with `k`: correlated, with mixed scales.
    fn drifting(k: usize) -> [[f64; 3]; 3] {
        let t = f64::from(u32::try_from(k).unwrap()) * 0.01;
        let rho = 0.6 + 0.3 * t.sin();
        [
            [0.0004 * (1.0 + t), rho * 0.0004, 0.0],
            [rho * 0.0004, 0.0009, 0.0002],
            [0.0, 0.0002, 0.0016 / (1.0 + t)],
        ]
    }

    #[test]
    fn tracks_the_jacobi_reference() {
        let criteria = Identifiability::new([0.03, 0.05, 0.1], 0.95);
        let mut tracker = IdentifiabilityTracker::new(criteria, 3);
        for k in 0..200 {
            let p = drifting(k);
            let fast = tracker.assess_array(&p);
            let reference = criteria.assess_array(&p);
            assert_eq!(fast.status, reference.status, "k={k}");
            assert_eq!(fast.relative_std_dev, reference.relative_std_dev);
            assert_eq!(fast.strongest_correlation, reference.strongest_correlation);
            // A Rayleigh quotient never exceeds λ_max, so the error is one-sided: the
            // fast path reports the worst combination as slightly too good, never worse.
            let (f, r) = (
                fast.worst_relative_std_dev,
                reference.worst_relative_std_dev,
            );
            assert!(f <= r + 1e-12, "k={k}: {f} above {r}");
            assert!((r - f) / r < 1e-7, "k={k}: {f} vs {r}");
            let alignment: f64 = fast
                .worst_direction
                .iter()
                .zip(&reference.worst_direction)
                .map(|(a, b)| a * b)
                .sum();
            assert!(alignment.abs() > 1.0 - 1e-6, "k={k}: alignment {alignment}");
        }
    }

    #[test]
    fn detects_a_broken_covariance() {
        let criteria = Identifiability::new([0.1, 0.1], 0.99);
        let mut tracker = IdentifiabilityTracker::new(criteria, 3);
        let healthy = [[0.001, 0.0], [0.0, 0.001]];
        assert_eq!(
            tracker.assess_array(&healthy).status,
            IdentifiabilityStatus::Identified
        );

        // |ρ| > 1 with positive variances: an eigenvalue of P̃ is negative.
        let broken = [[0.001, 0.002], [0.002, 0.001]];
        let r = tracker.assess_array(&broken);
        assert_eq!(r.status, IdentifiabilityStatus::Unidentified);

        // A negative variance is caught by the diagonal cap at once.
        let negative = [[0.001, 0.0], [0.0, -0.0005]];
        assert_eq!(
            tracker.assess_array(&negative).status,
            IdentifiabilityStatus::Unidentified
        );
    }

    /// The stored weakest vector `(1, 1)/√2` is exactly the `λ_max` eigenvector of the next,
    /// broken covariance, and `λ_max` equals the Gershgorin shift, so `(σ·I − P̃)·v = 0` and
    /// the iteration cannot move. The tracker must re-seed instead of trusting the vector.
    #[test]
    fn a_stalled_iteration_reseeds() {
        let criteria = Identifiability::new([1.0, 1.0], 0.999);
        let mut tracker = IdentifiabilityTracker::new(criteria, 3);
        let _healthy = tracker.assess_array(&[[1.0, -0.5], [-0.5, 1.0]]);

        // Eigenvalues 3 along (1, 1) and −1 along (1, −1); the diagonal is positive.
        let broken = [[1.0, 2.0], [2.0, 1.0]];
        let r = tracker.assess_array(&broken);
        assert_eq!(r.status, IdentifiabilityStatus::Unidentified, "{r:?}");
        assert_eq!(r, criteria.assess_array(&broken));
    }

    #[test]
    fn an_overflowing_iteration_reseeds() {
        let criteria = Identifiability::new([1.0, 1.0], 0.99);
        let mut tracker = IdentifiabilityTracker::new(criteria, 3);
        let _healthy = tracker.assess_array(&[[1.0, 0.2], [0.2, 1.0]]);

        // Finite, but P̃·v overflows to ∞, so the norm is NaN after ∞/∞.
        let huge = [[1e308, 1e308], [1e308, 1e308]];
        let r = tracker.assess_array(&huge);
        assert_eq!(r, criteria.assess_array(&huge));
    }

    #[test]
    fn nan_does_not_poison_the_tracked_vectors() {
        let criteria = Identifiability::new([0.1, 0.1], 0.99);
        let mut tracker = IdentifiabilityTracker::new(criteria, 3);
        let p = [[0.001, 0.0005], [0.0005, 0.002]];
        let seeded = tracker.assess_array(&p);
        assert_eq!(seeded, criteria.assess_array(&p));
        let nan = tracker.assess_array(&[[f64::NAN, 0.0], [0.0, 0.001]]);
        assert_eq!(nan.status, IdentifiabilityStatus::Unidentified);
        assert!(tracker.vectors.is_none());
        assert_eq!(tracker.assess_array(&p), criteria.assess_array(&p));
    }

    #[test]
    fn reset_reseeds_with_the_full_decomposition() {
        let criteria = Identifiability::new([0.1, 0.1], 0.99);
        let mut tracker = IdentifiabilityTracker::new(criteria, 0);
        let p = [[0.001, 0.0005], [0.0005, 0.002]];
        assert_eq!(tracker.assess_array(&p), criteria.assess_array(&p));
        tracker.reset();
        assert!(tracker.vectors.is_none());
        assert_eq!(tracker.criteria(), &criteria);
    }

    #[test]
    fn zero_parameters_have_nothing_to_track() {
        let mut tracker = IdentifiabilityTracker::<f64, 0>::new(Identifiability::new([], 0.9), 3);
        let r = tracker.assess_array(&[]);
        assert_eq!(r.status, IdentifiabilityStatus::Identified);
        assert_eq!(tracker.assess_array(&[]), r);
    }
}
