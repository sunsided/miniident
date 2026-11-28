//! Optimality criteria that score an information matrix.

use crate::linalg::{cholesky_log_det, symmetric_eigen};
use minikalman::matrix::{Logarithm, MatrixDataType};

/// A scalar score of an information matrix: larger is more informative.
pub trait Criterion<T, const N: usize> {
    /// The score of the information `g`, or `None` if the criterion is undefined for it.
    fn score(&self, g: &[[T; N]; N]) -> Option<T>;
}

/// D-optimality: `ln det G`, the negative log-volume of the confidence ellipsoid.
///
/// It rewards information in every direction at once. A singular `G` has no score: some
/// direction is still unknown. Needs [`Logarithm`], so it does not apply to fixed-point
/// types; use [`EOptimal`] there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DOptimal;

impl<T: Logarithm, const N: usize> Criterion<T, N> for DOptimal {
    fn score(&self, g: &[[T; N]; N]) -> Option<T> {
        cholesky_log_det(g)
    }
}

/// E-optimality: the smallest eigenvalue of `G`, the information in the worst direction.
///
/// It rewards only the weakest direction, so it picks the input that repairs a starved
/// parameter combination. `O(N³)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EOptimal;

impl<T: MatrixDataType, const N: usize> Criterion<T, N> for EOptimal {
    fn score(&self, g: &[[T; N]; N]) -> Option<T> {
        symmetric_eigen(g).values.first().copied()
    }
}

/// The information `dᵀ·G·d` along a fixed direction `d` in parameter coordinates.
///
/// Use it to excite along the
/// [`weakest_direction`](crate::excitation::ExcitationReport::weakest_direction) of an
/// excitation report directly, or along the
/// [`worst_direction`](crate::identifiability::IdentifiabilityReport::worst_direction) of an
/// identifiability report through [`Along::from_scaled`]. `O(N²)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Along<T, const N: usize> {
    /// The direction `d`; its length scales the score, not the choice.
    direction: [T; N],
}

impl<T: MatrixDataType, const N: usize> Along<T, N> {
    /// Scores along `direction`, in parameter coordinates.
    #[must_use]
    pub fn new(direction: [T; N]) -> Self {
        Self { direction }
    }

    /// Scores along a direction in tolerance-scaled coordinates, as
    /// [`Identifiability`](crate::identifiability::Identifiability) reports it.
    ///
    /// Entry `i` of a scaled direction weighs `θᵢ/toleranceᵢ`. The information along it is
    /// `(T·d)ᵀ·G·(T·d)` with `T = diag(tolerance)`, so this scores along `T·d`.
    #[must_use]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn from_scaled(direction: &[T; N], tolerance: &[T; N]) -> Self {
        let mut d = *direction;
        for (x, &t) in d.iter_mut().zip(tolerance) {
            *x = *x * t;
        }

        Self::new(d)
    }

    /// The direction `d` in parameter coordinates.
    #[must_use]
    pub fn direction(&self) -> &[T; N] {
        &self.direction
    }
}

impl<T: MatrixDataType, const N: usize> Criterion<T, N> for Along<T, N> {
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    fn score(&self, g: &[[T; N]; N]) -> Option<T> {
        let d = &self.direction;
        let quadratic = g
            .iter()
            .zip(d)
            .map(|(row, &di)| di * row.iter().zip(d).map(|(&gij, &dj)| gij * dj).sum::<T>())
            .sum();

        Some(quadratic)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_of_a_diagonal_matrix() {
        let g = [[4.0, 0.0], [0.0, 9.0]];
        assert!((DOptimal.score(&g).unwrap() - 36.0_f64.ln()).abs() < 1e-12);
        assert!((EOptimal.score(&g).unwrap() - 4.0).abs() < 1e-12);
        assert_eq!(Along::new([0.0, 2.0]).score(&g), Some(36.0));
    }

    #[test]
    fn from_scaled_scores_the_worst_identified_combination() {
        use crate::identifiability::Identifiability;

        // P = G⁻¹ with mixed tolerances. The worst combination d of the scaled covariance
        // T⁻¹·P·T⁻¹ has the variance λ_max, so the information along it is 1/λ_max.
        let g: [[f64; 2]; 2] = [[50.0, -20.0], [-20.0, 10.0]];
        let det: f64 = 50.0 * 10.0 - 20.0 * 20.0;
        let p = [[10.0 / det, 20.0 / det], [20.0 / det, 50.0 / det]];
        let tolerance = [0.1, 2.0];
        let report = Identifiability::new(tolerance, 0.99).assess_array(&p);
        let worst_variance = report.worst_relative_std_dev * report.worst_relative_std_dev;

        let score = Along::from_scaled(&report.worst_direction, &tolerance)
            .score(&g)
            .unwrap();
        assert!(
            (score - 1.0 / worst_variance).abs() < 1e-9,
            "{score} vs {worst_variance}"
        );
    }

    #[test]
    fn from_scaled_multiplies_by_the_tolerance() {
        let a = Along::from_scaled(&[1.0, -1.0], &[0.1, 2.0]);
        assert_eq!(a.direction(), &[0.1, -2.0]);
    }
}
