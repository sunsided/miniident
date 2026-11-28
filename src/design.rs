//! Excitation design: which candidate input adds the most information?
//!
//! [`Prbs`](crate::prbs::Prbs) excites blindly. The reports already know which parameter
//! combination is poorly determined:
//! [`worst_direction`](crate::identifiability::IdentifiabilityReport::worst_direction) of the
//! estimate, and
//! [`weakest_direction`](crate::excitation::ExcitationReport::weakest_direction) of the input.
//! This module compares candidate inputs by the information that they would add, and picks the
//! best one:
//!
//! 1. **Predict** the information increment `ΔG` of each candidate over a short horizon:
//!    [`regressor_increment`] from the regressors that the candidate would produce, or
//!    [`sensitivity_increment`] from a grey-box model through
//!    [`Sensitivity`](crate::sensitivity::Sensitivity).
//! 2. **Limit**: [`InputLimits`] rejects candidates outside the amplitude or rate limits.
//! 3. **Score** `G + ΔG` with a [`Criterion`]: [`DOptimal`] (log-determinant, the volume of
//!    the confidence ellipsoid), [`EOptimal`] (smallest eigenvalue, the worst direction), or
//!    [`Along`] (the information along one given direction).
//! 4. **Pick** with [`best`].
//!
//! ```mermaid
//! flowchart LR
//!   cand["candidate inputs"] --> limits["InputLimits"]
//!   limits --> predict["ΔG: regressor_increment / sensitivity_increment"]
//!   info["current G"] --> score["Criterion: D / E / Along"]
//!   predict --> score
//!   score --> best["best"]
//! ```
//!
//! `G` is the information that the estimate already has. Take it from an
//! [`InformationMatrix`](crate::information::InformationMatrix) with
//! [`matrix`](crate::information::InformationMatrix::matrix), or invert the estimator's
//! covariance. Use the same weights for `G` and `ΔG`, e.g. `1/r` for both.
//!
//! ## Example
//!
//! The model `yₖ = a·yₖ₋₁ + b·uₖ₋₁` rested at `u = 1`, so only the steady state is known.
//! A step, a hold and a PRBS segment compete under a rate limit:
//!
//! ```
//! use miniident::design::{EOptimal, InputLimits, best, regressor_increment};
//!
//! /// The regressors `[yₖ₋₁, uₖ₋₁]` that the inputs `u` produce from the rest state.
//! fn regressors(u: &[f64; 8]) -> [[f64; 2]; 8] {
//!     let (mut y, mut prev) = (2.0, 1.0); // steady state of a = 0.5, b = 1
//!     u.map(|uk| {
//!         let phi = [y, prev];
//!         y = 0.5 * y + prev;
//!         prev = uk;
//!         phi
//!     })
//! }
//!
//! // The information after the rest: only the steady-state direction [2, 1] is known.
//! let g = [[400.0, 200.0], [200.0, 100.0]];
//! let limits = InputLimits::try_new(0.0, 2.0, Some(1.0)).unwrap();
//! let candidates = [
//!     [1.0; 8],                                   // hold
//!     [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],   // step
//!     [2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0],   // too fast for the rate limit
//!     [2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0],   // PRBS-like, within the limit
//! ];
//! let increments = candidates.map(|u| {
//!     limits.admits(1.0, &u).then(|| regressor_increment(&regressors(&u), 1.0))
//! });
//!
//! let choice = best(&g, increments, &EOptimal).unwrap();
//! assert_eq!(choice.index, 3);
//! ```

mod criterion;
mod limits;
mod prediction;

pub use criterion::{Along, Criterion, DOptimal, EOptimal};
pub use limits::InputLimits;
pub use prediction::{Jacobians, regressor_increment, sensitivity_increment};

use crate::linalg::is_nan;
use minikalman::matrix::MatrixDataType;

/// The candidate that [`best`] picked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice<T> {
    /// Position of the candidate in the sequence that was passed to [`best`].
    pub index: usize,
    /// Its score: the criterion applied to `G + ΔG`.
    pub score: T,
}

/// Picks the candidate whose increment `ΔG` gives the largest score of `current + ΔG`.
///
/// A `None` candidate is not admissible, e.g. because [`InputLimits::admits`] rejected it,
/// and keeps its position in the sequence. A candidate whose score is `None` or NaN is
/// skipped. Ties go to the first candidate. Returns `None` if no candidate has a score.
/// `O(K·N³)` for `K` candidates with [`DOptimal`] or [`EOptimal`].
#[must_use]
pub fn best<T, const N: usize, C>(
    current: &[[T; N]; N],
    candidates: impl IntoIterator<Item = Option<[[T; N]; N]>>,
    criterion: &C,
) -> Option<Choice<T>>
where
    T: MatrixDataType,
    C: Criterion<T, N>,
{
    let mut choice: Option<Choice<T>> = None;
    for (index, increment) in candidates.into_iter().enumerate() {
        let Some(increment) = increment else {
            continue;
        };

        let Some(score) = criterion.score(&add(current, &increment)) else {
            continue;
        };

        if !is_nan(score) && choice.is_none_or(|c| score > c.score) {
            choice = Some(Choice { index, score });
        }
    }

    choice
}

/// The element-wise sum `a + b`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn add<T: MatrixDataType, const N: usize>(a: &[[T; N]; N], b: &[[T; N]; N]) -> [[T; N]; N] {
    let mut out = *a;
    for (out_row, b_row) in out.iter_mut().zip(b) {
        for (o, &x) in out_row.iter_mut().zip(b_row) {
            *o += x;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The information of the regressor `[1, 1]` alone: the direction `[1, −1]` is unknown.
    const STARVED: [[f64; 2]; 2] = [[10.0, 10.0], [10.0, 10.0]];

    #[test]
    fn e_optimal_fills_the_starved_direction() {
        let candidates = [
            Some(regressor_increment(&[[1.0, 1.0]], 1.0)),
            Some(regressor_increment(&[[1.0, -1.0]], 1.0)),
            Some(regressor_increment(&[[2.0, 0.0]], 1.0)),
        ];
        let choice = best(&STARVED, candidates, &EOptimal).unwrap();
        assert_eq!(choice.index, 1);
    }

    #[test]
    fn d_optimal_needs_a_regular_sum() {
        let candidates = [
            Some(regressor_increment(&[[1.0, 1.0]], 1.0)),
            Some(regressor_increment(&[[0.0, 1.0]], 1.0)),
        ];
        let choice = best(&STARVED, candidates, &DOptimal).unwrap();
        assert_eq!(choice.index, 1);

        let singular = [Some(regressor_increment(&[[1.0, 1.0]], 1.0))];
        assert_eq!(best(&STARVED, singular, &DOptimal), None);
    }

    #[test]
    fn inadmissible_candidates_keep_their_index() {
        let candidates = [None, Some(regressor_increment(&[[1.0, -1.0]], 1.0)), None];
        assert_eq!(best(&STARVED, candidates, &EOptimal).unwrap().index, 1);
        assert_eq!(best(&STARVED, [None, None], &EOptimal), None);
    }

    #[test]
    fn along_prefers_the_aligned_candidate() {
        let candidates = [
            Some(regressor_increment(&[[3.0, 0.0]], 1.0)),
            Some(regressor_increment(&[[0.0, 1.0]], 1.0)),
        ];
        let choice = best(&[[0.0; 2]; 2], candidates, &Along::new([0.0, 1.0])).unwrap();
        assert_eq!(choice.index, 1);
        assert_eq!(choice.score, 1.0);
    }

    #[test]
    fn nan_scores_are_skipped() {
        let candidates = [
            Some([[f64::NAN, 0.0], [0.0, f64::NAN]]),
            Some(regressor_increment(&[[1.0, -1.0]], 1.0)),
        ];
        assert_eq!(best(&STARVED, candidates, &EOptimal).unwrap().index, 1);
    }
}
