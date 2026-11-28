//! Recursive estimators for the cases where recursive least squares is biased.
//!
//! [`RecursiveLeastSquares`](minikalman::rls::RecursiveLeastSquares) is consistent only if
//! the equation error `yₖ − φₖᵀ·θ` is white. With coloured noise, e.g. measurement noise on
//! an output that also appears in `φ`, the regressor correlates with the error, and the
//! estimate converges to the wrong `θ`.
//!
//! - [`RecursiveIv`]: recursive instrumental variables. It replaces `φ` by an instrument `ζ`
//!   in the gain, a vector that correlates with `φ` but not with the noise, such as delayed
//!   inputs. The estimate is then consistent for any noise colour.
//! - [`Rpem`]: the recursive prediction-error method. It fits any predictor whose
//!   sensitivity `ψ = ∂ŷ/∂θ` the caller propagates, e.g. with
//!   [`Sensitivity`](crate::sensitivity::Sensitivity), so it also covers output-error and
//!   grey-box models, where no linear regressor exists.
//! - [`Past`]: recursive subspace tracking. It follows the range of the extended
//!   observability matrix from stacked outputs, and
//!   [`observability_pair`](Past::observability_pair) reads a black-box state-space model
//!   `(A, C)` from it.
//!
//! ## Windup guard
//!
//! With exponential forgetting, `P` grows by `1/μ` per sample in every direction the data
//! does not excite: in f32 with `p0 = 100` and `μ = 0.99` it overflows after about 8400
//! samples of flat input. [`RecursiveIv`] and [`Rpem`] therefore use the windup guard of
//! minikalman's RLS: the forgetting factor of each step is `μₖ = clamp(tr(P)/c, μ, 1)`, so
//! that forgetting slows down as `tr(P)` approaches the bound `c` and stops at it. The bound
//! defaults to `tr(P₀) = N·p0`; change it, or turn the guard off, with `set_trace_bound`.

mod iv;
mod rpem;
mod subspace;

pub use iv::RecursiveIv;
pub use rpem::Rpem;
pub use subspace::{Past, StateSpacePair};

use minikalman::matrix::MatrixDataType;

/// The forgetting factor of one step under the windup guard: `μₖ = clamp(tr(P)/c, μ, 1)`
/// for `trace = tr(P)` and the trace bound `c`, or `μ` without a bound.
///
/// A NaN trace gives `μ`, so that a diverged `P` stays visible instead of being frozen.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn effective_forgetting<T: MatrixDataType>(mu: T, trace: T, bound: Option<T>) -> T {
    let Some(bound) = bound else {
        return mu;
    };

    if trace >= bound {
        return T::one();
    }

    let ratio = trace / bound;
    if ratio > mu { ratio } else { mu }
}

/// The default trace bound `tr(P₀) = N·p0` of the windup guard for `P₀ = p0·I`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn initial_trace_bound<T: MatrixDataType, const N: usize>(p0: T) -> T {
    (0..N).fold(T::zero(), |sum, _| sum + p0)
}
