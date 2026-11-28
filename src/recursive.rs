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

mod iv;
mod rpem;
mod subspace;

pub use iv::RecursiveIv;
pub use rpem::Rpem;
pub use subspace::{Past, StateSpacePair};
