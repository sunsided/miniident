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

mod iv;

pub use iv::RecursiveIv;
