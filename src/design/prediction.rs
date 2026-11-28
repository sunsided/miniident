//! The information increment that a candidate input would add.

use crate::information::InformationMatrix;
use crate::sensitivity::Sensitivity;
use minikalman::matrix::MatrixDataType;

/// The Jacobians of a grey-box model `x_{k+1} = f(x, u, θ)`, `y = h(x, u, θ)` at one sample,
/// as [`Sensitivity`] takes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jacobians<T, const S: usize, const N: usize, const M: usize> {
    /// `∂f/∂x`.
    pub f_x: [[T; S]; S],
    /// `∂f/∂θ`.
    pub f_theta: [[T; N]; S],
    /// `∂h/∂x`.
    pub h_x: [[T; S]; M],
    /// `∂h/∂θ`.
    pub h_theta: [[T; N]; M],
}

/// The information `Σ w·φ·φᵀ` of the regressors that a candidate input would produce.
///
/// Predict the regressors by simulating the model with the current estimate. Use the same
/// weight as the current information, e.g. `1/r`. `O(H·N²)`.
#[must_use]
pub fn regressor_increment<T: MatrixDataType, const N: usize, const H: usize>(
    regressors: &[[T; N]; H],
    weight: T,
) -> [[T; N]; N] {
    let mut g = InformationMatrix::new(T::one());
    for phi in regressors {
        g.update_weighted(phi, weight);
    }

    *g.matrix()
}

/// The information `Σ Sᵧᵀ·W·Sᵧ` that a grey-box model would gain from the input sequence
/// `inputs`, with the output sensitivities `Sᵧ = ∂y/∂θ` propagated from `start`.
///
/// `model(u)` returns the Jacobians at the current simulated state and the input `u`, then
/// advances its own state with `u`. It is called once per input, in order. `start` is
/// usually the [`Sensitivity`] of the running trajectory, so that the prediction continues
/// from it; it is copied, not changed. `inv_noise_variance[i]` is `1/σᵢ²`.
/// `O(H·(S²·N + M·N²))`.
#[must_use]
pub fn sensitivity_increment<T, const S: usize, const N: usize, const M: usize, const H: usize>(
    start: &Sensitivity<T, S, N>,
    inputs: &[T; H],
    inv_noise_variance: &[T; M],
    mut model: impl FnMut(T) -> Jacobians<T, S, N, M>,
) -> [[T; N]; N]
where
    T: MatrixDataType,
{
    let mut sensitivity = *start;
    let mut g = InformationMatrix::new(T::one());
    for &u in inputs {
        let j = model(u);
        g.update_sensitivity(&sensitivity.output(&j.h_x, &j.h_theta), inv_noise_variance);
        sensitivity.step(&j.f_x, &j.f_theta);
    }

    *g.matrix()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design::{EOptimal, best};

    #[test]
    fn regressor_increment_sums_outer_products() {
        let g = regressor_increment(&[[1.0, 2.0], [0.0, 1.0]], 2.0);
        assert_eq!(g, [[2.0, 4.0], [4.0, 10.0]]);
    }

    /// `x_{k+1} = a·x + b·u`, `y = x`, `θ = [a, b]`, starting at the rest state `x = 2`.
    fn first_order(a: f64) -> impl FnMut(f64) -> Jacobians<f64, 1, 2, 1> {
        let mut x = 2.0;
        move |u| {
            let j = Jacobians {
                f_x: [[a]],
                f_theta: [[x, u]],
                h_x: [[1.0]],
                h_theta: [[0.0, 0.0]],
            };
            x = a * x + u;
            j
        }
    }

    #[test]
    fn sensitivity_increment_matches_the_regressors() {
        // With y = x and S₀ = 0, ∂yₖ/∂θ is the regressor [xₖ₋₁, uₖ₋₁] of the ARX form only
        // for a = 0, where F_x drops the history.
        let inputs = [1.0, -1.0, 0.5];
        let g = sensitivity_increment(&Sensitivity::new(), &inputs, &[1.0], first_order(0.0));
        let expected = regressor_increment(&[[0.0, 0.0], [2.0, 1.0], [1.0, -1.0]], 1.0);
        assert_eq!(g, expected);
    }

    #[test]
    fn varying_input_beats_holding_for_a_grey_box_model() {
        let start = Sensitivity::new();
        let hold = sensitivity_increment(&start, &[1.0; 6], &[1.0], first_order(0.5));
        let vary = sensitivity_increment(
            &start,
            &[2.0, 0.0, 2.0, 0.0, 2.0, 0.0],
            &[1.0],
            first_order(0.5),
        );
        let g = [[4.0, 2.0], [2.0, 1.0]];
        assert_eq!(
            best(&g, [Some(hold), Some(vary)], &EOptimal).unwrap().index,
            1
        );
    }
}
