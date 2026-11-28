//! Excitation design against a real minikalman RLS estimate after a rest.
//!
//! The plant `yₖ = a·yₖ₋₁ + b·uₖ₋₁` is identified with a PRBS, then rests at `u = 1` until
//! the estimate loses the direction that the steady state cannot see. The designer then
//! compares a hold with excitation segments.

use miniident::design::{Along, EOptimal, InputLimits, best, regressor_increment};
use miniident::identifiability::Identifiability;
use miniident::information::InformationMatrix;
use miniident::prbs::Prbs;
use minikalman::matrix::Matrix;
use minikalman::rls::EstimatorStorage;

/// Pole `a` of the plant.
const A: f64 = 0.9;
/// Input gain `b` of the plant.
const B: f64 = 0.5;
/// Forgetting factor of the estimator and of the information matrix.
const MU: f64 = 0.98;
/// Horizon of a candidate input.
const H: usize = 16;

/// The regressors `[yₖ₋₁, uₖ₋₁]` that `inputs` produce from `(y, u)` under the model `θ`.
fn predict(theta: [f64; 2], mut y: f64, mut u: f64, inputs: &[f64; H]) -> [[f64; 2]; H] {
    inputs.map(|next| {
        let phi = [y, u];
        y = theta[0] * y + theta[1] * u;
        u = next;
        phi
    })
}

#[test]
fn designer_excites_after_a_rest() {
    let mut storage = EstimatorStorage::<2, f64>::new(0.0);
    let mut rls = storage.build(10.0);
    rls.set_forgetting_factor(MU);
    let mut info = InformationMatrix::<f64, 2>::new(MU);
    let mut prbs = Prbs::new(7, 2).unwrap();

    let (mut y, mut u) = (0.0, 1.0);
    for step in 0..600 {
        let phi = [y, u];
        y = A * y + B * u;
        rls.update(&phi, y);
        info.update(&phi);
        u = if step < 300 {
            prbs.next_around(1.0, 0.5)
        } else {
            1.0
        };
    }

    let tolerance = [0.02, 0.05];
    let report = Identifiability::new(tolerance, 0.95).assess_rls(&rls);
    let theta = [rls.parameters().get(0, 0), rls.parameters().get(1, 0)];

    let limits = InputLimits::try_new(0.0, 2.0, Some(1.0)).unwrap();
    let hold = [1.0; H];
    let mut segment = Prbs::new(5, 1).unwrap();
    let excite: [f64; H] = core::array::from_fn(|_| segment.next_around(1.0, 0.5));
    let too_fast: [f64; H] = core::array::from_fn(|k| if k % 2 == 0 { 2.0 } else { 0.0 });
    let increments = [hold, excite, too_fast].map(|c| {
        limits
            .admits(u, &c)
            .then(|| regressor_increment(&predict(theta, y, u, &c), 1.0))
    });

    let g = info.matrix();
    assert_eq!(best(g, increments, &EOptimal).unwrap().index, 1);
    let along = Along::from_scaled(&report.worst_direction, &tolerance);
    assert_eq!(best(g, increments, &along).unwrap().index, 1);
}
