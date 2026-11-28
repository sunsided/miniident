//! The recursive estimators against recursive least squares under coloured noise.
//!
//! - The plant `yₖ = a·yₖ₋₁ + b·uₖ₋₁ + eₖ + c·eₖ₋₁` has moving-average noise, so its
//!   equation error is coloured and correlates with `yₖ₋₁` in the regressor. RLS converges
//!   to a biased `â`; IV with delayed inputs as instruments does not.
//! - The output-error plant `xₖ₊₁ = a·xₖ + b·uₖ`, `yₖ = xₖ + vₖ` has white measurement
//!   noise, which makes the ARX equation error coloured. RLS is biased again; RPEM on the
//!   simulation predictor, with `ψ` from `Sensitivity`, is not.
//! - A two-state model with complex poles is seen only through stacked noisy outputs; PAST
//!   tracks its observability subspace, and the pair read from it has the same poles.

use miniident::prbs::Prbs;
use miniident::recursive::{Past, RecursiveIv, Rpem};
use miniident::sensitivity::Sensitivity;
use minikalman::matrix::Matrix;
use minikalman::rls::EstimatorStorage;

/// Pole `a` of the plant.
const A: f64 = 0.8;
/// Input gain `b` of the plant.
const B: f64 = 1.0;
/// Moving-average coefficient `c` of the noise.
const C: f64 = 0.9;
/// Standard deviation of the white noise `eₖ`.
const SIGMA: f64 = 0.5;
/// Simulated steps.
const STEPS: usize = 20_000;

/// Seeded standard normal samples (xorshift64* and Box–Muller).
struct Gaussian(u64);

impl Gaussian {
    /// A uniform sample in `(0, 1)`.
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (f64::from(u32::try_from(bits).unwrap()) + 0.5) / f64::from(1u32 << 24)
    }

    /// A standard normal sample.
    fn sample(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

#[test]
fn iv_removes_the_bias_of_least_squares() {
    let mut storage = EstimatorStorage::<2, f64>::new(0.0);
    let mut rls = storage.build(100.0);
    let mut iv = RecursiveIv::try_new([0.0; 2], 100.0, 1.0).unwrap();

    let mut prbs = Prbs::new(11, 1).unwrap();
    let mut noise = Gaussian(3);
    let (mut y, mut e) = (0.0, 0.0);
    let mut u = [0.0; 2];
    for _ in 0..STEPS {
        let phi = [y, u[0]];
        let zeta = [u[1], u[0]];
        let e_next = SIGMA * noise.sample();
        y = A * y + B * u[0] + e_next + C * e;
        e = e_next;

        rls.update(&phi, y);
        let _ = iv.update(&phi, &zeta, y);
        u = [prbs.next_level(1.0), u[0]];
    }

    let rls_a = rls.parameters().get(0, 0);
    let [iv_a, iv_b] = *iv.parameters();
    assert!((rls_a - A).abs() > 0.03, "RLS â = {rls_a} should be biased");
    assert!((iv_a - A).abs() < 0.015, "IV â = {iv_a}");
    assert!((iv_b - B).abs() < 0.015, "IV b̂ = {iv_b}");
}

#[test]
fn rpem_fits_an_output_error_model() {
    let mut storage = EstimatorStorage::<2, f64>::new(0.0);
    let mut rls = storage.build(100.0);
    let mut rpem = Rpem::try_new([0.0; 2], 10.0, 1.0, SIGMA * SIGMA).unwrap();
    let mut sensitivity = Sensitivity::<f64, 1, 2>::new();

    let mut prbs = Prbs::new(11, 1).unwrap();
    let mut noise = Gaussian(5);
    let (mut x, mut x_hat, mut y_prev, mut u) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..STEPS {
        let y = x + SIGMA * noise.sample();

        // RPEM on the simulation predictor ŷₖ = x̂ₖ, with ψ = ∂x̂ₖ/∂θ.
        let psi = sensitivity.output(&[[1.0]], &[[0.0, 0.0]])[0];
        let _ = rpem.update_within(&psi, y - x_hat, |theta| theta[0].abs() < 0.99);
        let [a_hat, b_hat] = *rpem.parameters();
        sensitivity.step(&[[a_hat]], &[[x_hat, u]]);
        x_hat = a_hat * x_hat + b_hat * u;

        // RLS on the ARX form yₖ = a·yₖ₋₁ + b·uₖ₋₁, whose equation error is coloured.
        rls.update(&[y_prev, u], y);
        y_prev = y;

        let u_next = prbs.next_level(1.0);
        x = A * x + B * u;
        u = u_next;
    }

    let rls_a = rls.parameters().get(0, 0);
    let [a_hat, b_hat] = *rpem.parameters();
    assert!((rls_a - A).abs() > 0.03, "RLS â = {rls_a} should be biased");
    assert!((a_hat - A).abs() < 0.015, "RPEM â = {a_hat}");
    assert!((b_hat - B).abs() < 0.03, "RPEM b̂ = {b_hat}");
}

/// Poles `0.9 ± 0.2i` of the black-box model.
const POLES: [[f64; 2]; 2] = [[0.9, 0.2], [-0.2, 0.9]];
/// Output matrix of the black-box model.
const OUTPUT: [f64; 2] = [1.0, 0.5];
/// Stacked future outputs per vector.
const FUTURE: usize = 6;

/// `Γ·x = [C·x; C·A·x; …; C·Aᶠ⁻¹·x]` for the model above.
fn stacked_outputs(mut x: [f64; 2]) -> [f64; FUTURE] {
    core::array::from_fn(|_| {
        let y = OUTPUT[0] * x[0] + OUTPUT[1] * x[1];
        x = [
            POLES[0][0] * x[0] + POLES[0][1] * x[1],
            POLES[1][0] * x[0] + POLES[1][1] * x[1],
        ];
        y
    })
}

#[test]
fn past_recovers_the_poles_of_a_black_box_model() {
    let mut past = Past::<f64, FUTURE, 2>::try_new(0.995).unwrap();
    let mut noise = Gaussian(9);
    for _ in 0..STEPS {
        let z = stacked_outputs([noise.sample(), noise.sample()]);
        assert!(past.update(&z.map(|zi| zi + 0.05 * noise.sample())));
    }

    // The poles are similarity invariants: compare the trace and the determinant.
    let a = past.observability_pair::<1>().unwrap().a;
    let trace = a[0][0] + a[1][1];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    assert!((trace - 1.8).abs() < 0.02, "trace {trace}");
    assert!((det - 0.85).abs() < 0.02, "det {det}");
}
