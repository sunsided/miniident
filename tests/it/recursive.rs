//! Recursive instrumental variables against recursive least squares under coloured noise.
//!
//! The plant `yₖ = a·yₖ₋₁ + b·uₖ₋₁ + eₖ + c·eₖ₋₁` has moving-average noise, so its
//! equation error is coloured and correlates with `yₖ₋₁` in the regressor. RLS converges to
//! a biased `â`; IV with delayed inputs as instruments does not.

use miniident::prbs::Prbs;
use miniident::recursive::RecursiveIv;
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
