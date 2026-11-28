//! EM on minikalman's RTS smoother recovers the noise variances of a scalar model.
//!
//! The model is `xₖ₊₁ = a·xₖ + wₖ`, `yₖ = xₖ + vₖ` with `q = 0.1` and `r = 0.5`. EM starts
//! from `q = r = 1` and alternates a filter and smoother pass with the M-step.

use miniident::em::{NoiseEm, Smoothed, lag_one_covariance};
use minikalman::matrix::{Matrix, MatrixData, MatrixDataArray};
use minikalman::smoother::RtsSmoother;

/// State transition `a`.
const A: f64 = 0.9;
/// True process noise variance `q`.
const Q: f64 = 0.1;
/// True measurement noise variance `r`.
const R: f64 = 0.5;
/// Recorded steps.
const STEPS: usize = 4000;

/// A 1×1 minikalman matrix.
type Scalar = MatrixDataArray<1, 1, 1, f64>;

/// Wraps a value into a 1×1 matrix.
fn s(value: f64) -> Scalar {
    MatrixData::new_array::<1, 1, 1, f64>([value])
}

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

/// The recorded history of one filter pass.
struct History {
    /// Filtered states `x_k|k`; smoothed in place.
    x: Vec<Scalar>,
    /// Filtered covariances `P_k|k`; smoothed in place.
    p: Vec<Scalar>,
    /// A copy of the filtered covariances, which the smoother overwrites.
    p_filtered: Vec<f64>,
    /// Predicted states `x_k|k−1`.
    x_predicted: Vec<Scalar>,
    /// Predicted covariances `P_k|k−1`.
    p_predicted: Vec<Scalar>,
}

/// Runs the scalar Kalman filter with the noise variances `q_assumed` and `r_assumed` over
/// the measurements.
fn filter(measurements: &[f64], q_assumed: f64, r_assumed: f64) -> History {
    let (mut state, mut variance) = (0.0, 1.0);
    let mut history = History {
        x: vec![],
        p: vec![],
        p_filtered: vec![],
        x_predicted: vec![],
        p_predicted: vec![],
    };
    for (step, &y) in measurements.iter().enumerate() {
        if step > 0 {
            state *= A;
            variance = A * variance * A + q_assumed;
        }
        history.x_predicted.push(s(state));
        history.p_predicted.push(s(variance));

        let gain = variance / (variance + r_assumed);
        state += gain * (y - state);
        variance *= 1.0 - gain;
        history.x.push(s(state));
        history.p.push(s(variance));
        history.p_filtered.push(variance);
    }
    history
}

/// The entries of a sequence of 1×1 matrices.
fn values(matrices: &[Scalar]) -> Vec<f64> {
    matrices.iter().map(|m| m.get(0, 0)).collect()
}

/// One EM iteration: filter, smooth, M-step. Returns the new `(q, r)`.
fn iterate(measurements: &[f64], q_assumed: f64, r_assumed: f64) -> (f64, f64) {
    let mut history = filter(measurements, q_assumed, r_assumed);
    let mut smoother = RtsSmoother::new(s(0.0), s(0.0), s(0.0), s(0.0));
    assert!(smoother.smooth(
        &s(A),
        &mut history.x,
        &mut history.p,
        &history.x_predicted,
        &history.p_predicted
    ));
    let (xs, ps, predicted) = (
        values(&history.x),
        values(&history.p),
        values(&history.p_predicted),
    );

    let mut em = NoiseEm::<f64, 1, 1>::new();
    for ((&y, &x), &p) in measurements.iter().zip(&xs).zip(&ps) {
        em.add_measurement(&[y], &[[1.0]], &[x], &[[p]]);
    }

    let steps = xs.windows(2).zip(ps.windows(2));
    let gains = history.p_filtered.iter().zip(predicted.iter().skip(1));
    for ((x, p), (&filtered, &predicted_next)) in steps.zip(gains) {
        let (x_now, x_next, p_now, p_next) = ([x[0]], [x[1]], [[p[0]]], [[p[1]]]);
        let cross =
            lag_one_covariance(&p_next, &[[filtered]], &[[A]], &[[predicted_next]]).unwrap();
        let next = Smoothed {
            x: &x_next,
            p: &p_next,
        };
        let now = Smoothed {
            x: &x_now,
            p: &p_now,
        };
        em.add_transition(&[[A]], next, now, &cross);
    }

    (
        em.process_noise().unwrap()[0][0],
        em.measurement_noise().unwrap()[0][0],
    )
}

#[test]
fn em_recovers_the_noise_variances() {
    let mut noise = Gaussian(11);
    let mut x = 0.0;
    let ys: Vec<f64> = (0..STEPS)
        .map(|_| {
            let y = x + R.sqrt() * noise.sample();
            x = A * x + Q.sqrt() * noise.sample();
            y
        })
        .collect();

    let (mut q, mut r) = (1.0, 1.0);
    for _ in 0..60 {
        (q, r) = iterate(&ys, q, r);
    }

    assert!((q - Q).abs() < 0.1 * Q, "q = {q}");
    assert!((r - R).abs() < 0.05 * R, "r = {r}");
}
