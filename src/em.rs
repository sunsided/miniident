//! Expectation maximization on the RTS smoother: offline estimation of the noise
//! covariances of a linear model.
//!
//! For `xₖ₊₁ = A·xₖ + wₖ`, `yₖ = H·xₖ + vₖ` with `w ~ N(0, Q)` and `v ~ N(0, R)`, the
//! filter and the smoother need `Q` and `R`, which are rarely known. EM finds the maximum-
//! likelihood values from a recorded run:
//!
//! 1. **E-step.** Run the filter with the current `Q`, `R` and record its history, then run
//!    minikalman's [`RtsSmoother`](minikalman::smoother::RtsSmoother) over it. Keep a copy
//!    of the filtered covariances: the smoother overwrites them, and [`lag_one_covariance`]
//!    needs them.
//! 2. **M-step.** Feed every smoothed step to [`NoiseEm`] and take the new
//!    [`process_noise`](NoiseEm::process_noise) and
//!    [`measurement_noise`](NoiseEm::measurement_noise):
//!
//! ```text
//! R = 1/N · Σ [(yₖ − H·x̂ₖ)·(…)ᵀ + H·Pₖ·Hᵀ]
//! Q = 1/(N−1) · Σ [(x̂ₖ₊₁ − A·x̂ₖ)·(…)ᵀ + Pₖ₊₁ − A·Pₖ₊₁,ₖᵀ − Pₖ₊₁,ₖ·Aᵀ + A·Pₖ·Aᵀ]
//! ```
//!
//! with the smoothed `x̂ₖ = x_k|N`, `Pₖ = P_k|N` and the lag-one covariance
//! `Pₖ₊₁,ₖ = Cov(xₖ₊₁, xₖ | y₀…y_N)`.
//!
//! 3. Repeat until `Q` and `R` settle. Each iteration does not decrease the likelihood.
//!
//! Everything here works on one step at a time. [`NoiseEm`] is a fixed-size accumulator
//! and needs no allocation; the recorded history is the caller's, in whatever storage fits.

use crate::linalg::invert_positive_definite;
use minikalman::matrix::MatrixDataType;

/// The sufficient statistics of the EM M-step for `Q` (`S` × `S`) and `R` (`M` × `M`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseEm<T, const S: usize, const M: usize> {
    /// The sum of the expected `wₖ·wₖᵀ` over the transitions.
    process: [[T; S]; S],
    /// The number of transitions added.
    transitions: T,
    /// The sum of the expected `vₖ·vₖᵀ` over the measurements.
    measurement: [[T; M]; M],
    /// The number of measurements added.
    measurements: T,
}

impl<T: MatrixDataType, const S: usize, const M: usize> Default for NoiseEm<T, S, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: MatrixDataType, const S: usize, const M: usize> NoiseEm<T, S, M> {
    /// An empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            process: [[T::zero(); S]; S],
            transitions: T::zero(),
            measurement: [[T::zero(); M]; M],
            measurements: T::zero(),
        }
    }

    /// Discards all statistics, e.g. before the next EM iteration.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Adds the measurement `y` of a step with the measurement matrix `h` and the smoothed
    /// state `x` and covariance `p` of the same step: `(y − H·x)·(…)ᵀ + H·P·Hᵀ`. `O(M·S²)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn add_measurement(&mut self, y: &[T; M], h: &[[T; S]; M], x: &[T; S], p: &[[T; S]; S]) {
        let predicted = multiply_vector(h, x);
        let residual: [T; M] = subtract(y, &predicted);
        let spread = multiply(&multiply(h, p), &transpose(h));

        add_assign(&mut self.measurement, &outer(&residual, &residual));
        add_assign(&mut self.measurement, &spread);
        self.measurements += T::one();
    }

    /// Adds the transition from step `k` to `k + 1` with the state matrix `a`, the smoothed
    /// states and covariances of both steps, and their lag-one covariance
    /// `cross = Pₖ₊₁,ₖ` from [`lag_one_covariance`]. `O(S³)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn add_transition(
        &mut self,
        a: &[[T; S]; S],
        next: Smoothed<'_, T, S>,
        now: Smoothed<'_, T, S>,
        cross: &[[T; S]; S],
    ) {
        let error = subtract(next.x, &multiply_vector(a, now.x));
        let a_cross = multiply(a, &transpose(cross));

        add_assign(&mut self.process, &outer(&error, &error));
        add_assign(&mut self.process, next.p);
        subtract_assign(&mut self.process, &a_cross);
        subtract_assign(&mut self.process, &transpose(&a_cross));
        add_assign(
            &mut self.process,
            &multiply(&multiply(a, now.p), &transpose(a)),
        );
        self.transitions += T::one();
    }

    /// The M-step estimate of `Q`, symmetrized, or `None` before the first transition.
    #[must_use]
    pub fn process_noise(&self) -> Option<[[T; S]; S]> {
        mean(&self.process, self.transitions)
    }

    /// The M-step estimate of `R`, symmetrized, or `None` before the first measurement.
    #[must_use]
    pub fn measurement_noise(&self) -> Option<[[T; M]; M]> {
        mean(&self.measurement, self.measurements)
    }
}

/// The smoothed state `x_k|N` and covariance `P_k|N` of one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Smoothed<'a, T, const S: usize> {
    /// The smoothed state `x_k|N`.
    pub x: &'a [T; S],
    /// The smoothed covariance `P_k|N`.
    pub p: &'a [[T; S]; S],
}

/// The lag-one smoothed covariance `Pₖ₊₁,ₖ = Cov(xₖ₊₁, xₖ | y₀…y_N) = Pₖ₊₁|N·Cₖᵀ`, with the
/// smoother gain `Cₖ = Pₖ|ₖ·Aᵀ·(Pₖ₊₁|ₖ)⁻¹`.
///
/// `p_filtered` is the filtered `Pₖ|ₖ` of step `k`, `p_predicted_next` the predicted
/// `Pₖ₊₁|ₖ`, and `p_smoothed_next` the smoothed `Pₖ₊₁|N`. minikalman's smoother does not
/// return its gain, so this recomputes it. Returns `None` if `Pₖ₊₁|ₖ` is not positive
/// definite, where the smoother also skips the step. `O(S³)`.
#[must_use]
pub fn lag_one_covariance<T: MatrixDataType, const S: usize>(
    p_smoothed_next: &[[T; S]; S],
    p_filtered: &[[T; S]; S],
    a: &[[T; S]; S],
    p_predicted_next: &[[T; S]; S],
) -> Option<[[T; S]; S]> {
    let inverse = invert_positive_definite(p_predicted_next)?;
    let gain = multiply(&multiply(p_filtered, &transpose(a)), &inverse);

    Some(multiply(p_smoothed_next, &transpose(&gain)))
}

/// `sum / count`, symmetrized, or `None` for a zero count.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn mean<T: MatrixDataType, const N: usize>(sum: &[[T; N]; N], count: T) -> Option<[[T; N]; N]> {
    if count <= T::zero() {
        return None;
    }

    let two = T::one() + T::one();
    let t = transpose(sum);
    let mut out = *sum;
    for (out_row, t_row) in out.iter_mut().zip(&t) {
        for (x, &y) in out_row.iter_mut().zip(t_row) {
            *x = (*x + y) / (two * count);
        }
    }

    Some(out)
}

/// `A·B` for `A` (`R` × `K`) and `B` (`K` × `C`).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn multiply<T: MatrixDataType, const R: usize, const K: usize, const C: usize>(
    a: &[[T; K]; R],
    b: &[[T; C]; K],
) -> [[T; C]; R] {
    let mut out = [[T::zero(); C]; R];
    for (out_row, a_row) in out.iter_mut().zip(a) {
        for (&aik, b_row) in a_row.iter().zip(b) {
            for (o, &bkj) in out_row.iter_mut().zip(b_row) {
                *o += aik * bkj;
            }
        }
    }

    out
}

/// `A·x` for `A` (`R` × `K`).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn multiply_vector<T: MatrixDataType, const R: usize, const K: usize>(
    a: &[[T; K]; R],
    x: &[T; K],
) -> [T; R] {
    a.map(|row| {
        row.iter()
            .zip(x)
            .fold(T::zero(), |sum, (&p, &q)| sum + p * q)
    })
}

/// `Aᵀ` for `A` (`R` × `C`).
fn transpose<T: MatrixDataType, const R: usize, const C: usize>(a: &[[T; C]; R]) -> [[T; R]; C] {
    let mut out = [[T::zero(); R]; C];
    for (i, row) in a.iter().enumerate() {
        for (out_row, &x) in out.iter_mut().zip(row) {
            if let Some(o) = out_row.get_mut(i) {
                *o = x;
            }
        }
    }

    out
}

/// `x·yᵀ`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn outer<T: MatrixDataType, const N: usize>(x: &[T; N], y: &[T; N]) -> [[T; N]; N] {
    x.map(|xi| y.map(|yj| xi * yj))
}

/// `a − b`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn subtract<T: MatrixDataType, const N: usize>(a: &[T; N], b: &[T; N]) -> [T; N] {
    let mut out = *a;
    for (o, &x) in out.iter_mut().zip(b) {
        *o -= x;
    }

    out
}

/// `a ← a + b`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn add_assign<T: MatrixDataType, const N: usize>(a: &mut [[T; N]; N], b: &[[T; N]; N]) {
    for (x, &y) in a.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
        *x += y;
    }
}

/// `a ← a − b`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn subtract_assign<T: MatrixDataType, const N: usize>(a: &mut [[T; N]; N], b: &[[T; N]; N]) {
    for (x, &y) in a.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
        *x -= y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_accumulator_has_no_estimate() {
        let em = NoiseEm::<f64, 2, 1>::new();
        assert_eq!(em.process_noise(), None);
        assert_eq!(em.measurement_noise(), None);
        assert_eq!(em, NoiseEm::default());
    }

    #[test]
    fn exact_states_give_the_sample_covariances() {
        // With P = 0 and Pₖ₊₁,ₖ = 0, the M-step is the plain mean of the squared residuals.
        let mut em = NoiseEm::<f64, 1, 1>::new();
        let zero = [[0.0]];
        let xs = [1.0, 2.0, 2.5];
        for (k, &x) in xs.iter().enumerate() {
            em.add_measurement(&[x + [0.5, -0.5, 1.0][k]], &[[1.0]], &[x], &zero);
        }
        for pair in xs.windows(2) {
            let next = Smoothed {
                x: &[pair[1]],
                p: &zero,
            };
            let now = Smoothed {
                x: &[pair[0]],
                p: &zero,
            };
            em.add_transition(&[[1.0]], next, now, &zero);
        }

        assert!((em.measurement_noise().unwrap()[0][0] - 0.5).abs() < 1e-12);
        assert!((em.process_noise().unwrap()[0][0] - 0.625).abs() < 1e-12);
        em.reset();
        assert_eq!(em.process_noise(), None);
    }

    #[test]
    fn lag_one_covariance_matches_the_scalar_formula() {
        // C = P·a/P⁻ = 0.5·0.9/0.6 = 0.75, so Pₖ₊₁,ₖ = Pₖ₊₁|N·C = 0.4·0.75.
        let cross = lag_one_covariance::<f64, 1>(&[[0.4]], &[[0.5]], &[[0.9]], &[[0.6]]).unwrap();
        assert!((cross[0][0] - 0.3).abs() < 1e-12);
        assert!(lag_one_covariance(&[[0.4]], &[[0.5]], &[[0.9]], &[[0.0]]).is_none());
    }
}
