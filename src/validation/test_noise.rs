//! Seeded noise for the statistical unit tests.

/// `2⁵³`: the scale that maps 53 random bits to `[0, 1)`.
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

/// Seeded standard normal samples (xorshift64* and Box–Muller).
pub(super) struct Gaussian(u64);

impl Gaussian {
    /// Creates the generator; a zero seed becomes 1, because xorshift stays at zero.
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    /// A uniform sample in `(0, 1)`, never 0, so that its logarithm is finite.
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (top_53_bits(x) + 0.5) / TWO_POW_53
    }

    /// A standard normal sample.
    pub(super) fn sample(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

/// The 53 high bits of `x` as an `f64`.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "x >> 11 is below 2⁵³, so f64 represents it exactly"
)]
fn top_53_bits(x: u64) -> f64 {
    (x >> 11) as f64
}
