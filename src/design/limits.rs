//! Amplitude and rate limits of a candidate input.

use crate::linalg::abs;
use minikalman::matrix::MatrixDataType;

/// The amplitude range `[min, max]` and the largest change per sample that the actuator
/// allows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputLimits<T> {
    /// Smallest admissible input.
    min: T,
    /// Largest admissible input; at least `min`.
    max: T,
    /// Largest admissible `|uₖ − uₖ₋₁|`, or `None` for no rate limit. Positive.
    max_rate: Option<T>,
}

impl<T: MatrixDataType> InputLimits<T> {
    /// Creates the limits, or `None` if `min > max`, if `max_rate` is not positive, or if a
    /// value is NaN.
    #[must_use]
    pub fn try_new(min: T, max: T, max_rate: Option<T>) -> Option<Self> {
        let rate_valid = max_rate.is_none_or(|r| r > T::zero());
        (min <= max && rate_valid).then_some(Self { min, max, max_rate })
    }

    /// Whether the input sequence `inputs` stays within the limits, starting from the
    /// input `previous` that is applied now. A NaN input is not admissible. `O(H)`.
    #[must_use]
    pub fn admits<const H: usize>(&self, previous: T, inputs: &[T; H]) -> bool {
        let mut last = previous;
        inputs.iter().all(|&u| {
            let admissible = self.in_range(u) && self.rate_allows(last, u);
            last = u;
            admissible
        })
    }

    /// `u` moved into the limits: first into `[previous − max_rate, previous + max_rate]`,
    /// then into `[min, max]`. The amplitude wins where the two conflict.
    #[must_use]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn clamp(&self, previous: T, u: T) -> T {
        let rate_limited = match self.max_rate {
            Some(r) => clamp_to(u, previous - r, previous + r),
            None => u,
        };

        clamp_to(rate_limited, self.min, self.max)
    }

    /// `min ≤ u ≤ max`; `false` for NaN.
    fn in_range(&self, u: T) -> bool {
        u >= self.min && u <= self.max
    }

    /// `|u − last| ≤ max_rate`; `false` for NaN.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    fn rate_allows(&self, last: T, u: T) -> bool {
        self.max_rate.is_none_or(|r| abs(u - last) <= r)
    }
}

/// `x` clamped to `[low, high]`, for `low ≤ high`.
fn clamp_to<T: MatrixDataType>(x: T, low: T, high: T) -> T {
    if x < low {
        low
    } else if x > high {
        high
    } else {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_limits() {
        assert!(InputLimits::try_new(1.0, 0.0, None).is_none());
        assert!(InputLimits::try_new(0.0, 1.0, Some(0.0)).is_none());
        assert!(InputLimits::try_new(f64::NAN, 1.0, None).is_none());
        assert!(InputLimits::try_new(0.0, 0.0, Some(1.0)).is_some());
    }

    #[test]
    fn admits_checks_amplitude_and_rate() {
        let l = InputLimits::try_new(-1.0, 1.0, Some(0.5)).unwrap();
        assert!(l.admits(0.0, &[0.5, 1.0, 0.5]));
        assert!(!l.admits(0.0, &[1.0]), "rate from the previous input");
        assert!(!l.admits(0.5, &[1.0, 1.5]), "amplitude");
        assert!(!l.admits(0.0, &[f64::NAN]));
        assert!(l.admits(0.0, &[]));
    }

    #[test]
    fn clamp_applies_rate_then_amplitude() {
        let l = InputLimits::try_new(-1.0, 1.0, Some(0.5)).unwrap();
        assert_eq!(l.clamp(0.0, 2.0), 0.5);
        assert_eq!(l.clamp(0.9, 2.0), 1.0);
        assert_eq!(l.clamp(0.0, -0.2), -0.2);
        let free = InputLimits::try_new(-1.0, 1.0, None).unwrap();
        assert_eq!(free.clamp(0.0, -3.0), -1.0);
    }
}
