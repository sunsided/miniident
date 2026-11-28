//! Recursive subspace tracking (PAST) and the state-space pair it identifies.

use minikalman::matrix::{MatrixData, MatrixDataType, MatrixMut, SquareMatrix};

/// A state-space pair `(A, C)` of a model with `R` states and `NY` outputs, in the
/// coordinates of a subspace basis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateSpacePair<T, const R: usize, const NY: usize> {
    /// The state matrix `A`, `R` × `R`. Its eigenvalues are the poles of the model.
    pub a: [[T; R]; R],
    /// The output matrix `C`, `NY` × `R`.
    pub c: [[T; R]; NY],
}

/// Projection approximation subspace tracking (Yang, 1995): an online basis `W` (`M` × `R`)
/// of the dominant `R`-dimensional subspace of `E[z·zᵀ]` for vectors `z` of length `M`.
///
/// For a state-space model `xₖ₊₁ = A·xₖ`, `yₖ = C·xₖ + vₖ` with `NY` outputs and `R` states,
/// the stacked future outputs `z = [yₖ; yₖ₊₁; …; yₖ₊ꜰ₋₁]` (`M = F·NY`) are
/// `z = Γ·xₖ + white noise`, with the extended observability matrix
/// `Γ = [C; C·A; …; C·Aᶠ⁻¹]`. White noise adds the same variance in every direction, so the
/// dominant subspace is the range of `Γ`, and
/// [`observability_pair`](Self::observability_pair) reads `A` and `C` from it, up to a
/// similarity transform. This is the core of recursive MOESP.
///
/// The update, with forgetting `β`:
///
/// ```text
/// y = Wᵀ·z    h = P·y    g = h / (β + yᵀ·h)
/// P ← (P − g·hᵀ)/β       W ← W + (z − W·y)·gᵀ
/// ```
///
/// ## Limits
///
/// Process noise or an input enter `z` through a Toeplitz term that is not white, and bias
/// the subspace. For such data, project `z` on an instrument first, e.g. on past outputs and
/// inputs, as the instrumental-variable variants of recursive subspace identification do.
/// `update` costs `O(M·R + R²)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Past<T, const M: usize, const R: usize> {
    /// The basis `W`, `M` × `R`; its columns converge to an orthonormal basis.
    w: [[T; R]; M],
    /// The inverse correlation `P` of the projections `y`, `R` × `R`; symmetric.
    p: [[T; R]; R],
    /// Forgetting factor `β`, in `(0, 1]`.
    beta: T,
}

impl<T: MatrixDataType, const M: usize, const R: usize> Past<T, M, R> {
    /// Starts from the first `R` unit vectors as the basis and `P = I`, or `None` if
    /// `R > M` or `beta ∉ (0, 1]`.
    #[must_use]
    pub fn try_new(beta: T) -> Option<Self> {
        let valid = R <= M && beta > T::zero() && beta <= T::one();
        valid.then(|| Self {
            w: identity_rows(),
            p: identity_rows(),
            beta,
        })
    }

    /// The tracked basis `W`.
    #[must_use]
    pub fn basis(&self) -> &[[T; R]; M] {
        &self.w
    }

    /// Adds one vector `z`. Skips it and returns `false` if `β + yᵀ·P·y` is not positive or
    /// is NaN. `O(M·R + R²)`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    pub fn update(&mut self, z: &[T; M]) -> bool {
        let y = transpose_multiply(&self.w, z);
        let h = multiply(&self.p, &y);
        let denominator = self.beta + dot(&y, &h);
        if !is_positive(denominator) {
            return false;
        }

        let g = h.map(|x| x / denominator);
        self.update_inverse_correlation(&g, &h);

        let projected = multiply(&self.w, &y);
        for ((row, &zi), &pi) in self.w.iter_mut().zip(z).zip(&projected) {
            let error = zi - pi;
            for (x, &gj) in row.iter_mut().zip(&g) {
                *x += error * gj;
            }
        }

        true
    }

    /// The state-space pair `(A, C)` of a model with `NY` outputs, read from the basis by
    /// shift invariance, or `None` if the shifted basis is rank deficient.
    ///
    /// `C` is the first `NY` rows of `W`. `A` solves `Γ↑·A = Γ↓` in the least-squares
    /// sense, where `Γ↑` drops the last `NY` rows of `W` and `Γ↓` drops the first `NY`. The
    /// pair is in the coordinates of `W`: its eigenvalues, the poles, are those of the
    /// model, while the matrices themselves differ by a similarity transform. Needs
    /// `M ≥ NY + R`, so that `Γ↑` can have rank `R`. `O(M·R² + R³)`.
    #[must_use]
    pub fn observability_pair<const NY: usize>(&self) -> Option<StateSpacePair<T, R, NY>> {
        if NY.checked_add(R).is_none_or(|needed| M < needed) {
            return None;
        }

        let mut c = [[T::zero(); R]; NY];
        for (out, row) in c.iter_mut().zip(&self.w) {
            *out = *row;
        }

        let (gram, cross) = shifted_normal_equations::<T, M, R, NY>(&self.w);
        let a = solve_symmetric(&gram, &cross)?;

        Some(StateSpacePair { a, c })
    }

    /// `P ← (P − g·hᵀ)/β`, then symmetrized, so that rounding does not make `P` drift away
    /// from symmetry.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
    )]
    fn update_inverse_correlation(&mut self, g: &[T; R], h: &[T; R]) {
        for (row, &gi) in self.p.iter_mut().zip(g) {
            for (x, &hj) in row.iter_mut().zip(h) {
                *x = (*x - gi * hj) / self.beta;
            }
        }

        let two = T::one() + T::one();
        let p = self.p;
        for (i, row) in self.p.iter_mut().enumerate() {
            for (x, column) in row.iter_mut().zip(&p) {
                if let Some(&mirror) = column.get(i) {
                    *x = (*x + mirror) / two;
                }
            }
        }
    }
}

/// `Γ↑ᵀ·Γ↑` and `Γ↑ᵀ·Γ↓` for the basis `w`, where `Γ↑` is `w` without its last `NY` rows and
/// `Γ↓` is `w` without its first `NY` rows.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn shifted_normal_equations<T: MatrixDataType, const M: usize, const R: usize, const NY: usize>(
    w: &[[T; R]; M],
) -> ([[T; R]; R], [[T; R]; R]) {
    let mut gram = [[T::zero(); R]; R];
    let mut cross = [[T::zero(); R]; R];
    for (up, down) in w.iter().zip(w.iter().skip(NY)) {
        for ((g_row, c_row), &ui) in gram.iter_mut().zip(cross.iter_mut()).zip(up) {
            for ((g, c), (&uj, &dj)) in g_row
                .iter_mut()
                .zip(c_row.iter_mut())
                .zip(up.iter().zip(down))
            {
                *g += ui * uj;
                *c += ui * dj;
            }
        }
    }

    (gram, cross)
}

/// `G⁻¹·B` for a symmetric positive-definite `G`, by minikalman's Cholesky inverse; `None`
/// if `G` is not positive definite.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn solve_symmetric<T: MatrixDataType, const R: usize>(
    g: &[[T; R]; R],
    b: &[[T; R]; R],
) -> Option<[[T; R]; R]> {
    let mut factor = *g;
    let mut inverse = [[T::zero(); R]; R];
    let mut factor_matrix = MatrixData::new_mut::<R, R, T>(factor.as_flattened_mut());
    if !factor_matrix.cholesky_decompose_lower() {
        return None;
    }

    factor_matrix.invert_l_cholesky(&mut MatrixData::new_mut::<R, R, T>(
        inverse.as_flattened_mut(),
    ));

    let mut out = [[T::zero(); R]; R];
    for (out_row, inv_row) in out.iter_mut().zip(&inverse) {
        for (&inv, b_row) in inv_row.iter().zip(b) {
            for (o, &x) in out_row.iter_mut().zip(b_row) {
                *o += inv * x;
            }
        }
    }

    Some(out)
}

/// The first `C` columns of the `ROWS` × `ROWS` identity: `1` where row equals column.
fn identity_rows<T: MatrixDataType, const ROWS: usize, const C: usize>() -> [[T; C]; ROWS] {
    let mut m = [[T::zero(); C]; ROWS];
    for (i, row) in m.iter_mut().enumerate() {
        if let Some(x) = row.get_mut(i) {
            *x = T::one();
        }
    }

    m
}

/// `W·y` for `W` (`M` × `R`).
fn multiply<T: MatrixDataType, const M: usize, const R: usize>(
    w: &[[T; R]; M],
    y: &[T; R],
) -> [T; M] {
    w.map(|row| dot(&row, y))
}

/// `Wᵀ·z` for `W` (`M` × `R`).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn transpose_multiply<T: MatrixDataType, const M: usize, const R: usize>(
    w: &[[T; R]; M],
    z: &[T; M],
) -> [T; R] {
    let mut out = [T::zero(); R];
    for (row, &zi) in w.iter().zip(z) {
        for (o, &x) in out.iter_mut().zip(row) {
            *o += x * zi;
        }
    }

    out
}

/// `aᵀ·b`.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "MatrixDataType has no checked operators; T defines overflow (see linalg docs)"
)]
fn dot<T: MatrixDataType, const N: usize>(a: &[T; N], b: &[T; N]) -> T {
    a.iter().zip(b).fold(T::zero(), |sum, (&x, &y)| sum + x * y)
}

/// `x > 0`, and `false` for NaN.
fn is_positive<T: MatrixDataType>(x: T) -> bool {
    matches!(
        x.partial_cmp(&T::zero()),
        Some(core::cmp::Ordering::Greater)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_settings() {
        assert!(Past::<f64, 2, 3>::try_new(0.99).is_none());
        assert!(Past::<f64, 3, 2>::try_new(0.0).is_none());
        assert!(Past::<f64, 3, 2>::try_new(1.5).is_none());
        let past = Past::<f64, 3, 2>::try_new(1.0).unwrap();
        assert_eq!(past.basis(), &[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]);
    }

    #[test]
    fn finds_a_fixed_subspace() {
        // z lies in the plane spanned by a and b.
        let (first, second) = ([1.0, 2.0, 0.0, 1.0], [0.0, 1.0, -1.0, 2.0]);
        let mut past = Past::<f64, 4, 2>::try_new(0.99).unwrap();
        let mut phase = 0.0_f64;
        for _ in 0..3000 {
            phase += 0.37;
            let (sine, cosine) = (phase.sin(), (1.7 * phase).cos());
            let z: [f64; 4] = core::array::from_fn(|i| sine * first[i] + cosine * second[i]);
            assert!(past.update(&z));
        }

        // Two normals of the plane: every basis vector must be orthogonal to both.
        let normals = [[-2.0, 1.0, 1.0, 0.0], [-1.0, 0.0, 2.0, 1.0]];
        for normal in normals {
            assert!(dot(&normal, &first).abs() < 1e-12 && dot(&normal, &second).abs() < 1e-12);
            for column in 0..2 {
                let w = past.basis().map(|row| row[column]);
                assert!(dot(&normal, &w).abs() < 1e-6, "{w:?} leaves the plane");
            }
        }

        // The two columns span the plane: they are near orthonormal.
        let (w0, w1) = (past.basis().map(|r| r[0]), past.basis().map(|r| r[1]));
        assert!((dot(&w0, &w0) - 1.0).abs() < 1e-3 && dot(&w0, &w1).abs() < 1e-3);
    }

    #[test]
    fn observability_pair_needs_enough_rows() {
        let past = Past::<f64, 2, 2>::try_new(1.0).unwrap();
        assert!(past.observability_pair::<1>().is_none());
        assert!(
            !Past::<f64, 2, 1>::try_new(1.0)
                .unwrap()
                .update(&[f64::NAN, 0.0])
        );
    }
}
