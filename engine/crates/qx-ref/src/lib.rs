//! `qx-ref`: safe-Rust CPU reference implementations used as test oracles for GPU kernels.
//!
//! Rules: no `unsafe`, no performance tricks, accumulate in `f64`, and mirror the kernel's
//! *mathematical* definition (not its reduction order). Kernels are checked against these with
//! [`compare`] using the tolerances in `engine/PLAN.md` §5.
//! [`dequant`] follows ggml's `f32` dequantization arithmetic for bitwise comparison.

pub mod dequant;
pub mod gdn;
pub mod hc;
pub mod ops;
pub mod ple;
pub mod qsa;

pub use half::f16;

/// `c[i] = a[i] + alpha * b[i]` (reference for `vec_add`).
pub fn vec_add(a: &[f32], b: &[f32], alpha: f32) -> Vec<f64> {
    assert_eq!(a.len(), b.len(), "vec_add: length mismatch");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) + f64::from(alpha) * f64::from(y))
        .collect()
}

/// `C[m,n] = A[m,k] * B[k,n]`, all row-major, f16 inputs, f64 accumulation
/// (reference for `coopmat_gemm_f16`).
pub fn gemm_f16(a: &[f16], b: &[f16], m: usize, n: usize, k: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * k, "gemm_f16: A is not m*k");
    assert_eq!(b.len(), k * n, "gemm_f16: B is not k*n");
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = f64::from(a[i * k + p].to_f32());
            for j in 0..n {
                c[i * n + j] += av * f64::from(b[p * n + j].to_f32());
            }
        }
    }
    c
}

/// Error statistics of a GPU result against a reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorStats {
    pub len: usize,
    pub max_abs: f64,
    /// Max of `|got - want| / max(|want|, tiny)`.
    pub max_rel: f64,
    pub mean_abs: f64,
    /// Index of the worst element by `|got - want| - (atol + rtol * |want|)` (tolerance slack).
    pub worst: usize,
    /// Number of elements outside `atol + rtol * |want|`.
    pub failures: usize,
    pub non_finite: usize,
}

/// Compare `got` against `want` with an `atol + rtol * |want|` envelope per element.
pub fn compare(got: &[f32], want: &[f64], atol: f64, rtol: f64) -> ErrorStats {
    assert_eq!(got.len(), want.len(), "compare: length mismatch");
    let mut s = ErrorStats {
        len: got.len(),
        max_abs: 0.0,
        max_rel: 0.0,
        mean_abs: 0.0,
        worst: 0,
        failures: 0,
        non_finite: 0,
    };
    let mut worst_slack = f64::NEG_INFINITY;
    let mut sum = 0.0;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let g = f64::from(g);
        if !g.is_finite() {
            s.non_finite += 1;
            s.failures += 1;
            continue;
        }
        let abs = (g - w).abs();
        let rel = abs / w.abs().max(1e-30);
        let slack = abs - (atol + rtol * w.abs());
        sum += abs;
        s.max_abs = s.max_abs.max(abs);
        s.max_rel = s.max_rel.max(rel);
        if slack > 0.0 {
            s.failures += 1;
        }
        if slack > worst_slack {
            worst_slack = slack;
            s.worst = i;
        }
    }
    s.mean_abs = if got.is_empty() {
        0.0
    } else {
        sum / got.len() as f64
    };
    s
}

impl ErrorStats {
    /// Panic with a readable report if any element is out of tolerance.
    #[track_caller]
    pub fn assert_ok(&self, what: &str, got: &[f32], want: &[f64]) {
        assert!(
            self.failures == 0,
            "{what}: {} / {} elements out of tolerance ({} non-finite); max_abs {:.3e}, max_rel {:.3e}, \
             mean_abs {:.3e}; worst [{}] got {} want {}",
            self.failures,
            self.len,
            self.non_finite,
            self.max_abs,
            self.max_rel,
            self.mean_abs,
            self.worst,
            got.get(self.worst).copied().unwrap_or(f32::NAN),
            want.get(self.worst).copied().unwrap_or(f64::NAN),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_matches_hand_computed_2x2() {
        let h = |v: f32| f16::from_f32(v);
        let a = [h(1.0), h(2.0), h(3.0), h(4.0)];
        let b = [h(5.0), h(6.0), h(7.0), h(8.0)];
        assert_eq!(gemm_f16(&a, &b, 2, 2, 2), vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn compare_flags_out_of_tolerance_and_nan() {
        let s = compare(&[1.0, 2.5, f32::NAN], &[1.0, 2.0, 3.0], 1e-6, 1e-3);
        assert_eq!(s.failures, 2);
        assert_eq!(s.non_finite, 1);
        assert_eq!(s.worst, 1);
    }

    #[test]
    fn vec_add_reference() {
        assert_eq!(vec_add(&[1.0, 2.0], &[3.0, 4.0], 0.5), vec![2.5, 4.0]);
    }
}
