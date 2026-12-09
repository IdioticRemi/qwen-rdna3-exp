//! Comparison metrics from `engine/PLAN.md` §5 (all computed in f64).

/// Cosine similarity; `1.0` for two all-zero vectors, `0.0` if exactly one is zero.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine: length mismatch");
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    match (na == 0.0, nb == 0.0) {
        (true, true) => 1.0,
        (true, false) | (false, true) => 0.0,
        _ => dot / (na.sqrt() * nb.sqrt()),
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let lse = max
        + logits
            .iter()
            .map(|&l| (f64::from(l) - max).exp())
            .sum::<f64>()
            .ln();
    logits.iter().map(|&l| f64::from(l) - lse).collect()
}

/// `KL(P_ref || P_got)` in nats for one row of logits.
pub fn kl_divergence(reference: &[f32], got: &[f32]) -> f64 {
    assert_eq!(reference.len(), got.len(), "kl_divergence: vocab mismatch");
    let (lp, lq) = (log_softmax(reference), log_softmax(got));
    lp.iter()
        .zip(&lq)
        .map(|(&p, &q)| if p.is_finite() { p.exp() * (p - q) } else { 0.0 })
        .sum::<f64>()
        .max(0.0)
}

/// Index of the largest logit (first on ties).
pub fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) },
        )
        .0
}

/// Per-row logit comparison over `rows` rows of `n_vocab` logits each.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitStats {
    pub rows: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    /// Fraction of rows whose argmax agrees.
    pub top1_agreement: f64,
}

pub fn compare_logits(reference: &[f32], got: &[f32], n_vocab: usize) -> LogitStats {
    assert!(n_vocab > 0 && reference.len() == got.len() && reference.len().is_multiple_of(n_vocab));
    let rows = reference.len() / n_vocab;
    let (mut sum, mut max, mut agree) = (0.0f64, 0.0f64, 0usize);
    for (r, g) in reference.chunks_exact(n_vocab).zip(got.chunks_exact(n_vocab)) {
        let kl = kl_divergence(r, g);
        sum += kl;
        max = max.max(kl);
        agree += usize::from(argmax(r) == argmax(g));
    }
    LogitStats {
        rows,
        mean_kl: sum / rows as f64,
        max_kl: max,
        top1_agreement: agree as f64 / rows as f64,
    }
}

/// Max absolute and max relative (`|d| / max(|ref|, floor)`) error.
pub fn max_errors(reference: &[f32], got: &[f32], rel_floor: f64) -> (f64, f64) {
    assert_eq!(reference.len(), got.len());
    reference
        .iter()
        .zip(got)
        .fold((0.0f64, 0.0f64), |(ma, mr), (&r, &g)| {
            let d = (f64::from(g) - f64::from(r)).abs();
            (ma.max(d), mr.max(d / f64::from(r).abs().max(rel_floor)))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kl_is_zero_for_identical_and_shift_invariant() {
        let a = [1.0f32, 2.0, 3.0, -4.0];
        let shifted: Vec<f32> = a.iter().map(|v| v + 10.0).collect();
        assert!(kl_divergence(&a, &a) < 1e-15);
        assert!(kl_divergence(&a, &shifted) < 1e-12);
    }

    #[test]
    fn kl_matches_closed_form_for_two_classes() {
        // P = softmax([0, 0]) = (0.5, 0.5); Q = softmax([0, ln 3]) = (0.25, 0.75)
        let kl = kl_divergence(&[0.0, 0.0], &[0.0, 3.0f32.ln()]);
        let want = 0.5 * (0.5f64 / 0.25).ln() + 0.5 * (0.5f64 / 0.75).ln();
        assert!((kl - want).abs() < 1e-7, "{kl} vs {want}");
    }

    #[test]
    fn logit_rows_and_cosine() {
        let r = [0.0f32, 5.0, 1.0, 9.0, 0.0, 0.0];
        let g = [0.0f32, 5.0, 1.0, 0.0, 9.0, 0.0];
        let s = compare_logits(&r, &g, 3);
        assert_eq!(s.rows, 2);
        assert_eq!(s.top1_agreement, 0.5);
        assert!((cosine(&[1.0, 0.0], &[0.0, 2.0])).abs() < 1e-12);
        assert!((cosine(&[1.0, 2.0], &[2.0, 4.0]) - 1.0).abs() < 1e-12);
    }
}
