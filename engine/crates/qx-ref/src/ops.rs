//! Reference element-wise, reduction and matrix-vector ops with ggml's semantics.
//!
//! Inputs are `f32` (what the GPU produces/consumes), outputs are `f64`. Where ggml has a
//! semantic quirk (thresholds, clamps, tie-breaking), it is reproduced and cited.

use crate::dequant::{DequantError, QType, dequantize_row};

/// `1 / (1 + e^-x)`.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `x * sigmoid(x)` (ggml `ggml_silu_f32`).
pub fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// ggml `op_softplus`: `x` for `x > 20`, else `log1p(exp(x))` (`ggml-cpu/unary-ops.cpp:80`).
pub fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// ggml `SWIGLU`: `silu(gate) * up`.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f64> {
    assert_eq!(gate.len(), up.len(), "swiglu: length mismatch");
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| silu(f64::from(g)) * f64::from(u))
        .collect()
}

/// Numerically stable softmax of one row.
pub fn softmax(x: &[f32]) -> Vec<f64> {
    let max = x.iter().map(|&v| f64::from(v)).fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|&v| (f64::from(v) - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|v| v / sum).collect()
}

/// ggml `RMS_NORM` of one row: `x / sqrt(mean(x^2) + eps)` (no weight).
pub fn rms_norm(x: &[f32], eps: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n;
    let scale = 1.0 / (mean_sq + eps).sqrt();
    x.iter().map(|&v| f64::from(v) * scale).collect()
}

/// Indices sorted by descending value; ties keep the lower index first.
pub fn argsort_desc(x: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
    idx
}

/// MoE routing as in ggml `build_moe_ffn` with softmax gating and weight normalisation
/// (`llama-graph.cpp`): `probs = softmax(logits)`, take the top `k` ids, renormalise their
/// probabilities by their sum clamped to at least `6.103515625e-5` (smallest normal f16).
pub fn moe_route(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f64>) {
    let probs = softmax(logits);
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let ids: Vec<usize> = order.into_iter().take(k).collect();
    let w: Vec<f64> = ids.iter().map(|&i| probs[i]).collect();
    let sum = w.iter().sum::<f64>().max(6.103515625e-5);
    (ids, w.into_iter().map(|v| v / sum).collect())
}

/// Emulates the Vulkan `quantize_q8_1.comp` activation round trip used by quantized matvecs
/// (MMVQ): per 32-element block, `d = amax / 127`, `q = round(x * (1 / d))` as int8, and the
/// kernel later multiplies by `d` stored as **f16**. Returns `q * f32(f16(d))` per element.
pub fn q8_1_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for block in x.chunks(32) {
        let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let d_inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d16 = half::f16::from_f32(d).to_f32();
        out.extend(block.iter().map(|&v| (v * d_inv).round() * d16));
    }
    out
}

/// `y[r] = sum_c W[r, c] * x[c]` for a ggml weight with `ne = [k, m]` stored as `m` rows of `k`
/// elements in `ty`'s block layout (`w` holds exactly the `m` rows).
pub fn matvec(ty: QType, w: &[u8], k: usize, m: usize, x: &[f32]) -> Result<Vec<f64>, DequantError> {
    assert_eq!(
        x.len(),
        k,
        "matvec: x has {} elements, weight rows have {k}",
        x.len()
    );
    let row_bytes = k / ty.block_elems() * ty.block_bytes();
    assert_eq!(
        w.len(),
        row_bytes * m,
        "matvec: weight bytes do not match [{k}, {m}] of {ty:?}"
    );
    let mut row = vec![0.0f32; k];
    let mut y = Vec::with_capacity(m);
    for r in w.chunks_exact(row_bytes) {
        dequantize_row(ty, r, &mut row)?;
        y.push(
            row.iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum(),
        );
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activations_match_closed_forms() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-15);
        assert!((silu(1.0) - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-15);
        assert_eq!(softplus(25.0), 25.0);
        assert!((softplus(0.0) - 2f64.ln()).abs() < 1e-15);
        let s = softmax(&[1.0, 1.0, 1.0, 1.0]);
        assert!(s.iter().all(|&p| (p - 0.25).abs() < 1e-15));
        let n = rms_norm(&[3.0, 4.0], 0.0);
        assert!((n[0] - 3.0 / 12.5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn routing_picks_top_k_and_renormalises() {
        let (ids, w) = moe_route(&[0.0, 3.0, 1.0, 3.0, -2.0], 2);
        assert_eq!(ids, vec![1, 3]); // tie broken by lower index first
        assert!((w[0] - 0.5).abs() < 1e-12 && (w[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn matvec_f32_identity() {
        let w: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let y = matvec(QType::F32, &w, 2, 3, &[5.0, 7.0]).unwrap();
        assert_eq!(y, vec![5.0, 7.0, 31.0]);
    }
}
