//! CPU reference for Qwen4Exp hyper-connections in ggml stream-major order.
//! See `llama.cpp/src/models/qwen4exp.cpp`, `build_hc_mix` and `build_hc_combine`.

use crate::{dequant::DequantError, ops};

pub const FEATURES: usize = 2048;
pub const STREAMS: usize = 4;
pub const WIDE: usize = FEATURES * STREAMS;
pub const RANK: usize = 256;
pub const EPS: f64 = 1e-6;

/// Token-local stream RMS. Gamma, when applied separately, already includes the converter's 1+w.
pub fn stream_rms(x: &[f32]) -> Vec<f64> {
    assert_eq!(x.len(), WIDE);
    x.as_chunks::<FEATURES>()
        .0
        .iter()
        .flat_map(|s| ops::rms_norm(s, EPS))
        .collect()
}

/// `ggml_mul` with equal-shaped operands.
pub fn multiply(x: &[f32], y: &[f32]) -> Vec<f64> {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .collect()
}

/// `SCALE` by 1/4 on the whole down projection, including the injection rows.
pub fn down_scale(down: &[f32]) -> Vec<f64> {
    down.iter().map(|&v| f64::from(v) * 0.25).collect()
}

/// Gated `DSV4_HC_PRE`: take the mean of four independently gated, normalized streams.
pub fn gated_mix(norm: &[f32], gate: &[f32]) -> Vec<f64> {
    assert_eq!(norm.len(), WIDE);
    assert_eq!(gate.len(), WIDE);
    let mut mixed = vec![0.0; FEATURES];
    for (x, g) in norm
        .as_chunks::<FEATURES>()
        .0
        .iter()
        .zip(gate.as_chunks::<FEATURES>().0.iter())
    {
        for ((m, &x), &g) in mixed.iter_mut().zip(x).zip(g) {
            *m += f64::from(x) * ops::sigmoid(f64::from(g)) * 0.25;
        }
    }
    mixed
}

/// Scatter weights: twice the sigmoid of each stream's injection logit.
pub fn scatter_weights(inject: &[f32]) -> Vec<f64> {
    assert_eq!(inject.len(), STREAMS);
    inject.iter().map(|&v| 2.0 * ops::sigmoid(f64::from(v))).collect()
}

/// `DSV4_HC_POST` with identity residual mixing (`ggml-cpu/ops.cpp`, `compute_forward_dsv4_hc_post`).
pub fn scatter(residual: &[f32], block: &[f32], weights: &[f32]) -> Vec<f64> {
    assert_eq!(residual.len(), WIDE);
    assert_eq!(block.len(), FEATURES);
    assert_eq!(weights.len(), STREAMS);
    residual
        .as_chunks::<FEATURES>()
        .0
        .iter()
        .zip(weights)
        .flat_map(|(r, &w)| {
            r.iter()
                .zip(block)
                .map(move |(&r, &b)| f64::from(r) + f64::from(w) * f64::from(b))
        })
        .collect()
}

/// Apply injection and scatter the mixer or FFN result into the original four streams.
pub fn combine(residual: &[f32], block: &[f32], inject: &[f32]) -> Vec<f64> {
    scatter(residual, block, &f32_buffer(scatter_weights(inject)))
}

/// A Qwen4Exp trunk HC mix (260 down rows) or output head mix (256 down rows).
#[derive(Debug)]
pub struct Weights<'a> {
    pub gamma: &'a [f32],
    pub down: &'a [u8],
    pub up: &'a [u8],
    pub output_head: bool,
}

/// Mixed stream and, for the trunk, the injection logits to use in [`combine`].
#[derive(Debug)]
pub struct Mix {
    pub mixed: Vec<f64>,
    pub inject: Option<Vec<f32>>,
}

impl Weights<'_> {
    /// Down projection under RDNA 3's path selection. Q8_0 uses f32 for one column and for
    /// the special 260-row, two-column trunk case (`ggml_vk_should_use_mmvq`).
    pub fn down(&self, norm: &[f32], n_tokens: usize) -> Result<Vec<f64>, DequantError> {
        let rows = if self.output_head { RANK } else { RANK + STREAMS };
        let q8 = n_tokens > 1 && (self.output_head || n_tokens != 2);
        project(crate::dequant::QType::Q8_0, self.down, rows, norm, q8)
    }

    /// Up projection. Trunk Q6_K bypasses AMD's MMVQ for batches up to eight columns.
    /// Q8_0 uses MMVQ for multiple narrow columns. Wider batches take the Q8_1 GEMM
    /// path for both weights (`ggml_vk_should_use_mmvq` and `ggml_vk_mul_mat_q_f16`).
    pub fn up(&self, low: &[f32], n_tokens: usize) -> Result<Vec<f64>, DequantError> {
        use crate::dequant::QType;
        let ty = if self.output_head { QType::Q8_0 } else { QType::Q6K };
        project(
            ty,
            self.up,
            WIDE,
            low,
            n_tokens > 1 && (self.output_head || n_tokens > 8),
        )
    }

    /// Run one token's HC mix. `n_tokens` is the physical matrix's column count, which
    /// selects activation rounding even when evaluating the columns individually.
    pub fn mix(&self, x: &[f32], n_tokens: usize) -> Result<Mix, DequantError> {
        let norm = f32_buffer(multiply(&f32_buffer(stream_rms(x)), self.gamma));
        let down = f32_buffer(down_scale(&f32_buffer(self.down(&norm, n_tokens)?)));
        let low = f32_buffer(activate(&down[..RANK], ops::silu));
        let gate = f32_buffer(self.up(&low, n_tokens)?);
        Ok(Mix {
            mixed: gated_mix(&norm, &gate),
            inject: (!self.output_head).then(|| down[RANK..].to_vec()),
        })
    }
}

pub(crate) fn project(
    ty: crate::dequant::QType,
    weights: &[u8],
    rows: usize,
    x: &[f32],
    q8: bool,
) -> Result<Vec<f64>, DequantError> {
    if q8 {
        ops::matvec(ty, weights, x.len(), rows, &ops::q8_1_roundtrip(x))
    } else {
        ops::matvec(ty, weights, x.len(), rows, x)
    }
}

pub(crate) fn activate(x: &[f32], f: impl Fn(f64) -> f64) -> Vec<f64> {
    x.iter().map(|&v| f(f64::from(v))).collect()
}

// Each materialized ggml graph edge stores f32, even when the reference accumulates in f64.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn f32_buffer(x: Vec<f64>) -> Vec<f32> {
    x.into_iter().map(|v| v as f32).collect()
}
