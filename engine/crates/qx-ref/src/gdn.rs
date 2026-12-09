//! CPU reference for the Qwen4Exp gated delta-net mixer.
//! See `llama.cpp/src/models/qwen4exp.cpp` (linear attention), `delta-net-base.cpp`,
//! and `ggml-cpu/ops.cpp` (`SSM_CONV` and `GATED_DELTA_NET`).

use crate::dequant::{DequantError, QType};
use crate::hc::{EPS, FEATURES, activate, f32_buffer, multiply, project};
use crate::{f16, ops};

pub const HEAD_DIM: usize = 128;
pub const KEY_HEADS: usize = 16;
pub const VALUE_HEADS: usize = 32;
pub const KEY_WIDTH: usize = HEAD_DIM * KEY_HEADS;
pub const VALUE_WIDTH: usize = HEAD_DIM * VALUE_HEADS;
pub const QKV_WIDTH: usize = 2 * KEY_WIDTH + VALUE_WIDTH;
pub const STATE_LEN: usize = VALUE_WIDTH * HEAD_DIM;
pub const CONV_HISTORY: usize = 3;
pub const CONV_TAPS: usize = CONV_HISTORY + 1;
const HEAD_SCALE: f64 = std::f64::consts::FRAC_1_SQRT_2 / 8.0;

/// One sequence's convolution window. `history` is time-major *within each channel*,
/// as in ggml's `[history_len, channels]` recurrent row. `input` is channel-first per token.
pub(crate) fn append_history(
    history: &[f32],
    input: &[f32],
    channels: usize,
    history_len: usize,
) -> Vec<f32> {
    assert_eq!(history.len(), channels * history_len);
    assert_eq!(input.len() % channels, 0);
    let tokens = input.len() / channels;
    let mut padded = Vec::with_capacity(channels * (history_len + tokens));
    for (c, past) in history.chunks_exact(history_len).enumerate() {
        padded.extend_from_slice(past);
        padded.extend(input.chunks_exact(channels).map(|token| token[c]));
    }
    padded
}

pub(crate) fn history_tail(padded: &[f32], tokens: usize, history_len: usize) -> Vec<f32> {
    padded
        .chunks_exact(tokens + history_len)
        .flat_map(|c| c[tokens..].iter().copied())
        .collect()
}

/// Prepend three tokens per channel to this sequence's QKV and retain the new tail.
pub fn conv_window(history: &[f32], qkv: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let padded = append_history(history, qkv, QKV_WIDTH, CONV_HISTORY);
    let next = history_tail(&padded, qkv.len() / QKV_WIDTH, CONV_HISTORY);
    (padded, next)
}

/// `SSM_CONV` depthwise causal convolution, before SiLU. Padded input and weights store
/// time/tap fastest, with weights `[4,8192]`. Output is `[8192,tokens]`.
pub fn conv_raw(padded: &[f32], weights: &[f32], tokens: usize) -> Vec<f64> {
    assert_eq!(padded.len(), (CONV_HISTORY + tokens) * QKV_WIDTH);
    assert_eq!(weights.len(), CONV_TAPS * QKV_WIDTH);
    let mut output = vec![0.0; tokens * QKV_WIDTH];
    for (c, (input, taps)) in padded
        .chunks_exact(CONV_HISTORY + tokens)
        .zip(weights.as_chunks::<CONV_TAPS>().0.iter())
        .enumerate()
    {
        for (t, window) in input.windows(CONV_TAPS).enumerate() {
            output[t * QKV_WIDTH + c] = dot(window, taps);
        }
    }
    output
}

/// The RMS intermediate in `build_l2_norm` (epsilon divided by the head width).
pub fn qk_rms(x: &[f32]) -> Vec<f64> {
    assert_eq!(x.len() % HEAD_DIM, 0);
    x.as_chunks::<HEAD_DIM>()
        .0
        .iter()
        .flat_map(|h| ops::rms_norm(h, EPS / 128.0))
        .collect()
}

/// Scale RMS-normalized Q or K by `1/sqrt(128)`, completing `build_l2_norm`.
pub fn qk_scale(rms: &[f32]) -> Vec<f64> {
    rms.iter().map(|&v| f64::from(v) * HEAD_SCALE).collect()
}

/// The alpha bias addition before softplus (`qwen4exp.cpp`, linear attention).
pub fn alpha_bias(alpha: &[f32], bias: &[f32]) -> Vec<f64> {
    assert_eq!(alpha.len(), VALUE_HEADS);
    assert_eq!(bias.len(), VALUE_HEADS);
    alpha
        .iter()
        .zip(bias)
        .map(|(&x, &b)| f64::from(x) + f64::from(b))
        .collect()
}

/// Normalized Q/K, convolved V, sigmoid beta, and log decay of one token.
#[derive(Debug, Clone, Copy)]
pub struct DeltaInput<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub beta: &'a [f32],
    pub log_decay: &'a [f32],
}

/// Readout and new recurrent state for one token.
#[derive(Debug)]
pub struct DeltaStep {
    pub output: Vec<f64>,
    pub state: Vec<f64>,
}

/// `GATED_DELTA_NET` update. The persistent matrix's ggml shape is `[128,128,32]`,
/// ordered key-coordinate, value-coordinate, value-head. Each value head reads Q/K
/// from `h % 16`; the readout uses the updated matrix. See `ggml-cpu/ops.cpp`.
pub fn state_update(state: &[f32], input: DeltaInput<'_>) -> DeltaStep {
    assert_eq!(state.len(), STATE_LEN);
    assert_eq!(input.q.len(), KEY_WIDTH);
    assert_eq!(input.k.len(), KEY_WIDTH);
    assert_eq!(input.v.len(), VALUE_WIDTH);
    assert_eq!(input.beta.len(), VALUE_HEADS);
    assert_eq!(input.log_decay.len(), VALUE_HEADS);
    let mut updated = vec![0.0; STATE_LEN];
    let mut output = vec![0.0; VALUE_WIDTH];
    for h in 0..VALUE_HEADS {
        let qk = (h % KEY_HEADS) * HEAD_DIM;
        let q = &input.q[qk..qk + HEAD_DIM];
        let k = &input.k[qk..qk + HEAD_DIM];
        let decay = f64::from(input.log_decay[h]).exp();
        let beta = f64::from(input.beta[h]);
        for (j, out) in output.iter_mut().enumerate().skip(h * HEAD_DIM).take(HEAD_DIM) {
            let start = j * HEAD_DIM;
            let old = &state[start..start + HEAD_DIM];
            let next = &mut updated[start..start + HEAD_DIM];
            let prediction = decay * dot(old, k);
            let delta = beta * (f64::from(input.v[j]) - prediction);
            let mut readout = 0.0;
            for (((s, &old), &k), &q) in next.iter_mut().zip(old).zip(k).zip(q) {
                *s = decay * f64::from(old) + delta * f64::from(k);
                readout += *s * f64::from(q);
            }
            *out = readout * HEAD_SCALE;
        }
    }
    DeltaStep {
        output,
        state: updated,
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum()
}

/// RMS over each value head before the learned weight and the z gate.
pub fn output_rms(x: &[f32]) -> Vec<f64> {
    assert_eq!(x.len() % HEAD_DIM, 0);
    x.as_chunks::<HEAD_DIM>()
        .0
        .iter()
        .flat_map(|h| ops::rms_norm(h, EPS))
        .collect()
}

/// Broadcast the learned RMS weight to each value head.
pub fn output_gamma(norm: &[f32], gamma: &[f32]) -> Vec<f64> {
    assert_eq!(gamma.len(), HEAD_DIM);
    assert_eq!(norm.len() % HEAD_DIM, 0);
    norm.as_chunks::<HEAD_DIM>()
        .0
        .iter()
        .flat_map(|h| multiply(h, gamma))
        .collect()
}

/// Fixed-layout weights for a Qwen4Exp GDN trunk layer.
#[derive(Debug)]
pub struct Weights<'a> {
    pub qkvz: &'a [u8],
    pub beta_alpha: &'a [u8],
    pub conv: &'a [f32],
    pub dt_bias: &'a [f32],
    pub a: &'a [f32],
    pub norm: &'a [f32],
    pub out: &'a [u8],
}

/// Layer output for one sequence, with the two updated recurrent buffers.
#[derive(Debug)]
pub struct Forward {
    pub output: Vec<f64>,
    pub state: Vec<f32>,
    pub history: Vec<f32>,
}

impl Weights<'_> {
    /// Q5_K projection with RDNA 3's Q8_1 activation rounding and affine-min correction.
    pub fn qkvz(&self, x: &[f32]) -> Result<Vec<f64>, DequantError> {
        assert_eq!(x.len(), FEATURES);
        let mut y = project(QType::Q5K, self.qkvz, QKV_WIDTH + VALUE_WIDTH, x, true)?;
        q5k_mmvq_adjust_min(self.qkvz, x, &mut y);
        Ok(y)
    }

    /// Q8_0 beta/alpha projection: f32 activation in decode and Q8_1 for a batch.
    pub fn beta_alpha(&self, x: &[f32], n_tokens: usize) -> Result<Vec<f64>, DequantError> {
        assert_eq!(x.len(), FEATURES);
        project(QType::Q8_0, self.beta_alpha, 2 * VALUE_HEADS, x, n_tokens > 1)
    }

    /// Q8_0 output projection: f32 activation in decode and Q8_1 for a batch.
    pub fn out(&self, x: &[f32], n_tokens: usize) -> Result<Vec<f64>, DequantError> {
        assert_eq!(x.len(), VALUE_WIDTH);
        project(QType::Q8_0, self.out, FEATURES, x, n_tokens > 1)
    }

    /// Run one sequence after attention HC mix. `n_tokens` is the physical microbatch
    /// size across sequences for matmul dispatch. Pass each sequence's state and history separately.
    pub fn forward(
        &self,
        x: &[f32],
        history: &[f32],
        state: &[f32],
        n_tokens: usize,
    ) -> Result<Forward, DequantError> {
        assert_eq!(x.len() % FEATURES, 0);
        assert_eq!(state.len(), STATE_LEN);
        let len = x.len() / FEATURES;
        let qkvz: Vec<_> = x
            .as_chunks::<FEATURES>()
            .0
            .iter()
            .map(|x| self.qkvz(x).map(f32_buffer))
            .collect::<Result<_, _>>()?;
        let qkv: Vec<_> = qkvz.iter().flat_map(|v| v[..QKV_WIDTH].iter().copied()).collect();
        let (padded, history) = conv_window(history, &qkv);
        let conv = f32_buffer(activate(
            &f32_buffer(conv_raw(&padded, self.conv, len)),
            ops::silu,
        ));
        let mut state = state.to_vec();
        let mut output = Vec::with_capacity(x.len());
        for ((x, qkv), qkvz) in x
            .as_chunks::<FEATURES>()
            .0
            .iter()
            .zip(conv.as_chunks::<QKV_WIDTH>().0.iter())
            .zip(&qkvz)
        {
            let ba = f32_buffer(self.beta_alpha(x, n_tokens)?);
            let (beta, alpha) = ba.split_at(VALUE_HEADS);
            let alpha = f32_buffer(alpha_bias(alpha, self.dt_bias));
            let beta = f32_buffer(activate(beta, ops::sigmoid));
            let gate = f32_buffer(multiply(&f32_buffer(activate(&alpha, ops::softplus)), self.a));
            let (q, kv) = qkv.split_at(KEY_WIDTH);
            let (k, v) = kv.split_at(KEY_WIDTH);
            let q = f32_buffer(qk_scale(&f32_buffer(qk_rms(q))));
            let k = f32_buffer(qk_scale(&f32_buffer(qk_rms(k))));
            let step = state_update(
                &state,
                DeltaInput {
                    q: &q,
                    k: &k,
                    v,
                    beta: &beta,
                    log_decay: &gate,
                },
            );
            state = f32_buffer(step.state);
            let norm = f32_buffer(output_rms(&f32_buffer(step.output)));
            let norm = f32_buffer(output_gamma(&norm, self.norm));
            let z = f32_buffer(activate(&qkvz[QKV_WIDTH..], ops::sigmoid));
            output.extend(self.out(&f32_buffer(multiply(&norm, &z)), n_tokens)?);
        }
        Ok(Forward {
            output,
            state,
            history,
        })
    }
}

// mul_mat_vecq_funcs.glsl applies the affine offset to q8_1's independently rounded
// f16 sum, not the sum of the dequantized activations produced by q8_1_roundtrip.
fn q5k_mmvq_adjust_min(weights: &[u8], x: &[f32], output: &mut [f64]) {
    let corrections: Vec<_> = x
        .as_chunks::<32>()
        .0
        .iter()
        .map(|x| {
            let d = x.iter().fold(0.0f32, |max, &v| max.max(v.abs())) / 127.0;
            let inv = if d == 0.0 { 0.0 } else { d.recip() };
            let sum: f32 = x.iter().map(|v| (v * inv).round()).sum();
            let stored_sum = f16::from_f32(d * sum).to_f32();
            let rounded_scale = f16::from_f32(d).to_f32();
            f64::from(rounded_scale) * f64::from(sum) - f64::from(stored_sum)
        })
        .collect();
    let row_bytes = x.len() / 256 * 176;
    for (y, row) in output.iter_mut().zip(weights.chunks_exact(row_bytes)) {
        for (block, corr) in row
            .as_chunks::<176>()
            .0
            .iter()
            .zip(corrections.as_chunks::<8>().0.iter())
        {
            let dmin = f64::from(f16::from_le_bytes([block[2], block[3]]).to_f32());
            let scales = &block[4..16];
            for (g, &corr) in corr.iter().enumerate() {
                let min = if g < 4 {
                    scales[g + 4] & 63
                } else {
                    (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4)
                };
                *y += dmin * f64::from(min) * corr;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_uses_updated_state_and_wraps_value_head_to_key_head() {
        let mut q = vec![0.0; KEY_WIDTH];
        let mut k = vec![0.0; KEY_WIDTH];
        let mut v = vec![0.0; VALUE_WIDTH];
        let mut state = vec![0.0; STATE_LEN];
        let beta = [0.5; VALUE_HEADS];
        let decay = [0.0; VALUE_HEADS];
        let j = KEY_HEADS * HEAD_DIM + 2;
        q[3] = 0.25;
        k[3] = 0.5;
        v[j] = 2.0;
        state[j * HEAD_DIM + 3] = 2.0;
        let next = state_update(
            &state,
            DeltaInput {
                q: &q,
                k: &k,
                v: &v,
                beta: &beta,
                log_decay: &decay,
            },
        );
        assert_eq!(next.state[j * HEAD_DIM + 3], 2.25);
        assert_eq!(next.output[j], 2.25 * 0.25 * HEAD_SCALE);
    }
}
