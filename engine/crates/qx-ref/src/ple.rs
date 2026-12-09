//! CPU reference for Qwen4Exp Engram PLE.
//! See `llama.cpp/src/models/qwen4exp.cpp`, `llm_graph_input_qwen4exp_ple::set_input`
//! and `build_ple`. All convolutions below operate on one sequence at a time.

use crate::dequant::{DequantError, QType, dequantize_row};
use crate::gdn::{append_history, history_tail};
use crate::hc::{FEATURES, STREAMS, WIDE, activate, f32_buffer, multiply, project, stream_rms};
use crate::{f16, ops};
use half::bf16;

pub const CONV_TAPS: usize = 4;
pub const DILATION: usize = 3;
pub const CONV_HISTORY: usize = (CONV_TAPS - 1) * DILATION;

/// Values from the GGUF's `qwen4exp.ple.*` metadata. The number of orders is
/// `multipliers.len() - 1` (orders 2 through the configured n-gram size).
#[derive(Debug)]
pub struct HashConfig<'a> {
    pub multipliers: &'a [u64],
    pub heads_per_ngram: usize,
    pub head_offsets: &'a [u64],
    pub head_vocab_sizes: &'a [u64],
    pub eos: u32,
    pub image: Option<u32>,
}

impl HashConfig<'_> {
    /// Hash the current token and its predecessors into one ID per PLE head.
    /// Predecessors are newest first, already selected for this sequence by the caller.
    /// Supply `None` for a missing predecessor (or omit the missing tail), and for an
    /// embedding-only current position. This matches the wrapping uint64 hash in
    /// `llm_graph_input_qwen4exp_ple::set_input`.
    pub fn rows(&self, current: Option<u32>, predecessors: &[Option<u32>]) -> Vec<u64> {
        assert!(self.multipliers.len() >= 2 && self.heads_per_ngram > 0);
        let heads = (self.multipliers.len() - 1) * self.heads_per_ngram;
        assert_eq!(self.head_offsets.len(), heads);
        assert_eq!(self.head_vocab_sizes.len(), heads);
        let token = current.or(self.image.filter(|&v| v != 0)).unwrap_or(self.eos);
        let mut mixed = u64::from(token).wrapping_mul(self.multipliers[0]);
        let mut cut = false;
        let mut output = Vec::with_capacity(heads);
        for (i, &mul) in self.multipliers[1..].iter().enumerate() {
            let token = predecessors.get(i).copied().flatten().unwrap_or(self.eos);
            cut |= token == self.eos;
            mixed ^= u64::from(if cut { self.eos } else { token }).wrapping_mul(mul);
            let first = i * self.heads_per_ngram;
            for h in first..first + self.heads_per_ngram {
                output.push(self.head_offsets[h].wrapping_add(mixed % self.head_vocab_sizes[h]));
            }
        }
        output
    }
}

/// Gather from packed `per_layer_token_embd.weight`, preserving token/head/feature order as
/// in ggml `GET_ROWS`. Supports both the shard's IQ4_NL and the Q8_0 override.
/// The returned rows have `width` elements each.
pub fn gather(ty: QType, bytes: &[u8], width: usize, rows: &[u64]) -> Result<Vec<f32>, DequantError> {
    assert!(matches!(ty, QType::Iq4Nl | QType::Q8_0));
    assert!(width > 0 && width.is_multiple_of(ty.block_elems()));
    let row_bytes = width / ty.block_elems() * ty.block_bytes();
    assert!(bytes.len().is_multiple_of(row_bytes));
    let mut emb = vec![0.0; rows.len() * width];
    for (&row, dst) in rows.iter().zip(emb.chunks_exact_mut(width)) {
        let row = usize::try_from(row).expect("PLE row fits in usize");
        assert!(row < bytes.len() / row_bytes, "PLE row {row} out of bounds");
        dequantize_row(ty, &bytes[row * row_bytes..][..row_bytes], dst)?;
    }
    Ok(emb)
}

/// Scaled per-stream dot product after key/query RMS and gamma. See `build_ple`.
pub fn scores(key: &[f32], query: &[f32]) -> Vec<f64> {
    assert_eq!(key.len(), WIDE);
    assert_eq!(query.len(), WIDE);
    key.as_chunks::<FEATURES>()
        .0
        .iter()
        .zip(query.as_chunks::<FEATURES>().0.iter())
        .map(|(k, q)| {
            k.iter()
                .zip(q)
                .map(|(&k, &q)| f64::from(k) * f64::from(q))
                .sum::<f64>()
                / 2048.0_f64.sqrt()
        })
        .collect()
}

/// Signed square root with the Engram clamp. ggml `SGN` maps both zeros to zero.
pub fn signed_root(score: f64) -> f64 {
    if score == 0.0 {
        0.0
    } else {
        score.abs().max(1e-6).sqrt().copysign(score)
    }
}

/// Broadcast value across streams and apply one sigmoid gate per stream.
pub fn gated_value(value: &[f32], gate: &[f32]) -> Vec<f64> {
    assert_eq!(value.len(), FEATURES);
    assert_eq!(gate.len(), STREAMS);
    gate.iter()
        .flat_map(|&g| value.iter().map(move |&v| f64::from(v) * f64::from(g)))
        .collect()
}

/// Build the time-first concatenation consumed by `IM2COL` and return the new tail.
pub fn conv_window(history: &[f32], norm: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let padded = append_history(history, norm, WIDE, CONV_HISTORY);
    let tail = history_tail(&padded, norm.len() / WIDE, CONV_HISTORY);
    (padded, tail)
}

/// `IM2COL`: four f32 dilated taps at offsets -9, -6, -3 and 0, laid out as
/// `[4, tokens, 8192]`.
pub fn conv_taps(padded: &[f32], tokens: usize) -> Vec<f32> {
    assert_eq!(padded.len(), (CONV_HISTORY + tokens) * WIDE);
    let mut taps = Vec::with_capacity(CONV_TAPS * tokens * WIDE);
    for channel in padded.chunks_exact(CONV_HISTORY + tokens) {
        for window in channel.windows(CONV_HISTORY + 1) {
            taps.extend(window.iter().step_by(DILATION));
        }
    }
    taps
}

/// Depthwise matmul of the `IM2COL` taps and the f16 filter (widened by the caller).
/// Returns channel-major `[tokens,8192]` as at `MUL_MAT`, before permutation and SiLU.
/// The batched RDNA 3 F16-accumulator path (`ggml_vk_get_mul_mat_mat_f16acc`,
/// `mul_mm.comp`) matches rounding the first tap pair to f16 before adding the second.
/// The one-token F16×F32 matvec keeps the f32 activations.
pub fn conv_dot(taps: &[f32], weights: &[f32], tokens: usize) -> Vec<f64> {
    assert_eq!(taps.len(), CONV_TAPS * tokens * WIDE);
    assert_eq!(weights.len(), CONV_TAPS * WIDE);
    if tokens == 0 {
        return Vec::new();
    }
    taps.chunks_exact(CONV_TAPS * tokens)
        .zip(weights.as_chunks::<CONV_TAPS>().0.iter())
        .flat_map(|(channel, w)| {
            channel.as_chunks::<CONV_TAPS>().0.iter().map(move |x| {
                if tokens == 1 {
                    return x.iter().zip(w).map(|(&x, &w)| f64::from(x) * f64::from(w)).sum();
                }
                let product = |j| f16::from_f32(x[j]).to_f64() * f64::from(w[j]);
                let first = f16::from_f64(product(0) + product(1)).to_f64();
                f16::from_f64(first + product(2) + product(3)).to_f64()
            })
        })
        .collect()
}

/// Add the PLE update in ggml order, materializing `gated + conv` as f32 first.
pub fn residual(hidden: &[f32], gated: &[f32], conv: &[f32]) -> Vec<f64> {
    assert_eq!(hidden.len(), gated.len());
    assert_eq!(hidden.len(), conv.len());
    hidden
        .iter()
        .zip(gated)
        .zip(conv)
        .map(|((&x, &g), &c)| f64::from(x) + f64::from(g + c))
        .collect()
}

/// PLE's learned projections and grouped normalization/convolution weights.
#[derive(Debug)]
pub struct Weights<'a> {
    pub key: &'a [u8],
    pub value: &'a [u8],
    pub key_norm: &'a [f32],
    pub query_norm: &'a [f32],
    pub conv_norm: &'a [f32],
    pub conv: &'a [f32],
}

/// Updated wide residual and the convolution history for the next chunk.
#[derive(Debug)]
pub struct Forward {
    pub output: Vec<f64>,
    pub history: Vec<f32>,
}

impl Weights<'_> {
    /// PLE key projection with BF16 weights. RDNA 3 uses BF16 activations for GEMM
    /// above eight columns (`ggml_vk_mul_mat_b_type`) and f32 for the narrow matvec.
    pub fn key(&self, emb: &[f32], n_tokens: usize) -> Result<Vec<f64>, DequantError> {
        bf16_projection(self.key, WIDE, emb, n_tokens)
    }

    /// PLE value projection, using the same BF16/F32 selection as [`Self::key`].
    pub fn value(&self, emb: &[f32], n_tokens: usize) -> Result<Vec<f64>, DequantError> {
        bf16_projection(self.value, FEATURES, emb, n_tokens)
    }

    /// Run one sequence after the hashed row gather. `hidden` and `emb` are feature-first
    /// per token; `history` is time-first per channel. `n_tokens` is the physical
    /// microbatch size across sequences for projection dispatch.
    pub fn forward(
        &self,
        hidden: &[f32],
        emb: &[f32],
        history: &[f32],
        n_tokens: usize,
    ) -> Result<Forward, DequantError> {
        assert_eq!(emb.len() % FEATURES, 0);
        let tokens = emb.len() / FEATURES;
        assert_eq!(hidden.len(), tokens * WIDE);
        let mut gated = Vec::with_capacity(hidden.len());
        let mut normalized = Vec::with_capacity(hidden.len());
        for (hidden, emb) in hidden
            .as_chunks::<WIDE>()
            .0
            .iter()
            .zip(emb.as_chunks::<FEATURES>().0.iter())
        {
            let key = f32_buffer(self.key(emb, n_tokens)?);
            let value = f32_buffer(self.value(emb, n_tokens)?);
            let key = grouped_norm(&key, self.key_norm);
            let query = grouped_norm(hidden, self.query_norm);
            let gate = f32_buffer(activate(&f32_buffer(scores(&key, &query)), |s| {
                ops::sigmoid(signed_root(s))
            }));
            let value = f32_buffer(gated_value(&value, &gate));
            normalized.extend(grouped_norm(&value, self.conv_norm));
            gated.extend(value);
        }
        let (padded, history) = conv_window(history, &normalized);
        let raw = f32_buffer(conv_dot(&conv_taps(&padded, tokens), self.conv, tokens));
        let mut conv = vec![0.0; hidden.len()];
        for (c, channel) in raw.chunks(tokens.max(1)).enumerate() {
            for (t, &v) in channel.iter().enumerate() {
                conv[t * WIDE + c] = v;
            }
        }
        let conv = f32_buffer(activate(&conv, ops::silu));
        Ok(Forward {
            output: residual(hidden, &gated, &conv),
            history,
        })
    }
}

fn bf16_projection(
    weights: &[u8],
    rows: usize,
    emb: &[f32],
    n_tokens: usize,
) -> Result<Vec<f64>, DequantError> {
    assert_eq!(emb.len(), FEATURES);
    if n_tokens > 8 {
        let rounded: Vec<_> = emb.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        project(QType::Bf16, weights, rows, &rounded, false)
    } else {
        project(QType::Bf16, weights, rows, emb, false)
    }
}

fn grouped_norm(x: &[f32], gamma: &[f32]) -> Vec<f32> {
    f32_buffer(multiply(&f32_buffer(stream_rms(x)), gamma))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathers_shard_and_override_rows_in_requested_order() {
        for (ty, code, sign) in [(QType::Iq4Nl, 0x88, 1.0), (QType::Q8_0, 0xff, -1.0)] {
            let mut rows = Vec::new();
            for scale in [1.0, 2.0] {
                rows.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
                rows.extend(std::iter::repeat_n(code, ty.block_bytes() - 2));
            }
            let got = gather(ty, &rows, 32, &[1, 0, 1]).unwrap();
            assert_eq!(
                got,
                [vec![2.0 * sign; 32], vec![sign; 32], vec![2.0 * sign; 32]].concat()
            );
        }
    }

    #[test]
    fn hash_wraps_and_eos_cuts_predecessors_only() {
        let config = HashConfig {
            multipliers: &[u64::MAX, 7, 11],
            heads_per_ngram: 1,
            head_offsets: &[0, 17],
            head_vocab_sizes: &[17, 19],
            eos: 3,
            image: Some(5),
        };
        assert_eq!(config.rows(Some(3), &[Some(2), Some(1)]), [5, 26]);
        assert_eq!(
            config.rows(Some(2), &[Some(3), Some(8)]),
            config.rows(Some(2), &[])
        );
        assert_eq!(config.rows(None, &[]), config.rows(Some(5), &[]));
    }
}
