//! CPU reference for Qwen4Exp QSA and its output head. Functions operate on one token or pool
//! at a time, in ggml's feature-fast layout. Matrix products and reductions accumulate in f64.

use crate::dequant::{DequantError, QType};
use crate::{f16, ops};

pub const EMBED: usize = 2048;
pub const QUERY_HEADS: usize = 16;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const IDX_HEADS: usize = 4;
pub const IDX_DIM: usize = 128;
pub const POOL_SIZE: usize = 4;
pub const TOP_POOLS: usize = 512;
pub const VOCAB: usize = 248_320;
pub const RMS_EPS: f64 = 1e-6;
const ROPE_HALF: usize = 32;

/// Activation storage immediately before a projection. See `ggml_vk_should_use_mmvq` and
/// `ggml_vk_mul_mat` in `ggml-vulkan.cpp`.
#[derive(Debug, Clone, Copy)]
pub enum Activation {
    F32,
    F16,
    Bf16,
    Q8_1,
    Q8_1Rdna3,
}

/// One ggml matrix projection, with an explicit activation conversion for the kernel under test.
/// For example, the main Q/K/V and attention output weights use `QType::Q8_0`, the indexer
/// projections use `QType::Bf16`, and the language-model head uses `QType::Q6K`.
pub fn project(
    ty: QType,
    weights: &[u8],
    rows: usize,
    x: &[f32],
    activation: Activation,
) -> Result<Vec<f64>, DequantError> {
    let converted = match activation {
        Activation::F32 => return ops::matvec(ty, weights, x.len(), rows, x),
        Activation::F16 => x.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
        Activation::Bf16 => x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect(),
        Activation::Q8_1 => ops::q8_1_roundtrip(x),
        Activation::Q8_1Rdna3 => x
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(roundtrip_q8_1_rdna3)
            .collect(),
    };
    ops::matvec(ty, weights, x.len(), rows, &converted)
}

/// Split the interleaved projection into Q and raw gate, each with 16 contiguous heads.
/// See `qwen4exp.cpp`, `build_layer_attn`.
pub fn split_query_gate(projected: &[f32]) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(projected.len(), 2 * QUERY_HEADS * HEAD_DIM);
    let mut query = Vec::with_capacity(QUERY_HEADS * HEAD_DIM);
    let mut gate = Vec::with_capacity(query.capacity());
    for head in projected.as_chunks::<{ 2 * HEAD_DIM }>().0 {
        query.extend_from_slice(&head[..HEAD_DIM]);
        gate.extend_from_slice(&head[HEAD_DIM..]);
    }
    (query, gate)
}

/// RMS over each contiguous head followed by the shared per-feature gamma. The ggml graph
/// materializes an f32 RMS result before the multiply (`llama-graph.cpp`, `build_norm`).
pub fn rms_heads(x: &[f32], width: usize) -> Vec<f64> {
    assert!(width > 0 && x.len().is_multiple_of(width));
    x.chunks_exact(width)
        .flat_map(|row| ops::rms_norm(row, RMS_EPS))
        .collect()
}

/// ggml elementwise multiply with a repeating gamma vector.
pub fn apply_gamma(rms: &[f32], gamma: &[f32]) -> Vec<f64> {
    assert!(!gamma.is_empty() && rms.len().is_multiple_of(gamma.len()));
    rms.iter()
        .zip(gamma.iter().cycle())
        .map(|(&x, &w)| f64::from(x) * f64::from(w))
        .collect()
}

/// Positions ordered as time, height, width, extra. This is the text layout in
/// `llama-batch.cpp`, `llama_ubatch_add` and `llama-graph.cpp`, `llm_graph_input_pos::set_input`.
pub const fn text_position(pos: i32) -> [i32; 4] {
    [pos, pos, pos, 0]
}

/// Qwen4Exp's IMRoPE (64 features, sections [11,11,10,0], base 1e7). Pair j with j+32
/// and use axes t,h,w for the first 30 pairs, then t,h. Features beyond 64 pass through.
/// See `ggml-cpu/ops.cpp`, `ggml_mrope_cache_init` and the IMROPE case in
/// `ggml_compute_forward_rope_flt`. Use the shader's f32 power formula for the phase
/// (`rope_funcs.glsl`, `rope_mrope`), since f32 phase rounding matters at long positions.
#[allow(clippy::cast_precision_loss)]
pub fn imrope(x: &[f32], width: usize, position: [i32; 4]) -> Vec<f64> {
    assert!(width >= 2 * ROPE_HALF && x.len().is_multiple_of(width));
    let theta_scale = 1e7_f32.powf(-2.0 / 64.0);
    let phases: [(f64, f64); ROPE_HALF] = std::array::from_fn(|j| {
        let theta = position[j % 3] as f32 * theta_scale.powf(j as f32);
        let (sin, cos) = theta.sin_cos();
        (f64::from(sin), f64::from(cos))
    });
    let mut out: Vec<_> = x.iter().copied().map(f64::from).collect();
    for row in out.chunks_exact_mut(width) {
        for (j, &(sin, cos)) in phases.iter().enumerate() {
            let (a, b) = (row[j], row[j + ROPE_HALF]);
            row[j] = a * cos - b * sin;
            row[j + ROPE_HALF] = a * sin + b * cos;
        }
    }
    out
}

/// Normalized Sylvester transform used for Q/K (width 256) and V (width 64).
/// The same transform undoes the V rotation. See `llama-kv-cache.cpp`, `fill_hadamard`.
pub fn hadamard(x: &[f32], width: usize) -> Vec<f64> {
    assert!(width.is_power_of_two() && x.len().is_multiple_of(width));
    let scale = 1.0 / (width as f64).sqrt();
    x.chunks_exact(width)
        .flat_map(|row| {
            (0..width).map(move |i| {
                let sum: f64 = row
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        let v = f64::from(v);
                        if (i & j).count_ones() % 2 == 0 { v } else { -v }
                    })
                    .sum();
                sum * scale
            })
        })
        .collect()
}

/// Rounding of the portable CPU q8_0 reference or the captured RDNA 3 shader path.
#[derive(Debug, Clone, Copy)]
pub enum Q8Rounding {
    Cpu,
    Rdna3,
}

const Q8_MAX: f32 = 127.0;

fn roundtrip_q8_1_rdna3(block: &[f32; 32]) -> [f32; 32] {
    let amax = block.iter().fold(0.0f32, |max, &v| max.max(v.abs()));
    if amax == 0.0 {
        return [0.0; 32];
    }
    let scale = f16::from_f32(amax / Q8_MAX).to_f32();
    let inverse = amax.recip() * Q8_MAX;
    block.map(|v| (v * inverse).round_ties_even() * scale)
}

#[allow(clippy::cast_possible_truncation)] // rounded finite quants range from -127 to 127
fn quantize_block(block: &[f32; 32], rounding: Q8Rounding) -> [u8; 34] {
    let amax = block.iter().fold(0.0f32, |max, &v| max.max(v.abs()));
    let mut out = [0; 34];
    if amax == 0.0 {
        return out;
    }
    let scale = amax / Q8_MAX;
    let (stored, quants) = match rounding {
        Q8Rounding::Cpu => (
            f16::from_f32(scale),
            block.map(|v| (v * scale.recip()).round() as i8),
        ),
        Q8Rounding::Rdna3 => {
            // The capture rounds an exact positive scale midpoint down, consistent
            // with using the slightly low f32 reciprocal of 127 in shader arithmetic.
            let rounded = f16::from_f32(scale);
            let lower = f16::from_bits(rounded.to_bits().saturating_sub(1));
            let exact = f64::from(amax) / f64::from(Q8_MAX);
            let stored = if exact == rounded.to_f64().midpoint(lower.to_f64()) {
                lower
            } else {
                rounded
            };
            let inverse = amax.recip() * Q8_MAX;
            (stored, block.map(|v| (v * inverse).round_ties_even() as i8))
        }
    };
    out[..2].copy_from_slice(&stored.to_bits().to_le_bytes());
    for (out, quant) in out[2..].iter_mut().zip(quants) {
        *out = quant.to_ne_bytes()[0];
    }
    out
}

/// Pack ggml q8_0 blocks (little-endian f16 scale, then 32 signed bytes). See
/// `ggml-quants.c` (`quantize_row_q8_0_ref`) and `copy_to_quant.comp` (q8_0 `quantize`).
pub fn quantize_q8_0(row: &[f32], rounding: Q8Rounding) -> Vec<u8> {
    assert!(row.len().is_multiple_of(32));
    row.as_chunks::<32>()
        .0
        .iter()
        .flat_map(|block| quantize_block(block, rounding))
        .collect()
}

/// Scatter a q8_0 row, or a q8_0-aligned slice such as the pooled half of an indexer row.
/// The caller supplies the physical slot chosen by the ggml cache allocator.
pub fn write_q8_0(
    cache: &mut [u8],
    stride: usize,
    slot: usize,
    offset: usize,
    row: &[f32],
    rounding: Q8Rounding,
) {
    let packed = quantize_q8_0(row, rounding);
    assert!(offset + packed.len() <= stride && offset.is_multiple_of(34));
    let start = stride * slot + offset;
    cache[start..start + packed.len()].copy_from_slice(&packed);
}

/// Pool four already dequantized raw keys, in sequence order. The three additions are separate
/// f32 ggml nodes. The resulting row is normalized, weighted and rotated at the first key's
/// position, then written at the fourth member's slot (`qwen4exp.cpp`, `build_qsa_sel`).
pub fn pool_mean(rows: &[f32]) -> Vec<f32> {
    assert_eq!(rows.len(), POOL_SIZE * IDX_DIM);
    (0..IDX_DIM)
        .map(|i| ((rows[i] + rows[IDX_DIM + i]) + rows[2 * IDX_DIM + i] + rows[3 * IDX_DIM + i]) * 0.25)
        .collect()
}

/// Precision of the indexer's ReLU-weighted dot products.
#[derive(Debug, Clone, Copy)]
pub enum Indexer {
    /// Mathematical CPU op, `ggml_compute_forward_lightning_indexer` in `ggml-cpu/ops.cpp`.
    F32Inputs,
    /// Half inputs and accumulation in f32 (`lightning_indexer_cm1.comp`).
    CoopMat,
    /// Half inputs and half-precision vec4 dots (`lightning_indexer.comp`).
    Scalar,
}

fn half(v: f32) -> f64 {
    f64::from(f16::from_f32(v).to_f32())
}

/// Narrow a finite value once, since half::from_f64 can round through f32 on x86.
fn round_half(v: f64) -> f64 {
    let abs = v.abs();
    let near = f16::from_f64(abs);
    let n = near.to_f64();
    if n == abs || !n.is_finite() {
        return n.copysign(v);
    }
    let adj = if n < abs {
        f16::from_bits(near.to_bits() + 1)
    } else {
        f16::from_bits(near.to_bits() - 1)
    };
    let adj_value = adj.to_f64();
    if (abs - adj_value).abs() < (abs - n).abs() {
        adj_value.copysign(v)
    } else {
        n.copysign(v)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Scores for one query. Keys are contiguous pooled rows, including padding. The f16
/// pool mask marks invisible rows with negative infinity. See `build_qsa_sel` in
/// `qwen4exp.cpp` and `set_input_pool_mask` in `llama-memory-hybrid-idx.cpp`.
pub fn indexer_scores(query: &[f32], keys: &[f32], mask: &[f16], path: Indexer) -> Vec<f64> {
    assert_eq!(query.len(), IDX_DIM * IDX_HEADS);
    assert_eq!(keys.len(), mask.len() * IDX_DIM);
    let input = |v| match path {
        Indexer::F32Inputs => f64::from(v),
        Indexer::CoopMat | Indexer::Scalar => half(v),
    };
    let q: Vec<_> = query.iter().copied().map(input).collect();
    let weight = f64::from(1.0f32 / 128.0f32.sqrt());
    let mut scores = vec![f64::NEG_INFINITY; mask.len()];
    for ((out, key), bias) in scores.iter_mut().zip(keys.as_chunks::<IDX_DIM>().0).zip(mask) {
        if *bias == f16::NEG_INFINITY {
            continue;
        }
        let key = key.map(input);
        let score = q
            .as_chunks::<IDX_DIM>()
            .0
            .iter()
            .map(|head| {
                let score = match path {
                    Indexer::Scalar => head
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(key.as_chunks::<4>().0)
                        .map(|(a, b)| {
                            // The AMD Vulkan driver lowers the f16 vec4 dot to four
                            // rounded products followed by three left-to-right f16 adds.
                            let product = |i: usize| round_half(a[i] * b[i]);
                            let add = |a, b| round_half(a + b);
                            add(add(add(product(0), product(1)), product(2)), product(3))
                        })
                        .sum::<f64>(),
                    _ => dot(head, &key),
                };
                score.max(0.0) * weight
            })
            .sum::<f64>();
        *out = score + bias.to_f64();
    }
    scores
}

/// One TOP_K row. The ordering is only a deterministic choice for the reference. The Vulkan
/// radix shader can return the same set in any order (`topk_radix_select.comp`).
pub fn top_pools(scores: &[f32]) -> Vec<usize> {
    let mut picks = ops::argsort_desc(scores);
    picks.truncate(TOP_POOLS);
    picks
}

fn picked_cells(
    scores: &[f32],
    picks: &[usize],
    pools: &[[usize; POOL_SIZE]],
    tail: &[usize],
    n_kv: usize,
) -> impl Iterator<Item = usize> {
    picks
        .iter()
        .copied()
        .filter(|&p| scores[p] > f32::NEG_INFINITY)
        .flat_map(|p| pools[p])
        .chain(tail.iter().copied())
        .filter(move |&cell| cell < n_kv)
}

/// ggml TOP_K_MASK for QSA's zero-valued keep row (`ggml-cpu/ops.cpp`,
/// `ggml_compute_forward_top_k_mask`). Out-of-range cells and masked pools are skipped.
pub fn top_k_mask(
    scores: &[f32],
    picks: &[usize],
    pools: &[[usize; POOL_SIZE]],
    tail: &[usize],
    n_kv: usize,
) -> Vec<f16> {
    let mut mask = vec![f16::NEG_INFINITY; n_kv];
    for cell in picked_cells(scores, picks, pools, tail, n_kv) {
        mask[cell] = f16::ZERO;
    }
    mask
}

/// ggml TOP_K_CELLS: sorted unique physical cells padded with -1 (`ggml-cpu/ops.cpp`,
/// `ggml_compute_forward_top_k_cells`). QSA reserves three tail slots for every query.
pub fn top_k_cells(
    scores: &[f32],
    picks: &[usize],
    pools: &[[usize; POOL_SIZE]],
    tail: &[usize],
    n_kv: usize,
) -> Vec<i32> {
    assert!(tail.len() < POOL_SIZE);
    let mut cells: Vec<i32> = picked_cells(scores, picks, pools, tail, n_kv)
        .map(|cell| i32::try_from(cell).expect("ggml cell index fits in i32"))
        .collect();
    cells.sort_unstable();
    cells.dedup();
    cells.resize(picks.len() * POOL_SIZE + POOL_SIZE - 1, -1);
    cells
}

/// One query's ggml FLASH_ATTN_EXT mask. Cell-list entries below zero are padding.
#[derive(Debug, Clone, Copy)]
pub enum Selection<'a> {
    Mask(&'a [f16]),
    Cells(&'a [i32]),
}

/// Input/output rounding and normalization for `flash_attn_cm1.comp`.
#[derive(Debug, Clone, Copy)]
pub enum Attention {
    /// F64 reference of the mathematical QSA attention.
    F32Inputs,
    /// Half query, dequantized keys/values and exponentials. The KQ dot accumulates in
    /// f32, P*V uses half accumulation, and each 64-column tile forms a split-K partial.
    /// The reference models observed RDNA 3 rounding boundaries. Driver exponentials
    /// and half-accumulator rounding can select adjacent f16 values near a midpoint.
    CoopMat,
}

/// One query's GQA attention from rows of dequantized main K/V, laid out [256,2,n_kv].
/// A sink contributes only to the normalization. QSA supplies no sinks, ALiBi or softcap.
/// See `ggml_compute_forward_flash_attn_ext_f16_one_chunk` in `ggml-cpu/ops.cpp` and
/// `flash_attn_cm1.comp` for the optional shader rounding.
#[allow(clippy::cast_possible_truncation)] // explicit shader f32 rounding points
pub fn attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    selection: Selection<'_>,
    sinks: Option<&[f32]>,
    path: Attention,
) -> Vec<f64> {
    const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
    assert_eq!(query.len(), QUERY_HEADS * HEAD_DIM);
    assert_eq!(keys.len(), values.len());
    assert!(keys.len().is_multiple_of(KV_WIDTH));
    assert!(sinks.is_none_or(|s| s.len() == QUERY_HEADS));
    let rows: Vec<_> = match selection {
        Selection::Mask(mask) => mask
            .iter()
            .enumerate()
            .map(|(cell, bias)| Some((cell, bias.to_f64())).filter(|&(_, b)| b > f64::NEG_INFINITY))
            .collect(),
        Selection::Cells(cells) => cells
            .iter()
            .map(|&cell| usize::try_from(cell).ok().map(|i| (i, 0.0)))
            .collect(),
    };
    let half_inputs = matches!(path, Attention::CoopMat);
    let tile = if half_inputs { 64 } else { rows.len().max(1) };
    let head_start = |cell, kv_head| cell * KV_WIDTH + kv_head * HEAD_DIM;
    let mut out = vec![0.0; query.len()];
    for (h, (q, acc)) in query
        .as_chunks::<HEAD_DIM>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<HEAD_DIM>().0)
        .enumerate()
    {
        let kv_head = h / (QUERY_HEADS / KV_HEADS);
        let q: Vec<_> = q
            .iter()
            .map(|&v| {
                if half_inputs {
                    half(v / 16.0)
                } else {
                    f64::from(v) / 16.0
                }
            })
            .collect();
        let mut partials = Vec::new();
        for block in rows.chunks(tile) {
            let scores: Vec<_> = block
                .iter()
                .enumerate()
                .filter_map(|(column, &row)| row.map(|(cell, bias)| (column, cell, bias)))
                .map(|(column, cell, bias)| {
                    let start = head_start(cell, kv_head);
                    let k = &keys[start..start + HEAD_DIM];
                    let sum: f64 = if half_inputs {
                        q.as_chunks::<2>()
                            .0
                            .iter()
                            .zip(k.as_chunks::<2>().0)
                            .fold(0.0, |sum, (&[a, b], &[x, y])| {
                                f64::from((sum + a * half(x) + b * half(y)) as f32)
                            })
                    } else {
                        q.iter().zip(k).map(|(&a, &b)| a * f64::from(b)).sum()
                    };
                    (
                        column,
                        cell,
                        if half_inputs {
                            f64::from((sum + bias) as f32)
                        } else {
                            sum + bias
                        },
                    )
                })
                .collect();
            let mut max = scores
                .iter()
                .map(|&(_, _, s)| s)
                .fold(f64::NEG_INFINITY, f64::max);
            if scores.is_empty() {
                continue;
            }
            if half_inputs {
                // FATTN_KQ_MAX_OFFSET in flash_attn_base.glsl uses a truncated ln(2).
                #[allow(clippy::approx_constant)]
                const KQ_MAX_OFFSET: f32 = 3.0 * 0.6931;
                max = f64::from(max as f32 + KQ_MAX_OFFSET);
            }
            let mut sum = 0.0;
            let mut p_v = [0.0; HEAD_DIM];
            // P*V uses a half accumulator, unlike K*Q. On RDNA 3, the half WMMA
            // result rounds after adding two products. Masked columns contribute zero.
            for group in scores.chunk_by(|a, b| a.0 / 2 == b.0 / 2) {
                let mut products = [0.0; HEAD_DIM];
                for &(_, cell, score) in group {
                    let p = if half_inputs {
                        half(((score as f32 - max as f32) * std::f32::consts::LOG2_E).exp2())
                    } else {
                        (score - max).exp()
                    };
                    sum += p;
                    let start = head_start(cell, kv_head);
                    let v = &values[start..start + HEAD_DIM];
                    for (o, &v) in products.iter_mut().zip(v) {
                        *o += p * if half_inputs { half(v) } else { f64::from(v) };
                    }
                }
                for (out, product) in p_v.iter_mut().zip(products) {
                    *out += product;
                    if half_inputs {
                        *out = round_half(*out);
                    }
                }
            }
            partials.push((max, sum, p_v));
        }
        let sink = sinks.map_or(f64::NEG_INFINITY, |s| f64::from(s[h]));
        let max = partials.iter().map(|&(m, _, _)| m).fold(sink, f64::max);
        if max == f64::NEG_INFINITY {
            continue;
        }
        let mut sum = (sink - max).exp();
        for (m, l, p_v) in partials {
            let scale = (m - max).exp();
            sum += l * scale;
            for (out, v) in acc.iter_mut().zip(p_v) {
                *out += v * scale;
            }
        }
        for out in acc {
            *out /= sum;
        }
    }
    out
}

/// Sigmoid on each element of the separate attention gate (`qwen4exp.cpp`, `build_layer_attn`).
pub fn gate_sigmoid(gate: &[f32]) -> Vec<f64> {
    gate.iter().map(|&v| ops::sigmoid(f64::from(v))).collect()
}

/// Apply the already-sigmoided gate before the attention output projection.
pub fn apply_gate(attended: &[f32], sigmoid: &[f32]) -> Vec<f64> {
    assert_eq!(attended.len(), sigmoid.len());
    apply_gamma(attended, sigmoid)
}

/// Output HC mix's final step, ggml DSV4_HC_PRE in gated mode. The f32 input is four
/// RMS-normalized and gamma-weighted residual streams, and the gates are raw HC up logits.
/// This produces `result_norm` directly (`qwen4exp.cpp`, `build_hc_mix` and trunk head).
pub fn head_mix(normalized: &[f32], gate: &[f32]) -> Vec<f64> {
    crate::hc::gated_mix(normalized, gate)
}

/// Trunk logits from the output mix. RDNA3 disables Q6_K MMVQ even for batched matvec
/// (`ggml-vulkan.cpp`, `ggml_vk_should_use_mmvq`).
pub fn head_logits(weight: &[u8], result_norm: &[f32]) -> Result<Vec<f64>, DequantError> {
    assert_eq!(result_norm.len(), EMBED);
    project(QType::Q6K, weight, VOCAB, result_norm, Activation::F32)
}

/// Run the output-only HC mix and vocabulary projection for one token. The HC mix
/// emits `result_norm` directly, with no separate output norm or injection.
#[allow(clippy::cast_possible_truncation)] // result_norm is stored as f32 in ggml
pub fn output_head(
    hc: &crate::hc::Weights<'_>,
    output_weight: &[u8],
    residual: &[f32],
    n_outputs: usize,
) -> Result<Vec<f64>, DequantError> {
    assert!(hc.output_head && n_outputs > 0);
    let norm: Vec<_> = hc
        .mix(residual, n_outputs)?
        .mixed
        .into_iter()
        .map(|v| v as f32)
        .collect();
    head_logits(output_weight, &norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imrope_interleaves_axes_and_leaves_the_tail() {
        let mut x = [0.0; 128];
        x[0..3].fill(1.0);
        x[30..32].fill(1.0);
        x[64] = 2.0;
        let got = imrope(&x, 128, [0, 1, 0, 99]);
        assert_eq!(got[0], 1.0);
        assert!(got[33] > 0.5);
        assert_eq!(got[2], 1.0);
        assert_eq!(got[30], 1.0);
        assert!(got[63] > 0.0);
        assert_eq!(got[64], 2.0);
    }

    #[test]
    fn selectors_skip_masked_pools_and_out_of_range_cells() {
        let scores = [2.0, f32::NEG_INFINITY, 1.0];
        let picks = top_pools(&scores);
        let pools = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 8, 9, 10]];
        let mut want = vec![0, 1, 2, 3, 8, 9];
        want.resize(15, -1);
        assert_eq!(top_k_cells(&scores, &picks, &pools, &[9, 10], 10), want);
        let mask = top_k_mask(&scores, &picks, &pools, &[9, 10], 10);
        assert_eq!(
            mask,
            [f16::ZERO; 4]
                .into_iter()
                .chain([f16::NEG_INFINITY; 4])
                .chain([f16::ZERO; 2])
                .collect::<Vec<_>>(),
        );
    }

    #[test]
    fn attention_gqa_sinks_and_empty_mask() {
        let query = vec![0.0; QUERY_HEADS * HEAD_DIM];
        let keys = vec![0.0; KV_HEADS * HEAD_DIM];
        let mut values = vec![2.0; keys.len()];
        values[HEAD_DIM..].fill(6.0);
        let sinks = [0.0; QUERY_HEADS];
        let got = attention(
            &query,
            &keys,
            &values,
            Selection::Cells(&[0, -1]),
            Some(&sinks),
            Attention::F32Inputs,
        );
        assert_eq!(&got[..8 * HEAD_DIM], vec![1.0; 8 * HEAD_DIM]);
        assert_eq!(&got[8 * HEAD_DIM..], vec![3.0; 8 * HEAD_DIM]);
        let empty = attention(
            &query,
            &keys,
            &values,
            Selection::Mask(&[f16::NEG_INFINITY]),
            None,
            Attention::F32Inputs,
        );
        assert!(empty.iter().all(|&v| v == 0.0));
    }
}
