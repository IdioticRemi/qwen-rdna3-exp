//! Workstream `opt`: prototype fused RDNA 3 n=1 decode kernels (Phase 3b candidates).
//!
//! Each wrapper mirrors the buffer validation and typed-push conventions of `ops/{hc_gdn,matvec,qsa}`.
//! Nothing here modifies the ported baseline; GPU verification and warm replay timing live in
//! `tests/opt_gpu.rs` (`#[ignore]`d until the GPU is free).

use anyhow::{Result, ensure};
use qx_kernels::{
    opt_gdn_mega_step as gdn_mega, opt_moe_down_shared_fuse as moe_down_fuse,
    opt_moe_router_q8 as moe_router_q8, opt_qsa_decode_attn_fwht_gate as qsa_decode_attn,
    opt_qsa_qkv_prep as qsa_qkv_prep,
};
use qx_vk::{BufRef, Gpu, Kernel, KernelOptions, Recorder};

const WAVE32: u32 = 32;
const WAVE64: u32 = 64;
const FEATURES: u32 = 2048;
const QKV_WIDTH: u32 = 8192;
const QKVZ_WIDTH: u32 = 12_288;
const GDN_HEAD_DIM: u32 = 128;
const GDN_VALUE_HEADS: u32 = 32;
const GDN_STATE_FLOATS: u32 = GDN_HEAD_DIM * GDN_HEAD_DIM * GDN_VALUE_HEADS;
const GDN_EPS: f32 = 1e-6;
const FFN_WIDTH: u32 = 512;
const EXPERTS: u32 = 256;
const SLOTS: u32 = 8;
const Q4K_BLOCK_BYTES: u64 = 144;
const Q80_BLOCK_BYTES: u64 = 34;
const Q81_X4_BYTES: u64 = 144;
const QSA_Q_HEADS: u32 = 16;
const QSA_KV_HEADS: u32 = 2;
const QSA_HEAD_DIM: u32 = 256;
const QSA_KV_BLOCKS_PER_CELL: u32 = QSA_KV_HEADS * (QSA_HEAD_DIM / 32); // 16
const MAX_CONTEXT: u32 = 1_048_576;

fn pinned_wave(wave: u32) -> KernelOptions {
    KernelOptions {
        spec: Vec::new(),
        subgroup_size: Some(wave),
        full_subgroups: true,
    }
}

fn require_bytes(buf: BufRef<'_>, bytes: u64, label: &str) -> Result<()> {
    ensure!(
        buf.size() >= bytes,
        "{label}: got {} bytes, need at least {bytes}",
        buf.size()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Prototype 1: Full GDN mixer step megakernel
// ---------------------------------------------------------------------------

/// Buffers for [`GdnMegaStep::record`].
#[derive(Clone, Copy, Debug)]
pub struct GdnMegaBuffers<'a> {
    /// `[12288]` f32 output of `attn_qkv_gate.weight * x` (`Q[2048] | K[2048] | V[4096] | Z[4096]`).
    pub qkvz: BufRef<'a>,
    /// `[4, 8192]` f32 `ssm_conv1d.weight`.
    pub conv_w: BufRef<'a>,
    /// `[4, 8192]` f32 race-free 4-slot conv ring buffer (zero-initialized before step 0).
    pub conv_ring: BufRef<'a>,
    /// `[64]` f32 output of `ssm_beta_alpha.weight * x` (`beta[32] | alpha[32]`).
    pub beta_alpha: BufRef<'a>,
    /// `[32]` f32 `ssm_dt.bias`.
    pub dt_bias: BufRef<'a>,
    /// `[32]` f32 `ssm_a`.
    pub ssm_a: BufRef<'a>,
    /// `[128]` f32 `ssm_norm.weight`.
    pub gamma: BufRef<'a>,
    /// `[128, 128, 32]` f32 recurrent state (updated in place).
    pub state: BufRef<'a>,
    /// Scratch holding `attn[4096]` + `done[32]` (`done` zeroed once at creation, auto-reset per step).
    pub scratch: BufRef<'a>,
    /// `[4096]` f32 normalized + z-gated output feeding `ssm_out.weight`.
    pub out_norm: BufRef<'a>,
}

/// Prototype 1: fuses `CONCAT` + `CPY` + `SSM_CONV_SILU` + `GDN_PRE_SCAN` + `RMS_NORM_MUL_SIGMOID`
/// into a single `[32, 1, 16]` Wave64 dispatch with a 4-slot conv ring buffer and lock-free
/// last-WG gated RMS norm.
#[derive(Debug)]
pub struct GdnMegaStep(Kernel);

impl GdnMegaStep {
    /// `4 * 8192` f32 elements (128 KiB per GDN layer; +32 KiB vs 3-slot history).
    pub const CONV_RING_BYTES: u64 = 4 * QKV_WIDTH as u64 * 4;
    /// `attn[4096]` (16 KiB) + `done[32]` (128 B).
    pub const SCRATCH_BYTES: u64 = (GDN_VALUE_HEADS * GDN_HEAD_DIM + GDN_VALUE_HEADS) as u64 * 4;

    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self(Kernel::new(gpu, &gdn_mega::META, &pinned_wave(WAVE64))?))
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        position: BufRef<'a>,
        b: GdnMegaBuffers<'a>,
    ) -> Result<()> {
        require_bytes(b.qkvz, u64::from(QKVZ_WIDTH) * 4, "gdn_mega qkvz")?;
        require_bytes(b.conv_w, 4 * u64::from(QKV_WIDTH) * 4, "gdn_mega conv_w")?;
        require_bytes(b.conv_ring, Self::CONV_RING_BYTES, "gdn_mega conv_ring")?;
        require_bytes(
            b.beta_alpha,
            2 * u64::from(GDN_VALUE_HEADS) * 4,
            "gdn_mega beta_alpha",
        )?;
        require_bytes(b.dt_bias, u64::from(GDN_VALUE_HEADS) * 4, "gdn_mega dt_bias")?;
        require_bytes(b.ssm_a, u64::from(GDN_VALUE_HEADS) * 4, "gdn_mega ssm_a")?;
        require_bytes(b.gamma, u64::from(GDN_HEAD_DIM) * 4, "gdn_mega gamma")?;
        require_bytes(b.state, u64::from(GDN_STATE_FLOATS) * 4, "gdn_mega state")?;
        require_bytes(b.scratch, Self::SCRATCH_BYTES, "gdn_mega scratch")?;
        require_bytes(
            b.out_norm,
            u64::from(GDN_VALUE_HEADS * GDN_HEAD_DIM) * 4,
            "gdn_mega out_norm",
        )?;
        require_bytes(position, 4, "gdn_mega position")?;
        let scale = 1.0 / (GDN_HEAD_DIM as f32).sqrt();
        let push = gdn_mega::Push {
            qk_eps: GDN_EPS / GDN_HEAD_DIM as f32,
            qk_scale: scale,
            norm_eps: GDN_EPS,
        };
        rec.dispatch_ranges(
            &self.0,
            &[
                b.qkvz,
                b.conv_w,
                b.conv_ring,
                b.beta_alpha,
                b.dt_bias,
                b.ssm_a,
                b.gamma,
                b.state,
                b.scratch,
                b.out_norm,
                position,
            ],
            &push,
            [GDN_VALUE_HEADS, 1, GDN_HEAD_DIM / 8],
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Prototype 2: MoE Router+Q8_1+SharedGate & Fused Routed+Shared Down
// ---------------------------------------------------------------------------

/// Buffers for [`MoeRouterQ8::record`].
#[derive(Clone, Copy, Debug)]
pub struct MoeRouterQ8Buffers<'a> {
    /// `[2048, 256]` f32 `ffn_gate_inp.weight`.
    pub router_w: BufRef<'a>,
    /// `[2048]` f32 FFN HC-mixed activation.
    pub x: BufRef<'a>,
    /// `[2048]` f32 `ffn_gate_inp_shexp.weight`.
    pub shared_gate_w: BufRef<'a>,
    /// `[8]` f32 normalized top-8 routing weights.
    pub route_weights: BufRef<'a>,
    /// `[8]` u32/i32 top-8 expert IDs.
    pub route_ids: BufRef<'a>,
    /// `2304` B `block_q8_1_x4` quantized `x` for `routed_glu`.
    pub x_q8_1: BufRef<'a>,
    /// `[1]` f32 precomputed `sigmoid(dot(shared_gate_w, x))`.
    pub shared_gate_out: BufRef<'a>,
    /// Scratch (`256` logits + `done_counter`, zeroed once at creation).
    pub scratch: BufRef<'a>,
}

/// Prototype 2A: 128-WG MoE router + top-8 + piggybacked `quantize_q8_1(x)` + `shared_gate` scalar.
#[derive(Debug)]
pub struct MoeRouterQ8(Kernel);

impl MoeRouterQ8 {
    pub const SCRATCH_BYTES: u64 = (EXPERTS + 16) as u64 * 4;
    pub const X_Q8_1_BYTES: u64 = (FEATURES / 128) as u64 * Q81_X4_BYTES; // 2304 B

    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self(Kernel::new(
            gpu,
            &moe_router_q8::META,
            &pinned_wave(WAVE64),
        )?))
    }

    pub fn record<'a>(&'a self, rec: &mut Recorder<'a>, b: MoeRouterQ8Buffers<'a>) -> Result<()> {
        require_bytes(
            b.router_w,
            u64::from(FEATURES * EXPERTS) * 4,
            "moe_router_q8 router_w",
        )?;
        require_bytes(b.x, u64::from(FEATURES) * 4, "moe_router_q8 x")?;
        require_bytes(
            b.shared_gate_w,
            u64::from(FEATURES) * 4,
            "moe_router_q8 shared_gate_w",
        )?;
        require_bytes(
            b.route_weights,
            u64::from(SLOTS) * 4,
            "moe_router_q8 route_weights",
        )?;
        require_bytes(b.route_ids, u64::from(SLOTS) * 4, "moe_router_q8 route_ids")?;
        require_bytes(b.x_q8_1, Self::X_Q8_1_BYTES, "moe_router_q8 x_q8_1")?;
        require_bytes(b.shared_gate_out, 4, "moe_router_q8 shared_gate_out")?;
        require_bytes(b.scratch, Self::SCRATCH_BYTES, "moe_router_q8 scratch")?;
        let push = moe_router_q8::Push {
            clamp_min: f32::from_bits(0x3880_0000), // 6.103515625e-5 (smallest normal f16)
            clamp_max: f32::INFINITY,
        };
        rec.dispatch_ranges(
            &self.0,
            &[
                b.router_w,
                b.x,
                b.shared_gate_w,
                b.route_weights,
                b.route_ids,
                b.x_q8_1,
                b.shared_gate_out,
                b.scratch,
            ],
            &push,
            [EXPERTS / 2, 1, 1],
        )?;
        Ok(())
    }
}

/// Buffers for [`MoeDownSharedFuse::record`].
#[derive(Clone, Copy, Debug)]
pub struct MoeDownSharedBuffers<'a> {
    /// `[512, m_rows, n_experts]` `Q4_K` `ffn_down_exps.weight`.
    pub routed_w: BufRef<'a>,
    /// `[512, 8]` f32 output of `routed_glu`.
    pub routed_x: BufRef<'a>,
    /// `[8]` i32 top-8 expert IDs. Out-of-range IDs are skipped.
    pub route_ids: BufRef<'a>,
    /// `[8]` f32 normalized top-8 routing weights.
    pub route_weights: BufRef<'a>,
    /// `[512, m_rows]` `Q8_0` `ffn_down_shexp.weight`.
    pub shared_w: BufRef<'a>,
    /// `[512]` f32 output of `shared_glu`.
    pub shared_x: BufRef<'a>,
    /// `[1]` f32 precomputed `sigmoid(dot(ffn_gate_inp_shexp, x))`.
    pub shared_gate: BufRef<'a>,
    /// `[m_rows]` f32 combined FFN output (`sum_s w_s * d_s + shared_gate * d_shared`).
    pub dst: BufRef<'a>,
}

/// Prototype 2B: Wave32 fused routed down (8x `Q4_K`, K=512) + sum-8 + shared down (`Q8_0`, K=512)
/// + shared gate mix in a single dispatch (eliminates 3 dispatches and `weighted[8, 2048]`).
#[derive(Debug)]
pub struct MoeDownSharedFuse(Kernel);

impl MoeDownSharedFuse {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self(Kernel::new(
            gpu,
            &moe_down_fuse::META,
            &pinned_wave(WAVE32),
        )?))
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        m_rows: u32,
        n_experts: u32,
        b: MoeDownSharedBuffers<'a>,
    ) -> Result<()> {
        ensure!(
            m_rows > 0 && m_rows.is_multiple_of(2) && n_experts > 0,
            "moe_down_shared_fuse requires positive even m_rows and n_experts > 0"
        );
        let q4k_row_bytes = u64::from(FFN_WIDTH / 256) * Q4K_BLOCK_BYTES;
        let q80_row_bytes = u64::from(FFN_WIDTH / 32) * Q80_BLOCK_BYTES;
        require_bytes(
            b.routed_w,
            q4k_row_bytes * u64::from(m_rows) * u64::from(n_experts),
            "moe_down_fuse routed_w",
        )?;
        require_bytes(
            b.routed_x,
            u64::from(FFN_WIDTH * SLOTS) * 4,
            "moe_down_fuse routed_x",
        )?;
        require_bytes(b.route_ids, u64::from(SLOTS) * 4, "moe_down_fuse route_ids")?;
        require_bytes(
            b.route_weights,
            u64::from(SLOTS) * 4,
            "moe_down_fuse route_weights",
        )?;
        require_bytes(
            b.shared_w,
            q80_row_bytes * u64::from(m_rows),
            "moe_down_fuse shared_w",
        )?;
        require_bytes(b.shared_x, u64::from(FFN_WIDTH) * 4, "moe_down_fuse shared_x")?;
        require_bytes(b.shared_gate, 4, "moe_down_fuse shared_gate")?;
        require_bytes(b.dst, u64::from(m_rows) * 4, "moe_down_fuse dst")?;
        rec.dispatch_ranges(
            &self.0,
            &[
                b.routed_w,
                b.routed_x,
                b.route_ids,
                b.route_weights,
                b.shared_w,
                b.shared_x,
                b.shared_gate,
                b.dst,
            ],
            &moe_down_fuse::Push { m_rows, n_experts },
            [m_rows / 2, 1, 1],
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Prototype 3: QSA Fused Q/K/V Prep + Direct Decode FlashAttention/FWHT/Gate
// ---------------------------------------------------------------------------

/// Buffers for [`QsaQkvPrep::record`].
#[derive(Clone, Copy, Debug)]
pub struct QsaQkvPrepBuffers<'a> {
    /// `[8192]` f32 output of `attn_q.weight * x` (16 interleaved `[Q[256] | gate[256]]` records).
    pub q_full: BufRef<'a>,
    /// `[512]` f32 output of `attn_k.weight * x`.
    pub k_proj: BufRef<'a>,
    /// `[512]` f32 output of `attn_v.weight * x`.
    pub v_proj: BufRef<'a>,
    /// `[256]` f32 `attn_q_norm.weight`.
    pub q_norm: BufRef<'a>,
    /// `[256]` f32 `attn_k_norm.weight`.
    pub k_norm: BufRef<'a>,
    /// `[4]` i32 IMRoPE position `[t, y, x, extra]`.
    pub pos: BufRef<'a>,
    /// `[1]` uvec2 (i64) physical KV cache cell index. Out-of-range indices skip writes.
    pub row_id: BufRef<'a>,
    /// `[4096]` f32 rotated Q output (`[256, 16]`).
    pub q_rot: BufRef<'a>,
    /// `[capacity * 16]` `Q8_0` blocks main K cache.
    pub k_cache: BufRef<'a>,
    /// `[capacity * 16]` `Q8_0` blocks main V cache.
    pub v_cache: BufRef<'a>,
}

/// Prototype 3A: 20-WG Wave64 fused Q/K/V prep (RMS + IMRoPE + FWHT + Q8_0 cache writes, 0 B LDS).
/// Replaces 9 dispatches per QSA layer.
#[derive(Debug)]
pub struct QsaQkvPrep(Kernel);

impl QsaQkvPrep {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self(Kernel::new(gpu, &qsa_qkv_prep::META, &pinned_wave(WAVE64))?))
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        capacity: u32,
        b: QsaQkvPrepBuffers<'a>,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_CONTEXT).contains(&capacity),
            "qsa_qkv_prep capacity out of range: {capacity}"
        );
        let kv_bytes = u64::from(capacity) * u64::from(QSA_KV_BLOCKS_PER_CELL) * Q80_BLOCK_BYTES;
        require_bytes(
            b.q_full,
            2 * u64::from(QSA_Q_HEADS * QSA_HEAD_DIM) * 4,
            "qsa_qkv_prep q_full",
        )?;
        require_bytes(
            b.k_proj,
            u64::from(QSA_KV_HEADS * QSA_HEAD_DIM) * 4,
            "qsa_qkv_prep k_proj",
        )?;
        require_bytes(
            b.v_proj,
            u64::from(QSA_KV_HEADS * QSA_HEAD_DIM) * 4,
            "qsa_qkv_prep v_proj",
        )?;
        require_bytes(b.q_norm, u64::from(QSA_HEAD_DIM) * 4, "qsa_qkv_prep q_norm")?;
        require_bytes(b.k_norm, u64::from(QSA_HEAD_DIM) * 4, "qsa_qkv_prep k_norm")?;
        require_bytes(b.pos, 16, "qsa_qkv_prep pos")?;
        require_bytes(b.row_id, 8, "qsa_qkv_prep row_id")?;
        require_bytes(
            b.q_rot,
            u64::from(QSA_Q_HEADS * QSA_HEAD_DIM) * 4,
            "qsa_qkv_prep q_rot",
        )?;
        require_bytes(b.k_cache, kv_bytes, "qsa_qkv_prep k_cache")?;
        require_bytes(b.v_cache, kv_bytes, "qsa_qkv_prep v_cache")?;
        let push = qsa_qkv_prep::Push {
            capacity,
            eps: GDN_EPS,
            theta_scale: 1e7_f32.powf(-2.0 / 64.0),
        };
        rec.dispatch_ranges(
            &self.0,
            &[
                b.q_full, b.k_proj, b.v_proj, b.q_norm, b.k_norm, b.pos, b.row_id, b.q_rot, b.k_cache,
                b.v_cache,
            ],
            &push,
            [QSA_Q_HEADS + 2 * QSA_KV_HEADS, 1, 1],
        )?;
        Ok(())
    }
}

/// Cell selection mode for [`QsaDecodeAttnFwhtGate::record`].
#[derive(Clone, Copy, Debug)]
pub enum QsaDecodeSelection<'a> {
    /// Exact short-context causal bypass (`pos < 2048`): attends over contiguous cells `0..n_cells`.
    DenseCausal { n_cells: u32 },
    /// Contiguous live cells, with the length loaded from the first u32 of this binding.
    DenseDynamic { live: BufRef<'a> },
    /// Long-context sparse cell list: attends over `cells[0..n_slots]`, skipping out-of-range indices and negative sentinels.
    CellList { cells: BufRef<'a>, n_slots: u32 },
}

/// Buffers for [`QsaDecodeAttnFwhtGate::record`].
#[derive(Clone, Copy, Debug)]
pub struct QsaDecodeAttnBuffers<'a> {
    /// `[4096]` f32 rotated Q from [`QsaQkvPrep`].
    pub q_rot: BufRef<'a>,
    /// `[capacity * 16]` `Q8_0` blocks main K cache.
    pub k_cache: BufRef<'a>,
    /// `[capacity * 16]` `Q8_0` blocks main V cache.
    pub v_cache: BufRef<'a>,
    /// `[8192]` f32 `Qcur_full` (gate read strided from second half of each 512-float head record).
    pub q_full: BufRef<'a>,
    /// `[4096]` f32 `inv_fwht64(attn_out) * sigmoid(gate)` feeding `attn_output.weight`.
    pub dst: BufRef<'a>,
}

/// Prototype 3B: direct n=1 QSA decode FlashAttention + in-register 64-pt inverse V FWHT + strided gate.
/// Replaces 6 dispatches (`FLASH_ATTN_EXT` + `split_k_reduce` + `CONT` + `SIGMOID` + `inv_FWHT` + `MUL`).
#[derive(Debug)]
pub struct QsaDecodeAttnFwhtGate(Kernel);

impl QsaDecodeAttnFwhtGate {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self(Kernel::new(
            gpu,
            &qsa_decode_attn::META,
            &pinned_wave(WAVE64),
        )?))
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        capacity: u32,
        selection: QsaDecodeSelection<'a>,
        b: QsaDecodeAttnBuffers<'a>,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_CONTEXT).contains(&capacity),
            "qsa_decode_attn capacity out of range: {capacity}"
        );
        let kv_bytes = u64::from(capacity) * u64::from(QSA_KV_BLOCKS_PER_CELL) * Q80_BLOCK_BYTES;
        require_bytes(
            b.q_rot,
            u64::from(QSA_Q_HEADS * QSA_HEAD_DIM) * 4,
            "qsa_decode_attn q_rot",
        )?;
        require_bytes(b.k_cache, kv_bytes, "qsa_decode_attn k_cache")?;
        require_bytes(b.v_cache, kv_bytes, "qsa_decode_attn v_cache")?;
        require_bytes(
            b.q_full,
            2 * u64::from(QSA_Q_HEADS * QSA_HEAD_DIM) * 4,
            "qsa_decode_attn q_full",
        )?;
        require_bytes(
            b.dst,
            u64::from(QSA_Q_HEADS * QSA_HEAD_DIM) * 4,
            "qsa_decode_attn dst",
        )?;

        let (n_cells, selection, cell_buf) = match selection {
            QsaDecodeSelection::DenseCausal { n_cells } => {
                ensure!(
                    n_cells <= capacity,
                    "dense causal n_cells ({n_cells}) exceeds capacity ({capacity})"
                );
                (n_cells, 0, b.q_rot)
            }
            QsaDecodeSelection::DenseDynamic { live } => {
                require_bytes(live, 4, "qsa_decode_attn live length")?;
                (0, 2, live)
            }
            QsaDecodeSelection::CellList { cells, n_slots } => {
                ensure!(n_slots > 0, "sparse cell list must be non-empty");
                require_bytes(cells, u64::from(n_slots) * 4, "qsa_decode_attn cell_list")?;
                (n_slots, 1, cells)
            }
        };
        let push = qsa_decode_attn::Push {
            n_cells,
            capacity,
            selection,
            scale: 1.0 / (QSA_HEAD_DIM as f32).sqrt(),
        };
        rec.dispatch_ranges(
            &self.0,
            &[b.q_rot, b.k_cache, b.v_cache, cell_buf, b.q_full, b.dst],
            &push,
            [QSA_Q_HEADS, 1, 1],
        )?;
        Ok(())
    }
}

/// CPU-side helper: verify 4-slot conv ring slot schedule matches 3-slot linear history shift.
pub fn ring_conv_slots(step: u32) -> ([usize; 3], usize) {
    let r = [
        ((step + 1) & 3) as usize,
        ((step + 2) & 3) as usize,
        ((step + 3) & 3) as usize,
    ];
    let w = (step & 3) as usize;
    (r, w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qx_ref::{gdn, ops, qsa};

    #[test]
    fn four_slot_conv_ring_is_race_free_and_matches_linear_history() {
        const CH: usize = 8;
        let mut ring = [[0.0f32; CH]; 4];
        let mut linear = [0.0f32; CH * 3]; // [3, CH] channel-major
        for step in 0..12u32 {
            let cur: [f32; CH] = std::array::from_fn(|c| (step as f32 + 1.0) * 10.0 + c as f32);
            let (reads, write) = ring_conv_slots(step);
            assert!(
                !reads.contains(&write),
                "step {step}: write slot {write} aliases read slots {reads:?}"
            );
            for (c, &cur_c) in cur.iter().enumerate() {
                let got_win = [ring[reads[0]][c], ring[reads[1]][c], ring[reads[2]][c], cur_c];
                let want_win = [linear[c * 3], linear[c * 3 + 1], linear[c * 3 + 2], cur_c];
                assert_eq!(got_win, want_win, "step {step} channel {c}");
                ring[write][c] = cur_c;
                linear[c * 3] = linear[c * 3 + 1];
                linear[c * 3 + 1] = linear[c * 3 + 2];
                linear[c * 3 + 2] = cur_c;
            }
        }
    }

    #[test]
    fn short_context_causal_bypass_matches_full_qsa_selector_for_pos_under_2048() {
        // For pos < 2048, live = pos + 1 has floor(live/4) <= 512 complete pools + live%4 tail cells.
        // Every live pool is selected by top_pools (TOP_POOLS = 512), so the mask equals 0..=pos.
        for pos in [0usize, 1, 3, 4, 32, 63, 255, 1023, 2047] {
            let live = pos + 1;
            let n_live_pools = live / qsa::POOL_SIZE;
            assert!(n_live_pools <= qsa::TOP_POOLS);
            let n_pool = n_live_pools.next_multiple_of(64).max(64);
            let n_kv = live.next_multiple_of(256).max(256);
            let scores: Vec<f32> = (0..n_pool)
                .map(|p| {
                    if p < n_live_pools {
                        (p as f32 * 0.37).sin()
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect();
            let pools: Vec<[usize; 4]> = (0..n_pool)
                .map(|p| [p * 4, p * 4 + 1, p * 4 + 2, p * 4 + 3])
                .collect();
            let tail: Vec<usize> = (0..(live % 4)).map(|i| pos - i).collect();
            let picks = qsa::top_pools(&scores);
            let mask = qsa::top_k_mask(&scores, &picks, &pools, &tail, n_kv);
            for (c, &m) in mask.iter().enumerate() {
                let expected = if c <= pos {
                    qx_ref::f16::ZERO
                } else {
                    qx_ref::f16::NEG_INFINITY
                };
                assert_eq!(m, expected, "pos={pos}, cell={c}");
            }
        }
    }

    #[test]
    fn moe_fused_down_shared_reference_matches_separate_ops() {
        // Check distributive equivalence: sum_s w_s * (W_s x_s) + g * (W_sh x_sh)
        let weights = [0.25f32, 0.15, 0.12, 0.11, 0.10, 0.09, 0.09, 0.09];
        let experts: [[f32; 4]; 8] =
            std::array::from_fn(|s| std::array::from_fn(|d| (s + 1) as f32 * (d as f32 - 1.5)));
        let shared = [0.5f32, -1.25, 0.75, 2.0];
        let gate_logit = 0.42f64;
        let gate = ops::sigmoid(gate_logit);
        let mut separate = [0.0f64; 4];
        for s in 0..8 {
            for d in 0..4 {
                separate[d] += f64::from(weights[s]) * f64::from(experts[s][d]);
            }
        }
        for d in 0..4 {
            separate[d] += gate * f64::from(shared[d]);
        }
        let mut fused = [0.0f64; 4];
        for d in 0..4 {
            let mut acc = 0.0f64;
            for s in 0..8 {
                acc += f64::from(weights[s]) * f64::from(experts[s][d]);
            }
            fused[d] = acc + gate * f64::from(shared[d]);
        }
        for d in 0..4 {
            assert!((separate[d] - fused[d]).abs() < 1e-12);
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn f64_to_f32(v: f64) -> f32 {
        v as f32
    }

    #[test]
    fn gdn_mega_reference_pipeline_is_consistent() {
        // Sanity check CPU composition of conv_window + conv_raw + silu + qk_rms/scale + state_update + output_rms/gamma/z.
        let history = vec![0.0f32; gdn::QKV_WIDTH * gdn::CONV_HISTORY];
        let qkvz: Vec<f32> = (0..QKVZ_WIDTH as usize)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let conv_w = vec![0.25f32; gdn::CONV_TAPS * gdn::QKV_WIDTH];
        let (padded, _next_hist) = gdn::conv_window(&history, &qkvz[..gdn::QKV_WIDTH]);
        let conv: Vec<f32> = gdn::conv_raw(&padded, &conv_w, 1)
            .into_iter()
            .map(|v| f64_to_f32(ops::silu(v)))
            .collect();
        let q: Vec<f32> = gdn::qk_scale(
            &gdn::qk_rms(&conv[..gdn::KEY_WIDTH])
                .into_iter()
                .map(f64_to_f32)
                .collect::<Vec<_>>(),
        )
        .into_iter()
        .map(f64_to_f32)
        .collect();
        let k: Vec<f32> = gdn::qk_scale(
            &gdn::qk_rms(&conv[gdn::KEY_WIDTH..2 * gdn::KEY_WIDTH])
                .into_iter()
                .map(f64_to_f32)
                .collect::<Vec<_>>(),
        )
        .into_iter()
        .map(f64_to_f32)
        .collect();
        let v = &conv[2 * gdn::KEY_WIDTH..];
        let beta = vec![0.5f32; gdn::VALUE_HEADS];
        let log_decay = vec![-0.1f32; gdn::VALUE_HEADS];
        let state = vec![0.0f32; gdn::STATE_LEN];
        let step = gdn::state_update(
            &state,
            gdn::DeltaInput {
                q: &q,
                k: &k,
                v,
                beta: &beta,
                log_decay: &log_decay,
            },
        );
        let out_f32: Vec<f32> = step.output.iter().copied().map(f64_to_f32).collect();
        let normed: Vec<f32> = gdn::output_rms(&out_f32).into_iter().map(f64_to_f32).collect();
        let gamma = vec![1.0f32; gdn::HEAD_DIM];
        let gated: Vec<f64> = gdn::output_gamma(&normed, &gamma)
            .into_iter()
            .zip(&qkvz[gdn::QKV_WIDTH..])
            .map(|(y, &z)| y * ops::sigmoid(f64::from(z)))
            .collect();
        assert_eq!(gated.len(), gdn::VALUE_WIDTH);
        assert!(gated.iter().all(|v| v.is_finite()));
    }
}
