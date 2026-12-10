use super::*;
use crate::ops::qsa::*;
use qx_kernels::qsa_get_rows as gather;
use qx_vk::{Kernel, KernelOptions};

pub const KV: u32 = 256;
const POOLS: u32 = 64;
const FA: &str =
    "FLASH_ATTN_EXT dst(256,16,1,1),  q(256,1,16,1),  k(256,256,2,1),  v(256,256,2,1),  m(256,1,1,1)";

pub(super) struct QsaWeights {
    raw_key: GpuTensor,
    idx_query: GpuTensor,
    idx_k_norm: GpuTensor,
    idx_q_norm: GpuTensor,
    full_query: GpuTensor,
    key: GpuTensor,
    value: GpuTensor,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
    out: GpuTensor,
    pub(super) index: Buffer,
    pub(super) k_cache: Buffer,
    pub(super) v_cache: Buffer,
}

impl QsaWeights {
    pub(super) fn upload(w: &mut Weights<'_>) -> Result<Self> {
        let index = device_buffer(w.gpu, u64::from(KV * 8 * 34))?;
        let k_cache = device_buffer(w.gpu, u64::from(KV * 16 * 34))?;
        let v_cache = device_buffer(w.gpu, u64::from(KV * 16 * 34))?;
        w.gpu.run(|r| {
            r.fill(&index, 0)?;
            r.fill(&k_cache, 0)?;
            r.fill(&v_cache, 0)
        })?;
        Ok(Self {
            raw_key: w.get("indexer.k_proj.weight")?,
            idx_query: w.get("indexer.q_proj.weight")?,
            idx_k_norm: w.get("indexer.k_norm.weight")?,
            idx_q_norm: w.get("indexer.q_norm.weight")?,
            full_query: w.get("attn_q.weight")?,
            key: w.get("attn_k.weight")?,
            value: w.get("attn_v.weight")?,
            q_norm: w.get("attn_q_norm.weight")?,
            k_norm: w.get("attn_k_norm.weight")?,
            out: w.get("attn_output.weight")?,
            index,
            k_cache,
            v_cache,
        })
    }
}

/// Coherent ReBAR inputs that vary per token and are shared by all QSA layers.
#[derive(Debug)]
pub struct Position {
    inputs: Buffer,
}

impl Position {
    pub fn new(gpu: &Gpu) -> qx_vk::Result<Self> {
        let inputs = Buffer::new(gpu, (10 * 256 + KV * 4).into(), MemoryKind::DeviceMapped)?;
        Ok(Self { inputs })
    }

    pub fn write(&self, pos: u32, token: u32) -> Result<()> {
        anyhow::ensure!(pos < KV, "short decode position {pos} exceeds capacity {KV}");
        let live = pos + 1;
        let complete = live.is_multiple_of(4);
        let pool_start = if complete { live - 4 } else { KV - 1 };
        let mut words = [0u32; 10 * 64 + KV as usize];
        words[0..4].copy_from_slice(&[pos, pos, pos, 0]);
        words[64..68].copy_from_slice(&[pool_start, pool_start, pool_start, 0]);
        words[128] = pos; // low word of the i64 cache row ID
        words[192] = if complete { pos } else { KV - 1 };
        let pool_members = if complete {
            [pool_start, pool_start + 1, pool_start + 2, pool_start + 3]
        } else {
            [KV - 1; 4]
        };
        words[256..260].copy_from_slice(&pool_members);
        for i in 0..POOLS {
            words[320 + i as usize] = if i < live / 4 { i * 4 + 3 } else { 0 };
        }
        let pool_mask: [u16; POOLS as usize] =
            std::array::from_fn(|i| if i < (live / 4) as usize { 0 } else { 0xfc00 });
        words[384..416].copy_from_slice(bytemuck::cast_slice(&pool_mask));
        for i in 0..3 {
            words[448 + i as usize] = if i < live % 4 { pos - i } else { KV };
        }
        words[512] = live;
        words[576] = token;
        for i in 0..KV {
            words[640 + i as usize] = i;
        }
        self.inputs.write(0, &words)?;
        Ok(())
    }

    pub(super) fn binding(&self, index: u32) -> BufRef<'_> {
        sub(&self.inputs, 64 * index, if index == 10 { KV } else { 64 })
    }
}

/// The dedicated-local history is laid out as paired raw/pooled Q8_0 blocks.
/// Replay the oracle's interleaving of QSA and indexer nodes. Each binding remains live for
/// the same graph consumers. The transfer fill substitute is identified in the log.
pub(super) struct Attention {
    ops: Qsa,
    flash: FlashAttention,
    opt_qkv: QsaQkvPrep,
    opt_attention: QsaDecodeAttnFwhtGate,
    raw_key: Dense,
    idx_query: Dense,
    query: Dense,
    key: Dense,
    value: Dense,
    out: Dense,
    norm128: RmsNorm,
    norm256: RmsNorm,
    concat: Concat,
    cont: UnaryKernel,
    strided_copy: UnaryKernel,
    add: BinaryKernel,
    pool_sum: MultiAdd,
    scale: UnaryKernel,
    gather: Kernel,
    raw: Buffer,
    zero: Buffer,
    raw_pair: Buffer,
    gathered: Buffer,
    pooled_keys: Buffer,
    partial: [Buffer; 2],
    mean: Buffer,
    pool_norm: Buffer,
    pool_roped: Buffer,
    iq: Buffer,
    iq_norm: Buffer,
    iq_roped: Buffer,
    q_full: Buffer,
    q_norm: Buffer,
    q_rope: Buffer,
    q_rotated: Buffer,
    k_projected: Buffer,
    k_norm: Buffer,
    k_rope: Buffer,
    k_rotated: Buffer,
    v_projected: Buffer,
    v_rotated: Buffer,
    idx_weights: Buffer,
    scores: Buffer,
    picks: Buffer,
    keep: Buffer,
    mask: Buffer,
    gate: Buffer,
    sigmoid: Buffer,
    flash_scratch: Buffer,
    attended: Buffer,
    inverse: Buffer,
    gated: Buffer,
    mixed: Buffer,
}

impl Attention {
    pub(super) fn new(gpu: &mut Gpu) -> Result<Self> {
        let flash = FlashAttention::new(gpu, 1, KV, AttentionSelection::DenseMask)?;
        let flash_scratch = device_buffer(gpu, flash.scratch_bytes().max(4))?;
        let zero = upload(gpu, &[0.0f32; 128])?;
        let idx_weights = upload(gpu, &[1.0 / 128.0f32.sqrt(); 4])?;
        Ok(Self {
            ops: Qsa::new(gpu)?,
            flash,
            opt_qkv: QsaQkvPrep::new(gpu)?,
            opt_attention: QsaDecodeAttnFwhtGate::new(gpu)?,
            flash_scratch,
            zero,
            raw_key: dense(gpu, 128, WIDTH, GgmlType::BF16)?,
            idx_query: dense(gpu, 512, WIDTH, GgmlType::BF16)?,
            query: dense(gpu, 8192, WIDTH, GgmlType::Q8_0)?,
            key: dense(gpu, 512, WIDTH, GgmlType::Q8_0)?,
            value: dense(gpu, 512, WIDTH, GgmlType::Q8_0)?,
            out: dense(gpu, WIDTH, 4096, GgmlType::Q8_0)?,
            norm128: RmsNorm::new(gpu, 128, RmsMode::Weighted)?,
            norm256: RmsNorm::new(gpu, 256, RmsMode::Weighted)?,
            concat: Concat::new(gpu)?,
            cont: UnaryKernel::new(gpu, Unary::CopyF32, true)?,
            strided_copy: UnaryKernel::new(gpu, Unary::CopyF32, false)?,
            add: BinaryKernel::new(gpu, Binary::Add, false)?,
            pool_sum: MultiAdd::new(gpu, 3)?,
            scale: UnaryKernel::new(
                gpu,
                Unary::Scale {
                    multiplier: 0.25,
                    bias: 0.0,
                },
                false,
            )?,
            gather: Kernel::new(gpu, &gather::META, &KernelOptions::default())?,
            raw: dest(gpu, 128)?,
            raw_pair: dest(gpu, 256)?,
            gathered: dest(gpu, 512)?,
            pooled_keys: dest(gpu, POOLS * 128)?,
            partial: [dest(gpu, 128)?, dest(gpu, 128)?],
            mean: dest(gpu, 128)?,
            pool_norm: dest(gpu, 128)?,
            pool_roped: dest(gpu, 128)?,
            iq: dest(gpu, 512)?,
            iq_norm: dest(gpu, 512)?,
            iq_roped: dest(gpu, 512)?,
            q_full: dest(gpu, 8192)?,
            q_norm: dest(gpu, 4096)?,
            q_rope: dest(gpu, 4096)?,
            q_rotated: dest(gpu, 4096)?,
            k_projected: dest(gpu, 512)?,
            k_norm: dest(gpu, 512)?,
            k_rope: dest(gpu, 512)?,
            k_rotated: dest(gpu, 512)?,
            v_projected: dest(gpu, 512)?,
            v_rotated: dest(gpu, 512)?,
            idx_weights,
            scores: dest(gpu, POOLS)?,
            picks: dest(gpu, POOLS)?,
            keep: dest(gpu, KV / 2)?,
            mask: dest(gpu, KV / 2)?,
            gate: dest(gpu, 4096)?,
            sigmoid: dest(gpu, 4096)?,
            attended: dest(gpu, 4096)?,
            inverse: dest(gpu, 4096)?,
            gated: dest(gpu, 4096)?,
            mixed: dest(gpu, WIDTH)?,
        })
    }

    pub(super) fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a QsaWeights,
        x: BufRef<'a>,
        p: &'a Position,
        direct_indexer: bool,
        replay: Replay,
    ) -> Result<BufRef<'a>> {
        let marks = replay.marks;
        let pos = p.binding(0);
        let index = (&w.index).into();
        let ids = CacheIndices::I64(p.binding(2));
        let raw_write = CacheWrite {
            width: 256,
            rows: 1,
            capacity: KV,
            stride_blocks: 8,
            offset_blocks: 0,
        };
        let full_q = (&self.q_full).into();
        let q_view = View {
            strides: [1, 512, 8192, 8192],
            ..view(full_q, 256, 16)
        };
        let gate_view = View {
            offset: 256,
            ..q_view
        };
        let partial = |i: usize| view((&self.partial[i]).into(), 128, 1);
        let gathered = |i: u32| view(sub(&self.gathered, i * 128, 128), 128, 1);
        let mixed = (&self.mixed).into();

        node!(
            r,
            marks,
            "indexer raw key projection",
            "MUL_MAT_VEC bf16 m=128 n=1 k=2048",
            self.raw_key.record(r, w.raw_key.all(), x, (&self.raw).into())
        );
        node!(
            r,
            marks,
            "raw index row concat",
            "CONCAT",
            self.concat.record(
                r,
                view((&self.raw).into(), 128, 1),
                view((&self.zero).into(), 128, 1),
                view((&self.raw_pair).into(), 256, 1)
            )
        );
        node!(
            r,
            marks,
            "raw index cache write",
            "SET_ROWS",
            self.ops
                .set_rows(r, (&self.raw_pair).into(), ids, index, raw_write)
        );
        node!(
            r,
            marks,
            "gather four raw keys",
            "GET_ROWS",
            self.gather_keys(r, index, p.binding(4), (&self.gathered).into(), 4, 0)
        );
        node!(
            r,
            marks,
            "main Q and gate projection",
            "MUL_MAT_VEC q8_0 m=8192 n=1 k=2048",
            self.query.record(r, w.full_query.all(), x, full_q)
        );
        node!(
            r,
            marks,
            "first pooled member copy",
            "CONT",
            self.cont.record(r, gathered(0), partial(0))
        );
        if !replay.fusions.qkv {
            node!(
                r,
                marks,
                "main Q norm",
                "RMS_NORM_MUL RMS_NORM(256,16,1,1)",
                self.norm256.record(
                    r,
                    q_view,
                    Some(view(w.q_norm.all(), 256, 1)),
                    None,
                    view((&self.q_norm).into(), 256, 16),
                    EPS
                )
            );
            node!(
                r,
                marks,
                "main Q rope",
                "ROPE",
                self.ops
                    .rope(r, (&self.q_norm).into(), pos, (&self.q_rope).into(), 256, 16, 1)
            );
        }
        node!(
            r,
            marks,
            "pool sum first three members",
            "MULTI_ADD ADD",
            self.pool_sum.record(
                r,
                &[partial(0).buffer, gathered(1).buffer, gathered(2).buffer],
                partial(1).buffer,
                128
            )
        );
        node!(
            r,
            marks,
            "main V projection",
            "MUL_MAT_VEC q8_0 m=512 n=1 k=2048",
            self.value.record(r, w.value.all(), x, (&self.v_projected).into())
        );
        node!(
            r,
            marks,
            "pool add member 4",
            "ADD",
            self.add.record(r, partial(1), gathered(3), partial(0))
        );
        // The profiler prints the graph's MUL_MAT shape. The Hadamard hint takes
        // all four rotations through ggml_vk_fwht before it reaches GEMV/GEMM selection.
        if !replay.fusions.qkv {
            node!(
                r,
                marks,
                "main Q FWHT",
                "MUL_MAT f32 m=256 n=16 k=256",
                self.ops
                    .hadamard(r, (&self.q_rope).into(), (&self.q_rotated).into(), 256, 16)
            );
        }
        node!(
            r,
            marks,
            "pool scale",
            "SCALE",
            self.scale
                .record(r, partial(0), view((&self.mean).into(), 128, 1))
        );
        if !replay.fusions.qkv {
            node!(
                r,
                marks,
                "main V FWHT",
                "MUL_MAT_VEC f32 m=64 n=8 k=64",
                self.ops
                    .hadamard(r, (&self.v_projected).into(), (&self.v_rotated).into(), 64, 8)
            );
        }
        node!(
            r,
            marks,
            "pooled key norm",
            "RMS_NORM_MUL RMS_NORM(128,1,1,1)",
            self.norm128.record(
                r,
                view((&self.mean).into(), 128, 1),
                Some(view(w.idx_k_norm.all(), 128, 1)),
                None,
                view((&self.pool_norm).into(), 128, 1),
                EPS
            )
        );
        node!(
            r,
            marks,
            "pooled key rope",
            "ROPE",
            self.ops.rope(
                r,
                (&self.pool_norm).into(),
                p.binding(1),
                (&self.pool_roped).into(),
                128,
                1,
                1
            )
        );
        node!(
            r,
            marks,
            "main K projection",
            "MUL_MAT_VEC q8_0 m=512 n=1 k=2048",
            self.key.record(r, w.key.all(), x, (&self.k_projected).into())
        );
        node!(
            r,
            marks,
            "pooled key cache write",
            "SET_ROWS",
            self.ops.set_rows(
                r,
                (&self.pool_roped).into(),
                CacheIndices::I64(p.binding(3)),
                index,
                CacheWrite {
                    width: 128,
                    offset_blocks: 4,
                    ..raw_write
                }
            )
        );
        if !replay.fusions.qkv {
            node!(
                r,
                marks,
                "main K norm",
                "RMS_NORM_MUL RMS_NORM(256,2,1,1)",
                self.norm256.record(
                    r,
                    view((&self.k_projected).into(), 256, 2),
                    Some(view(w.k_norm.all(), 256, 1)),
                    None,
                    view((&self.k_norm).into(), 256, 2),
                    EPS
                )
            );
            node!(
                r,
                marks,
                "main K rope",
                "ROPE",
                self.ops
                    .rope(r, (&self.k_norm).into(), pos, (&self.k_rope).into(), 256, 2, 1)
            );
            node!(
                r,
                marks,
                "main K FWHT",
                "MUL_MAT_VEC f32 m=256 n=2 k=256",
                self.ops
                    .hadamard(r, (&self.k_rope).into(), (&self.k_rotated).into(), 256, 2)
            );
        }
        node!(
            r,
            marks,
            "keep-mask transfer fill",
            "~FILL",
            r.fill(&self.keep, 0)
        );
        node!(
            r,
            marks,
            "indexer query projection",
            "MUL_MAT_VEC bf16 m=512 n=1 k=2048",
            self.idx_query.record(r, w.idx_query.all(), x, (&self.iq).into())
        );
        if !direct_indexer {
            node!(
                r,
                marks,
                "gather pooled Q8_0 keys to f32",
                "GET_ROWS",
                self.gather_keys(r, index, p.binding(5), (&self.pooled_keys).into(), POOLS, 4)
            );
        }
        if replay.fusions.qkv {
            node!(
                r,
                marks,
                "opt QKV prep and cache writes",
                "~OPT_QKV",
                self.opt_qkv.record(
                    r,
                    KV,
                    QsaQkvPrepBuffers {
                        q_full: full_q,
                        k_proj: (&self.k_projected).into(),
                        v_proj: (&self.v_projected).into(),
                        q_norm: w.q_norm.all(),
                        k_norm: w.k_norm.all(),
                        pos,
                        row_id: p.binding(2),
                        q_rot: (&self.q_rotated).into(),
                        k_cache: (&w.k_cache).into(),
                        v_cache: (&w.v_cache).into(),
                    }
                )
            );
        } else {
            let kv_write = CacheWrite {
                width: 512,
                stride_blocks: 16,
                ..raw_write
            };
            for (name, src, cache) in [
                ("main K cache write", &self.k_rotated, &w.k_cache),
                ("main V cache write", &self.v_rotated, &w.v_cache),
            ] {
                node!(
                    r,
                    marks,
                    name,
                    "SET_ROWS",
                    self.ops.set_rows(r, src.into(), ids, cache.into(), kv_write)
                );
            }
        }
        node!(
            r,
            marks,
            "indexer query norm",
            "RMS_NORM_MUL RMS_NORM(128,4,1,1)",
            self.norm128.record(
                r,
                view((&self.iq).into(), 128, 4),
                Some(view(w.idx_q_norm.all(), 128, 1)),
                None,
                view((&self.iq_norm).into(), 128, 4),
                EPS
            )
        );
        node!(
            r,
            marks,
            "indexer query rope",
            "ROPE",
            self.ops
                .rope(r, (&self.iq_norm).into(), pos, (&self.iq_roped).into(), 128, 4, 1)
        );
        let scores = (&self.scores).into();
        let picks = (&self.picks).into();
        let keys = if direct_indexer {
            IndexerKeys::CacheQ8 {
                cache: index,
                indices: p.binding(5),
                capacity: KV,
                stride_blocks: 8,
                offset_blocks: 4,
            }
        } else {
            IndexerKeys::GatheredF32((&self.pooled_keys).into())
        };
        node!(
            r,
            marks,
            "scalar lightning indexer",
            "LIGHTNING_INDEXER",
            self.ops.indexer(
                r,
                (&self.iq_roped).into(),
                keys,
                (&self.idx_weights).into(),
                p.binding(6),
                scores,
                1,
                POOLS
            )
        );
        node!(
            r,
            marks,
            "tournament pool top-k",
            "TOP_K K=64 (64,1,1,1)",
            self.ops.top_k(r, scores, picks, None, POOLS, 1)
        );
        if !replay.fusions.attention {
            node!(
                r,
                marks,
                "repack main attention gates",
                "CONT",
                self.strided_copy
                    .record(r, gate_view, view((&self.gate).into(), 256, 16))
            );
        }
        node!(
            r,
            marks,
            "dense top-k mask",
            "TOP_K_MASK",
            self.ops.top_k_mask(
                r,
                Selection {
                    top: picks,
                    scores,
                    pools: p.binding(10),
                    tail: p.binding(7),
                    cells: KV,
                    tokens: 1,
                    pool_count: POOLS,
                    picks: POOLS,
                },
                (&self.keep).into(),
                (&self.mask).into()
            )
        );
        if replay.fusions.attention {
            node!(
                r,
                marks,
                "opt attention + FWHT + gate",
                "~OPT_ATTN",
                self.opt_attention.record(
                    r,
                    KV,
                    QsaDecodeSelection::DenseDynamic { live: p.binding(8) },
                    QsaDecodeAttnBuffers {
                        q_rot: (&self.q_rotated).into(),
                        k_cache: (&w.k_cache).into(),
                        v_cache: (&w.v_cache).into(),
                        q_full: full_q,
                        dst: (&self.gated).into(),
                    }
                )
            );
        } else {
            node!(
                r,
                marks,
                "attention gate sigmoid",
                "SIGMOID",
                self.ops
                    .gate_sigmoid(r, (&self.gate).into(), (&self.sigmoid).into(), 1)
            );
            node!(
                r,
                marks,
                "dense CM1 flash attention incl. split-K",
                FA,
                self.flash.dispatch(
                    r,
                    (&self.q_rotated).into(),
                    (&w.k_cache).into(),
                    (&w.v_cache).into(),
                    (&self.mask).into(),
                    (&self.flash_scratch).into(),
                    (&self.attended).into()
                )
            );
            node!(
                r,
                marks,
                "inverse V FWHT",
                "MUL_MAT f32 m=64 n=64 k=64",
                self.ops
                    .hadamard(r, (&self.attended).into(), (&self.inverse).into(), 64, 64)
            );
            node!(
                r,
                marks,
                "apply attention gate",
                "MUL",
                self.ops.gate_mul(
                    r,
                    (&self.sigmoid).into(),
                    (&self.inverse).into(),
                    (&self.gated).into(),
                    1
                )
            );
        }
        node!(
            r,
            marks,
            "mixer output projection",
            MIX_OUT,
            self.out.record(r, w.out.all(), (&self.gated).into(), mixed)
        );
        Ok(mixed)
    }

    fn gather_keys<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        cache: BufRef<'a>,
        indices: BufRef<'a>,
        out: BufRef<'a>,
        rows: u32,
        offset_blocks: u32,
    ) -> qx_vk::Result<()> {
        r.dispatch_ranges(
            &self.gather,
            &[cache, indices, out],
            &gather::Push {
                ne: rows * 128,
                ne00: 128,
                ne01: KV,
                ne02: 1,
                ne03: 1,
                nb00: 1,
                nb01: 8,
                nb02: KV * 8,
                ne10: rows,
                ne11: 1,
                ne12: 1,
                ne13: 1,
                nb10: 1,
                ne20: 128,
                ne21: rows,
                ne22: 1,
                ne23: 1,
                nb20: 1,
                nb21: 128,
                misalign_offsets: offset_blocks << 16,
                ..Default::default()
            },
            [1, rows, 1],
        )
    }
}
