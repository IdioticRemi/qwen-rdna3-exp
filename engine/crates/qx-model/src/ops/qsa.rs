//! Qwen4 QSA dispatches for a single sequence on gfx1100.
//!
//! Cache rows are cell-major Q8_0 blocks. Query and attention output rows are
//! token-major, with all query heads contiguous within each token.

use anyhow::{Result, ensure};
use qx_kernels::{
    qsa_add as add, qsa_argmax as argmax, qsa_attention as fa, qsa_attention_reduce as reduce,
    qsa_get_rows as gather, qsa_hadamard as hadamard, qsa_indexer as indexer, qsa_indexer_cm1 as indexer_cm1,
    qsa_mul as mul, qsa_rope as rope, qsa_scale as scale, qsa_set_rows_i32 as set32,
    qsa_set_rows_i64 as set64, qsa_sigmoid as sigmoid, qsa_sigmoid_mul as sigmoid_mul,
    qsa_top_k_cells as cells, qsa_top_k_mask as mask, qsa_top_k_radix as radix,
    qsa_top_k_short as tournament,
};
use qx_vk::{BufRef, Buffer, Gpu, Kernel, KernelOptions, Recorder, SpecValue as Spec};

const WAVE: u32 = 64;
const COMPUTE_UNITS: u32 = 96;
const MAX_CONTEXT: u32 = 1_048_576;
const Q8_0: u32 = 8;
const Q8_BYTES: u32 = 34;
const Q8_ELEMS: u32 = 32;
const IDX_WIDTH: u32 = 128;
const IDX_HEADS: u32 = 4;
const WIDTH: u32 = 256;
const Q_HEADS: u32 = 16;
const KV_HEADS: u32 = 2;
const GQA: u32 = Q_HEADS / KV_HEADS;
const Q_WIDTH: u32 = WIDTH * Q_HEADS;
const KV_BYTES: u32 = WIDTH * KV_HEADS / Q8_ELEMS * Q8_BYTES;
const KV_TILE: u32 = 64;
const FWHT_ROWS: u32 = 4;
const POOL: u32 = 4;
const MAX_PICKS: u32 = 512;
const MAX_TAIL: u32 = 3;
const LOGITS: u32 = 248_320;
const ARGMAX_CHUNK: u32 = 4096;

macro_rules! pipeline {
    ($gpu:expr, $module:ident, $wave:expr $(, $id:ident = $value:expr)* $(,)?) => {
        Kernel::new(
            $gpu,
            &$module::META,
            &KernelOptions {
                spec: vec![$(($module::spec::$id, $value)),*],
                subgroup_size: $wave,
                full_subgroups: Option::<u32>::is_some(&$wave),
            },
        )
    };
}

macro_rules! binary_vector {
    ($module:ident, $count:expr) => {
        $module::Push {
            ne: $count,
            ne00: $count,
            ne01: 1,
            ne02: 1,
            ne03: 1,
            nb00: 1,
            ne10: $count,
            ne11: 1,
            ne12: 1,
            ne13: 1,
            nb10: 1,
            ne20: $count,
            ne21: 1,
            ne22: 1,
            ne23: 1,
            nb20: 1,
            ..Default::default()
        }
    };
}

fn require(buf: BufRef<'_>, bytes: u32, label: &str) -> Result<()> {
    ensure!(buf.size() >= u64::from(bytes), "{label} needs {bytes} bytes");
    Ok(())
}

fn elementwise_grid(elements: u32) -> [u32; 3] {
    [1, elements.div_ceil(512).min(512), elements.div_ceil(262_144)]
}

fn groups_1d(groups: u32) -> [u32; 3] {
    [
        groups.min(512),
        groups.div_ceil(512).min(512),
        groups.div_ceil(262_144),
    ]
}

#[derive(Clone, Copy, Debug)]
pub enum CacheIndices<'a> {
    /// Indices must refer to distinct in-range cache rows.
    I32(BufRef<'a>),
    /// ggml stores these as two 32-bit words. GPU cell IDs fit in the low word.
    I64(BufRef<'a>),
}

#[derive(Clone, Copy, Debug)]
pub struct CacheWrite {
    pub width: u32,
    pub rows: u32,
    pub capacity: u32,
    pub stride_blocks: u32,
    pub offset_blocks: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum IndexerKeys<'a> {
    /// The unfused oracle's dequantized GET_ROWS result.
    GatheredF32(BufRef<'a>),
    /// The production path folds GET_ROWS into LIGHTNING_INDEXER. Row indices
    /// must refer to the supplied Q8_0 cache. Stride and offset are in blocks.
    CacheQ8 {
        cache: BufRef<'a>,
        indices: BufRef<'a>,
        capacity: u32,
        stride_blocks: u32,
        offset_blocks: u32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Selection<'a> {
    pub top: BufRef<'a>,
    pub scores: BufRef<'a>,
    pub pools: BufRef<'a>,
    pub tail: BufRef<'a>,
    pub cells: u32,
    pub tokens: u32,
    pub pool_count: u32,
    pub picks: u32,
}

/// Pipelines shared across layer instances and decode/verification batches.
#[derive(Debug)]
pub struct Qsa {
    rope: Kernel,
    rotate_64: Kernel,
    rotate_256: Kernel,
    set32: Kernel,
    set64: Kernel,
    gather: Kernel,
    add: Kernel,
    scale: Kernel,
    idx: [Kernel; 2],
    idx_cm1: [Kernel; 2],
    tournament: Vec<Kernel>,
    radix: Kernel,
    mask: Kernel,
    cells: Kernel,
    argmax: [Kernel; 2],
    sigmoid: Kernel,
    sigmoid_mul: Kernel,
    mul: Kernel,
}

impl Qsa {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let hadamard = |width| {
            pipeline!(
                gpu,
                hadamard,
                Some(WAVE),
                BLOCK_SIZE = Spec::U32(WAVE),
                N = Spec::U32(width),
                ROWS = Spec::U32(FWHT_ROWS)
            )
        };
        let indexer = |ty, bytes| {
            pipeline!(
                gpu,
                indexer,
                None,
                FA_TYPE_K = Spec::U32(ty),
                FA_BLOCK_BYTES_K = Spec::U32(bytes)
            )
        };
        let indexer_cm1 = |ty, bytes| {
            pipeline!(
                gpu,
                indexer_cm1,
                Some(WAVE),
                FA_TYPE_K = Spec::U32(ty),
                FA_BLOCK_BYTES_K = Spec::U32(bytes),
                WG_SIZE = Spec::U32(4 * WAVE)
            )
        };
        let argmax = |pass| {
            pipeline!(
                gpu,
                argmax,
                Some(WAVE),
                BLOCK_SIZE = Spec::U32(256),
                PASS = Spec::U32(pass),
                CHUNK = Spec::U32(ARGMAX_CHUNK)
            )
        };
        let tournament = (6..=10)
            .map(|log| {
                pipeline!(
                    gpu,
                    tournament,
                    Some(WAVE),
                    BLOCK_SIZE = Spec::I32(1 << log),
                    SUBGROUP_SIZE = Spec::I32(64),
                    SUBGROUP_SIZE_LOG2 = Spec::I32(6)
                )
            })
            .collect::<qx_vk::Result<Vec<_>>>()?;
        Ok(Self {
            rope: pipeline!(gpu, rope, None)?,
            rotate_64: hadamard(64)?,
            rotate_256: hadamard(256)?,
            set32: pipeline!(gpu, set32, None, NOREPEAT = Spec::Bool(true))?,
            set64: pipeline!(gpu, set64, None, NOREPEAT = Spec::Bool(true))?,
            gather: pipeline!(gpu, gather, None)?,
            add: pipeline!(gpu, add, None, NOREPEAT = Spec::Bool(true))?,
            scale: pipeline!(gpu, scale, None)?,
            // fa_block_bytes(F32) is 16. The scalar shader divides by four elements.
            idx: [indexer(0, 16)?, indexer(Q8_0, Q8_BYTES)?],
            idx_cm1: [indexer_cm1(0, 16)?, indexer_cm1(Q8_0, Q8_BYTES)?],
            tournament,
            radix: pipeline!(
                gpu,
                radix,
                Some(WAVE),
                BLOCK_SIZE = Spec::I32(1024),
                QSA = Spec::I32(0),
                SUBGROUP_SIZE = Spec::I32(64)
            )?,
            mask: pipeline!(gpu, mask, None, BLOCK_SIZE = Spec::U32(256))?,
            cells: pipeline!(gpu, cells, None, BLOCK_SIZE = Spec::U32(256))?,
            argmax: [argmax(0)?, argmax(1)?],
            sigmoid: pipeline!(gpu, sigmoid, None)?,
            sigmoid_mul: pipeline!(
                gpu,
                sigmoid_mul,
                None,
                NOREPEAT = Spec::Bool(true),
                OP_ON_B = Spec::Bool(false)
            )?,
            mul: pipeline!(gpu, mul, None, NOREPEAT = Spec::Bool(true))?,
        })
    }

    /// Positions are axis-major, four arrays of `tokens` i32 values.
    #[expect(clippy::too_many_arguments, reason = "explicit buffers and RoPE dimensions")]
    pub fn rope<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        src: BufRef<'a>,
        positions: BufRef<'a>,
        dst: BufRef<'a>,
        width: u32,
        heads: u32,
        tokens: u32,
    ) -> Result<()> {
        ensure!(
            matches!(width, 128 | 256) && (1..=16).contains(&heads) && (1..=MAX_CONTEXT).contains(&tokens),
            "invalid IMRoPE dimensions"
        );
        let rows = heads * tokens;
        let size = u32::try_from(4 * u64::from(width) * u64::from(rows))?;
        require(src, size, "IMRoPE source")?;
        require(dst, size, "IMRoPE output")?;
        require(positions, 16 * tokens, "IMRoPE positions")?;
        let stride = width * heads;
        let push = rope::Push {
            pc_rope_mode: 40,
            pc_nrows: rows,
            pc_n_dims: 64,
            pc_freq_scale: 1.0,
            pc_freq_base: 1e7,
            pc_attn_factor: 1.0,
            pc_theta_scale: 1e7_f32.powf(-2.0 / 64.0),
            pc_sections: [11, 11, 10, 0],
            pc_is_imrope: 1,
            pc_ne00: width,
            pc_ne01: heads,
            pc_ne02: tokens,
            pc_nb01: width,
            pc_nb02: stride,
            pc_nb03: stride * tokens,
            pc_nb11: width,
            pc_nb12: stride,
            pc_nb13: stride * tokens,
            ..Default::default()
        };
        let grid = if rows <= 65_535 {
            [rows, 1, 1]
        } else {
            [32_768, 1, rows.div_ceil(32_768)]
        };
        rec.dispatch_ranges(&self.rope, &[src, positions, src, dst, positions], &push, grid)?;
        Ok(())
    }

    pub fn hadamard<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        src: BufRef<'a>,
        dst: BufRef<'a>,
        width: u32,
        rows: u32,
    ) -> Result<()> {
        let (kernel, scale) = match width {
            64 => (&self.rotate_64, 0.125),
            256 => (&self.rotate_256, 0.0625),
            _ => anyhow::bail!("unsupported QSA rotation width {width}"),
        };
        ensure!((1..=MAX_CONTEXT).contains(&rows), "invalid FWHT row count");
        require(src, 4 * width * rows, "FWHT source")?;
        require(dst, 4 * width * rows, "FWHT output")?;
        rec.dispatch_ranges(
            kernel,
            &[src, dst],
            &hadamard::Push {
                n_rows: rows,
                scale,
                ..Default::default()
            },
            [rows.div_ceil(FWHT_ROWS).min(65_535), 1, 1],
        )?;
        Ok(())
    }

    pub fn set_rows<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        data: BufRef<'a>,
        indices: CacheIndices<'a>,
        cache: BufRef<'a>,
        shape: CacheWrite,
    ) -> Result<()> {
        let CacheWrite {
            width,
            rows,
            capacity,
            stride_blocks,
            offset_blocks,
        } = shape;
        ensure!(
            matches!(width, 128 | 256 | 512)
                && (1..=capacity).contains(&rows)
                && capacity <= MAX_CONTEXT
                && stride_blocks <= 16
                && offset_blocks <= stride_blocks
                && width / Q8_ELEMS <= stride_blocks - offset_blocks,
            "invalid Q8_0 cache write dimensions"
        );
        let count = width * rows;
        require(data, count * 4, "SET_ROWS input")?;
        require(cache, capacity * stride_blocks * Q8_BYTES, "SET_ROWS cache")?;
        let grid = groups_1d(count.div_ceil(Q8_ELEMS * 32));
        macro_rules! dispatch {
            ($module:ident, $kernel:expr, $ids:expr, $id_bytes:expr) => {{
                require($ids, rows * $id_bytes, "SET_ROWS indices")?;
                let push = $module::Push {
                    ne: count,
                    ne00: width,
                    ne01: rows,
                    ne02: 1,
                    ne03: 1,
                    nb00: 1,
                    nb01: width,
                    nb02: count,
                    nb03: count,
                    ne10: rows,
                    ne11: 1,
                    ne12: 1,
                    ne13: 1,
                    nb10: 1,
                    nb11: rows,
                    nb12: rows,
                    nb13: rows,
                    ne20: width,
                    ne21: capacity,
                    ne22: 1,
                    ne23: 1,
                    nb20: 1,
                    nb21: stride_blocks,
                    nb22: capacity * stride_blocks,
                    nb23: capacity * stride_blocks,
                    misalign_offsets: offset_blocks,
                    ..Default::default()
                };
                rec.dispatch_ranges($kernel, &[data, $ids, cache], &push, grid)?;
            }};
        }
        match indices {
            CacheIndices::I32(ids) => dispatch!(set32, &self.set32, ids, 4),
            CacheIndices::I64(ids) => dispatch!(set64, &self.set64, ids, 8),
        }
        Ok(())
    }

    /// Gather raw keys in groups of four then add in the fork's order and
    /// multiply by 1/4. The source indices must be valid cache rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU scratch and output buffers"
    )]
    pub fn pool<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        cache: BufRef<'a>,
        indices: BufRef<'a>,
        gathered: &'a Buffer,
        partial_a: BufRef<'a>,
        partial_b: BufRef<'a>,
        mean: BufRef<'a>,
        capacity: u32,
        stride_blocks: u32,
        pools: u32,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_CONTEXT).contains(&capacity)
                && matches!(stride_blocks, 4 | 8)
                && (1..=65_535 / POOL).contains(&pools),
            "invalid pooling dimensions"
        );
        let count = IDX_WIDTH * pools;
        require(cache, capacity * stride_blocks * Q8_BYTES, "pool raw keys")?;
        require(indices, 4 * POOL * pools, "pool gather indices")?;
        require(gathered.into(), 4 * POOL * count, "pool gathered rows")?;
        for dst in [partial_a, partial_b, mean] {
            require(dst, 4 * count, "pool partial/output")?;
        }
        let gather_count = pools * POOL;
        rec.dispatch_ranges(
            &self.gather,
            &[cache, indices, gathered.into()],
            &gather::Push {
                ne: gather_count * IDX_WIDTH,
                ne00: IDX_WIDTH,
                ne01: capacity,
                ne02: 1,
                ne03: 1,
                nb00: 1,
                nb01: stride_blocks,
                nb02: capacity * stride_blocks,
                ne10: gather_count,
                ne11: 1,
                ne12: 1,
                ne13: 1,
                nb10: 1,
                ne20: IDX_WIDTH,
                ne21: gather_count,
                ne22: 1,
                ne23: 1,
                nb20: 1,
                nb21: IDX_WIDTH,
                ..Default::default()
            },
            [1, gather_count, 1],
        )?;
        rec.barrier();

        // All slices are 512-byte aligned. Use a strided view for each member.
        let row_bytes = u64::from(4 * IDX_WIDTH);
        let member = |i: u64| gathered.slice(i * row_bytes, (u64::from(gather_count) - i) * row_bytes);
        let members = [member(0)?, member(1)?, member(2)?, member(3)?];
        for (lhs, rhs, dst, lhs_stride) in [
            (members[0], members[1], partial_a, IDX_WIDTH * POOL),
            (partial_a, members[2], partial_b, IDX_WIDTH),
            (partial_b, members[3], partial_a, IDX_WIDTH),
        ] {
            let push = add::Push {
                ne: count,
                ne00: IDX_WIDTH,
                ne01: pools,
                ne02: 1,
                ne03: 1,
                nb00: 1,
                nb01: lhs_stride,
                ne10: IDX_WIDTH,
                ne11: pools,
                ne12: 1,
                ne13: 1,
                nb10: 1,
                nb11: IDX_WIDTH * POOL,
                ne20: IDX_WIDTH,
                ne21: pools,
                ne22: 1,
                ne23: 1,
                nb20: 1,
                nb21: IDX_WIDTH,
                ..Default::default()
            };
            let buffers = [lhs, rhs, dst, dst];
            rec.dispatch_ranges(
                &self.add,
                &buffers[..add::META.bindings.len()],
                &push,
                elementwise_grid(count),
            )?;
            rec.barrier();
        }
        let shift = IDX_WIDTH.trailing_zeros();
        let push = scale::Push {
            ne: count,
            ne00: IDX_WIDTH,
            ne01: pools,
            ne02: 1,
            ne03: 1,
            nb00: 1,
            nb01: IDX_WIDTH,
            ne10: IDX_WIDTH,
            ne11: pools,
            ne12: 1,
            ne13: 1,
            nb10: 1,
            nb11: IDX_WIDTH,
            param1: 0.25,
            ne0_012mp: 1,
            ne0_01mp: 1,
            ne0_0mp: 1,
            ne0_Ls: shift | shift << 8 | shift << 16,
            ne1_012mp: 1,
            ne1_01mp: 1,
            ne1_0mp: 1,
            ne1_Ls: shift | shift << 8 | shift << 16,
            ..Default::default()
        };
        // For this 2-D contiguous view the outer divisors are the full tensor size.
        let log = count.next_power_of_two().trailing_zeros();
        let mp = u32::try_from(((1_u64 << 32) * ((1_u64 << log) - u64::from(count))) / u64::from(count) + 1)?;
        let packed = log | log << 8 | shift << 16;
        let push = scale::Push {
            ne0_012mp: mp,
            ne0_01mp: mp,
            ne0_Ls: packed,
            ne1_012mp: mp,
            ne1_01mp: mp,
            ne1_Ls: packed,
            ..push
        };
        rec.dispatch_ranges(&self.scale, &[partial_a, mean], &push, elementwise_grid(count))?;
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "explicit GPU inputs")]
    pub fn indexer<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        query: BufRef<'a>,
        keys: IndexerKeys<'a>,
        weights: BufRef<'a>,
        mask: BufRef<'a>,
        scores: BufRef<'a>,
        tokens: u32,
        pools: u32,
    ) -> Result<()> {
        ensure!(
            (1..=2048).contains(&tokens) && (1..=MAX_CONTEXT / POOL + 2048).contains(&pools),
            "invalid indexer dimensions"
        );
        require(query, 4 * IDX_WIDTH * IDX_HEADS * tokens, "indexer queries")?;
        require(weights, 4 * IDX_HEADS * tokens, "indexer weights")?;
        require(mask, 2 * pools * tokens, "indexer pool mask")?;
        require(scores, 4 * pools * tokens, "indexer scores")?;
        let (ty, cache, rows, stride, offset) = match keys {
            IndexerKeys::GatheredF32(key) => {
                require(key, 4 * IDX_WIDTH * pools, "indexer gathered keys")?;
                (0, key, key, 4 * IDX_WIDTH, 0)
            }
            IndexerKeys::CacheQ8 {
                cache,
                indices,
                capacity,
                stride_blocks,
                offset_blocks,
            } => {
                ensure!(
                    (1..=MAX_CONTEXT).contains(&capacity)
                        && matches!(stride_blocks, 4 | 8)
                        && offset_blocks <= stride_blocks - IDX_WIDTH / Q8_ELEMS,
                    "invalid indexer cache layout"
                );
                require(cache, capacity * stride_blocks * Q8_BYTES, "indexer Q8_0 keys")?;
                require(indices, 4 * pools, "indexer gather indices")?;
                (
                    1,
                    cache,
                    indices,
                    stride_blocks * Q8_BYTES,
                    offset_blocks * Q8_BYTES,
                )
            }
        };
        let bindings = [query, cache, weights, mask, scores, rows];
        macro_rules! push {
            ($module:ident) => {
                $module::Push {
                    n_kv: pools,
                    n_heads: IDX_HEADS,
                    n_tokens: tokens,
                    n_masks: 1,
                    q_nb1: IDX_WIDTH,
                    q_nb2: IDX_WIDTH * IDX_HEADS,
                    q_nb3: IDX_WIDTH * IDX_HEADS * tokens,
                    k_nb2: stride,
                    k_nb3: if ty == 0 { pools * stride } else { 0 },
                    w_nb1: IDX_HEADS,
                    w_nb3: IDX_HEADS * tokens,
                    m_nb1: pools,
                    m_nb3: pools * tokens,
                    d_nb1: pools,
                    d_nb3: pools * tokens,
                    k_off: offset,
                    k_rows: u32::try_from(ty).unwrap(),
                }
            };
        }
        if tokens <= 8 {
            rec.dispatch_ranges(
                &self.idx[ty],
                &bindings,
                &push!(indexer),
                [pools.div_ceil(64), tokens.div_ceil(8), 1],
            )?;
        } else {
            let tiles = pools.div_ceil(128);
            let ranges = tokens.div_ceil(32).min((8 * COMPUTE_UNITS).div_ceil(tiles));
            rec.dispatch_ranges(
                &self.idx_cm1[ty],
                &bindings,
                &push!(indexer_cm1),
                [tiles, ranges, 1],
            )?;
        }
        Ok(())
    }

    /// The fork's tournament needs ping-pong buffers only between 1025 and
    /// 8191 pools. Each of the two buffers must hold this many bytes.
    pub fn top_k_scratch_bytes(pools: u32, tokens: u32) -> u64 {
        if (1025..8192).contains(&pools) {
            u64::from(tournament_output(pools, MAX_PICKS, 1024)) * 8 * u64::from(tokens)
        } else {
            0
        }
    }

    /// Each row contains an unordered set. At a cutoff tie either valid
    /// selection is acceptable.
    pub fn top_k<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        scores: BufRef<'a>,
        top: BufRef<'a>,
        scratch: Option<[BufRef<'a>; 2]>,
        pools: u32,
        tokens: u32,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_CONTEXT / POOL + 2048).contains(&pools) && (1..=2048).contains(&tokens),
            "invalid QSA top-k dimensions"
        );
        let picks = pools.min(MAX_PICKS);
        require(scores, pools * tokens * 4, "top-k scores")?;
        require(top, picks * tokens * 4, "top-k output")?;
        if pools >= 16 * MAX_PICKS {
            rec.dispatch_ranges(
                &self.radix,
                &[scores, top, scores, scores, scores],
                &radix::Push {
                    ncols: pools,
                    k: picks,
                    nrows: tokens,
                    ..Default::default()
                },
                [1, tokens, 1],
            )?;
            return Ok(());
        }
        let needed = Self::top_k_scratch_bytes(pools, tokens);
        let work = if needed == 0 {
            [top; 2]
        } else {
            let work = scratch.ok_or_else(|| anyhow::anyhow!("top-k needs two scratch ranges"))?;
            ensure!(
                work.iter().all(|buf| buf.size() >= needed),
                "top-k scratch too short"
            );
            work
        };
        let mut input = scores;
        let mut count = pools;
        for pass in 0.. {
            let min_log = (picks.ilog2() + 1).max(6);
            let log = count.next_power_of_two().ilog2().clamp(min_log, 10);
            let block = 1 << log;
            let out_count = tournament_output(count, picks, block);
            let final_pass = out_count == picks;
            let output = if final_pass { top } else { work[pass % 2] };
            rec.dispatch_ranges(
                &self.tournament[usize::try_from(log - 6)?],
                &[input, output],
                &tournament::Push {
                    orig_ncols: pools,
                    ncols_input: count,
                    ncols_output: out_count,
                    k: picks,
                    nrows: tokens,
                    first_pass: u32::from(pass == 0),
                    last_pass: u32::from(final_pass),
                },
                [count.div_ceil(block), tokens, 1],
            )?;
            if final_pass {
                break;
            }
            rec.barrier();
            input = output;
            count = out_count;
        }
        Ok(())
    }

    pub fn top_k_mask<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        selection: Selection<'a>,
        keep: BufRef<'a>,
        dst: BufRef<'a>,
    ) -> Result<()> {
        let Selection {
            top,
            scores,
            pools,
            tail,
            cells,
            tokens,
            pool_count,
            picks,
        } = selection;
        selection.validate()?;
        require(keep, cells * 2, "top-k keep row")?;
        let output_bytes = u32::try_from(2 * u64::from(cells) * u64::from(tokens))?;
        require(dst, output_bytes, "top-k mask")?;
        rec.dispatch_ranges(
            &self.mask,
            &[keep, top, scores, pools, tail, dst],
            &mask::Push {
                n_kv: cells,
                n_top: picks,
                n_pick: pool_count,
                n_blk: POOL,
                n_extra: MAX_TAIL,
                has_score: 1,
                ninf: 0xfc00,
                ne1: tokens,
                ne2: 1,
                m1: 1,
                m2: 1,
                m3: 1,
                nbm1: cells,
                nbm2: cells,
                nbm3: cells,
                nbd1: cells,
                nbd2: cells * tokens,
                nbd3: cells * tokens,
                ..Default::default()
            },
            [tokens, 1, 1],
        )?;
        Ok(())
    }

    pub fn top_k_cells<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        selection: Selection<'a>,
        dst: BufRef<'a>,
    ) -> Result<()> {
        let Selection {
            top,
            scores,
            pools,
            tail,
            cells,
            tokens,
            pool_count,
            picks,
        } = selection;
        selection.validate()?;
        let n_out = picks * POOL + MAX_TAIL;
        require(dst, n_out * tokens * 4, "top-k cell list")?;
        rec.dispatch_ranges(
            &self.cells,
            &[top, scores, pools, tail, dst],
            &cells::Push {
                n_kv: cells,
                n_top: picks,
                n_pick: pool_count,
                n_blk: POOL,
                n_extra: MAX_TAIL,
                has_score: 1,
                n_out,
                sort_n: (picks * POOL).next_power_of_two(),
                ne1: tokens,
                ne2: 1,
                ..Default::default()
            },
            [tokens, 1, 1],
        )?;
        Ok(())
    }

    pub const fn argmax_scratch_bytes(tokens: u32) -> u64 {
        (8 * LOGITS.div_ceil(ARGMAX_CHUNK)) as u64 * tokens as u64
    }

    pub fn argmax<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        logits: BufRef<'a>,
        work: BufRef<'a>,
        ids: BufRef<'a>,
        tokens: u32,
    ) -> Result<()> {
        ensure!((1..=8).contains(&tokens), "invalid argmax batch");
        require(logits, LOGITS * tokens * 4, "argmax logits")?;
        require(
            work,
            u32::try_from(Self::argmax_scratch_bytes(tokens))?,
            "argmax scratch",
        )?;
        require(ids, tokens * 4, "argmax output")?;
        let n_chunks = LOGITS.div_ceil(ARGMAX_CHUNK);
        let push = argmax::Push {
            ncols: LOGITS,
            nrows: tokens,
            n_chunks,
            stride: LOGITS,
        };
        rec.dispatch_ranges(
            &self.argmax[0],
            &[logits, ids, work],
            &push,
            [n_chunks, tokens, 1],
        )?;
        rec.barrier();
        rec.dispatch_ranges(&self.argmax[1], &[logits, ids, work], &push, [1, tokens, 1])?;
        Ok(())
    }

    /// Fused production gate. Supply the pre-sigmoid gate extracted from Qcur_full.
    pub fn gate<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        gate: BufRef<'a>,
        attended: BufRef<'a>,
        dst: BufRef<'a>,
        tokens: u32,
    ) -> Result<()> {
        let count = gate_size(gate, dst, tokens)?;
        require(attended, count * 4, "attention gate input")?;
        let push = binary_vector!(sigmoid_mul, count);
        rec.dispatch_ranges(
            &self.sigmoid_mul,
            &[gate, attended, dst],
            &push,
            elementwise_grid(count),
        )?;
        Ok(())
    }

    /// Unfused oracle SIGMOID node.
    pub fn gate_sigmoid<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        gate: BufRef<'a>,
        dst: BufRef<'a>,
        tokens: u32,
    ) -> Result<()> {
        let count = gate_size(gate, dst, tokens)?;
        let shift = count.next_power_of_two().trailing_zeros();
        let mp = fastdiv_magic(count, shift)?;
        let packed = shift | shift << 8 | shift << 16;
        let push = sigmoid::Push {
            ne: count,
            ne00: count,
            ne01: 1,
            ne02: 1,
            ne03: 1,
            nb00: 1,
            ne10: count,
            ne11: 1,
            ne12: 1,
            ne13: 1,
            nb10: 1,
            ne0_012mp: mp,
            ne0_01mp: mp,
            ne0_0mp: mp,
            ne0_Ls: packed,
            ne1_012mp: mp,
            ne1_01mp: mp,
            ne1_0mp: mp,
            ne1_Ls: packed,
            ..Default::default()
        };
        rec.dispatch_ranges(&self.sigmoid, &[gate, dst], &push, elementwise_grid(count))?;
        Ok(())
    }

    /// Unfused oracle MUL node.
    pub fn gate_mul<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        sigmoid: BufRef<'a>,
        attended: BufRef<'a>,
        dst: BufRef<'a>,
        tokens: u32,
    ) -> Result<()> {
        let count = gate_size(sigmoid, dst, tokens)?;
        require(attended, count * 4, "attention gate input")?;
        let push = binary_vector!(mul, count);
        rec.dispatch_ranges(
            &self.mul,
            &[attended, sigmoid, dst],
            &push,
            elementwise_grid(count),
        )?;
        Ok(())
    }
}

impl Selection<'_> {
    fn validate(self) -> Result<()> {
        ensure!(
            (1..=MAX_CONTEXT).contains(&self.cells)
                && (1..=2048).contains(&self.tokens)
                && (1..=MAX_CONTEXT / POOL + 2048).contains(&self.pool_count)
                && self.picks == self.pool_count.min(MAX_PICKS),
            "invalid QSA selection dimensions"
        );
        require(self.top, self.tokens * self.picks * 4, "selection picks")?;
        require(self.scores, self.tokens * self.pool_count * 4, "selection scores")?;
        require(self.pools, POOL * self.pool_count * 4, "selection pool cells")?;
        require(self.tail, MAX_TAIL * self.tokens * 4, "selection tail")
    }
}

fn tournament_output(count: u32, picks: u32, block: u32) -> u32 {
    count / block * picks + (count % block).min(picks)
}

fn gate_size(src: BufRef<'_>, dst: BufRef<'_>, tokens: u32) -> Result<u32> {
    ensure!((1..=2048).contains(&tokens), "invalid QSA gate batch");
    let count = Q_WIDTH * tokens;
    require(src, 4 * count, "attention gate")?;
    require(dst, 4 * count, "attention gated output")?;
    Ok(count)
}

fn fastdiv_magic(n: u32, log: u32) -> Result<u32> {
    Ok(u32::try_from(
        ((1_u64 << 32) * ((1_u64 << log) - u64::from(n))) / u64::from(n) + 1,
    )?)
}

#[derive(Clone, Copy, Debug)]
pub enum AttentionSelection {
    /// F16 row per token with one entry per cache cell.
    DenseMask,
    /// Sorted I32 cell list per token, with negative entries for padding.
    CellList { slots: u32 },
}

#[derive(Debug)]
pub struct FlashAttention {
    kernel: Kernel,
    reduce: Kernel,
    push: fa::Push,
    grid: [u32; 3],
    selection: AttentionSelection,
}

impl FlashAttention {
    pub fn new(gpu: &Gpu, tokens: u32, kv: u32, selection: AttentionSelection) -> Result<Self> {
        ensure!(
            (1..=2048).contains(&tokens) && (1..=MAX_CONTEXT).contains(&kv),
            "invalid QSA attention dimensions"
        );
        let flags = match selection {
            AttentionSelection::DenseMask => {
                ensure!(
                    tokens <= 8 || (tokens < 64 && kv < 1024),
                    "dense QSA prefill supports short masks and direct Q8_0 reads"
                );
                2
            }
            AttentionSelection::CellList { slots } => {
                ensure!(
                    (1..=MAX_PICKS * POOL + MAX_TAIL).contains(&slots),
                    "invalid QSA cell list width"
                );
                2 | 16 | 1024
            }
        };
        // The fork groups by KV head for decode, verify and cell-list prefill.
        // Short dense prefill instead tiles the token dimension by Br.
        let grouped = tokens <= 8 || matches!(selection, AttentionSelection::CellList { .. });
        let folded = grouped && matches!(selection, AttentionSelection::DenseMask) && tokens > 1;
        let gqa_tokens = if folded { 2 } else { 1 };
        let block_rows = 16;
        let (rows, tiles, head_groups, gqa_ratio) = if grouped {
            (gqa_tokens * GQA, tokens.div_ceil(gqa_tokens), KV_HEADS, GQA)
        } else {
            (tokens, tokens.div_ceil(block_rows), Q_HEADS, 1)
        };
        let split_goal = (2 * COMPUTE_UNITS / (tiles * head_groups)).max(1);
        let (split_kv, splits) = match selection {
            AttentionSelection::DenseMask => {
                let per_split = (kv / split_goal).max(1).div_ceil(KV_TILE) * KV_TILE;
                (per_split, kv.div_ceil(per_split))
            }
            AttentionSelection::CellList { slots } => {
                let blocks = slots.div_ceil(KV_TILE);
                (slots, blocks.div_ceil(blocks.div_ceil(split_goal)))
            }
        };
        let kernel = pipeline!(
            gpu,
            fa,
            Some(WAVE),
            WORK_GROUP_SIZE = Spec::U32(4 * WAVE),
            BR = Spec::U32(block_rows),
            V_ROWS = Spec::U32(KV_TILE),
            HSK = Spec::U32(WIDTH),
            HSV = Spec::U32(WIDTH),
            CLAMP = Spec::U32(u32::from(!kv.is_multiple_of(KV_TILE))),
            D_SPLIT = Spec::U32(8),
            ROW_SPLIT = Spec::U32(4),
            SUB_GROUP_SIZE = Spec::U32(WAVE),
            SHMEM_STAGING = Spec::U32(0),
            FLAGS = Spec::U32(flags),
            LIMIT_OCCUPANCY_SHMEM = Spec::U32(0),
            FA_TYPE_K = Spec::U32(Q8_0),
            FA_TYPE_V = Spec::U32(Q8_0),
            FA_BLOCK_BYTES_K = Spec::U32(Q8_BYTES),
            FA_BLOCK_BYTES_V = Spec::U32(Q8_BYTES),
            BIAS_BINS = Spec::U32(0),
            GQA_TOK = Spec::U32(gqa_tokens)
        )?;
        let reduce = pipeline!(gpu, reduce, None, BLOCK_SIZE = Spec::U32(WAVE))?;
        Ok(Self {
            kernel,
            reduce,
            selection,
            grid: [tiles * splits, head_groups, 1],
            push: fa::Push {
                N: rows,
                KV: kv,
                ne1: Q_HEADS,
                ne2: tokens,
                ne3: 1,
                neq2: Q_HEADS,
                n_kv_cache: kv,
                nek2: KV_HEADS,
                nek3: 1,
                nev2: KV_HEADS,
                nev3: 1,
                nem1: tokens,
                nem2: 1,
                nem3: 1,
                nb01: Q_WIDTH,
                nb02: WIDTH * 4,
                nb03: Q_WIDTH * tokens * 4,
                nb11: KV_BYTES / Q8_BYTES,
                nb12: KV_BYTES / KV_HEADS,
                nb13: KV_BYTES * kv,
                nb21: KV_BYTES / Q8_BYTES,
                nb22: KV_BYTES / KV_HEADS,
                nb23: KV_BYTES * kv,
                scale: 0.0625,
                max_bias: 0.0,
                logit_softcap: 0.0,
                mask_n_head_log2: Q_HEADS,
                m0: 1.0,
                m1: 1.0,
                gqa_ratio,
                split_kv,
                k_num: splits,
            },
        })
    }

    pub fn scratch_bytes(&self) -> u64 {
        if self.push.k_num == 1 {
            0
        } else {
            u64::from((WIDTH + 2) * Q_HEADS * self.push.ne2 * self.push.k_num * 4)
        }
    }

    #[expect(clippy::too_many_arguments, reason = "explicit Q/K/V and selector buffers")]
    pub fn dispatch<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        query: BufRef<'a>,
        k: BufRef<'a>,
        v: BufRef<'a>,
        selected: BufRef<'a>,
        scratch: BufRef<'a>,
        dst: BufRef<'a>,
    ) -> Result<()> {
        let tokens = self.push.ne2;
        let kv = self.push.KV;
        require(query, Q_WIDTH * tokens * 4, "attention query")?;
        require(dst, Q_WIDTH * tokens * 4, "attention output")?;
        require(k, KV_BYTES * kv, "attention K cache")?;
        require(v, KV_BYTES * kv, "attention V cache")?;
        let (mask, indices, selected_bytes) = match self.selection {
            AttentionSelection::DenseMask => (selected, query, 2 * kv * tokens),
            AttentionSelection::CellList { slots } => (selected, selected, 4 * slots * tokens),
        };
        require(selected, selected_bytes, "attention selector")?;
        let target = if self.push.k_num > 1 {
            require(
                scratch,
                u32::try_from(self.scratch_bytes())?,
                "attention split scratch",
            )?;
            scratch
        } else {
            dst
        };
        rec.dispatch_ranges(
            &self.kernel,
            &[query, k, v, mask, query, target, query, indices, query, query],
            &self.push,
            self.grid,
        )?;
        if self.push.k_num > 1 {
            rec.barrier();
            rec.dispatch_ranges(
                &self.reduce,
                &[scratch, query, dst],
                &reduce::Push {
                    D: WIDTH,
                    ne1: Q_HEADS,
                    ne2: tokens,
                    ne3: 1,
                    k_num: self.push.k_num,
                    sinks: 0,
                },
                [Q_HEADS, WIDTH.div_ceil(WAVE), tokens],
            )?;
        }
        Ok(())
    }
}
