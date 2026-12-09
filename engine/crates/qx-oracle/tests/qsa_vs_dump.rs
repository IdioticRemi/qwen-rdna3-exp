//! CPU-only checks of the qwen4exp attention block against existing Vulkan dumps.
//! Unnamed nodes are located by sequence relative to the raw indexer projection
//! (see `bench_results/engine/oracle/decode-layer-tensors.md`).

use qx_gguf::MappedModel;
use qx_oracle::{Dump, TensorEntry, fnv1a64, is_unordered_op};
use qx_ref::dequant::{QType, dequantize_row};
use qx_ref::f16;
use qx_ref::qsa::{self, Activation, Attention, Indexer, Q8Rounding, Selection};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const Q_WIDTH: usize = qsa::QUERY_HEADS * qsa::HEAD_DIM;
const KV_WIDTH: usize = qsa::KV_HEADS * qsa::HEAD_DIM;
const IDX_Q_WIDTH: usize = qsa::IDX_HEADS * qsa::IDX_DIM;
const IDX_ROW_BYTES: usize = qsa::IDX_DIM / 32 * 34;
const IDX_STRIDE: usize = 2 * IDX_ROW_BYTES;
const KV_ROW_BYTES: usize = KV_WIDTH / 32 * 34;

fn dump(case: &str) -> Dump {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    Dump::open(root.join("bench_results/engine/oracle").join(case)).unwrap()
}

#[derive(Debug)]
struct Stat {
    cosine: f64,
    nerr: f64,
    count: usize,
    at: String,
}

#[derive(Default)]
struct Report(BTreeMap<(&'static str, usize), Stat>);

impl Report {
    fn add(&mut self, op: &'static str, n: usize, at: &str, got: &[f64], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{op} {at}");
        let (mut dot, mut ng, mut nw, mut maxd, mut maxw) = (0., 0., 0., 0.0f64, 0.0f64);
        for (&g, &w) in got.iter().zip(want) {
            let w = f64::from(w);
            if w == f64::NEG_INFINITY {
                assert_eq!(g, w, "{op} {at}: mask");
                continue;
            }
            assert!(g.is_finite() && w.is_finite(), "{op} {at}");
            dot += g * w;
            ng += g * g;
            nw += w * w;
            maxd = maxd.max((g - w).abs());
            maxw = maxw.max(w.abs());
        }
        let cosine = match (ng == 0.0, nw == 0.0) {
            (true, true) => 1.0,
            (true, false) | (false, true) => 0.0,
            (false, false) => dot / (ng.sqrt() * nw.sqrt()),
        };
        let nerr = if maxw == 0. { maxd } else { maxd / maxw };
        let stat = self.0.entry((op, n)).or_insert_with(|| Stat {
            cosine: 1.0,
            nerr: 0.0,
            count: 0,
            at: String::new(),
        });
        stat.count += 1;
        stat.cosine = stat.cosine.min(cosine);
        if nerr >= stat.nerr {
            stat.nerr = nerr;
            stat.at = at.to_owned();
        }
    }

    fn print(&self) {
        println!(
            "{:<28} {:>4} {:>6} {:>14} {:>12}  worst at",
            "op", "batch", "rows", "worst cosine", "max nerr"
        );
        for ((op, n), s) in &self.0 {
            println!(
                "{op:<28} {n:>4} {:>6} {:>14.9} {:>12.3e}  {}",
                s.count, s.cosine, s.nerr, s.at
            );
        }
    }

    /// Gate: 1e-5 normalized error for every op, with one measured, documented exception.
    ///
    /// `FLASH_ATTN_EXT` (CM1 path) rounds scaled Q, dequantized K/V, the exponentials and pairwise
    /// P x V products to f16; the reference models K x Q exactly but P x V only approximately.
    /// Measured worst: 8.231e-4 normalized error, cosine 0.999999992 (identical for the dense-mask
    /// and cell-list selectors), and the downstream logits still agree with KL ~1e-13. So it gets
    /// its own bound (1e-3 and cosine > 0.9999999) instead of being hidden.
    fn assert_tolerance(&self) {
        let limit = |op: &str| {
            if op.starts_with("flash attention") {
                1e-3
            } else {
                1e-5
            }
        };
        for ((op, n), s) in &self.0 {
            if op.starts_with("flash attention") {
                assert!(
                    s.cosine > 0.999_999_9,
                    "{op} n={n}: cosine {:.9} at {}",
                    s.cosine,
                    s.at
                );
            }
        }
        let failures: Vec<_> = self
            .0
            .iter()
            .filter(|((op, _), s)| s.nerr >= limit(op))
            .map(|((op, n), s)| format!("{op} n={n}: {:.3e} at {}", s.nerr, s.at))
            .collect();
        assert!(
            failures.is_empty(),
            "1e-5 normalized-error gate\n{}",
            failures.join("\n")
        );
    }
}

#[allow(clippy::cast_possible_truncation)] // explicit ggml f32 node boundary
fn f32_values(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn dequant_cache(bytes: &[u8], width: usize) -> Vec<f32> {
    let mut result = vec![0.0; bytes.len() / 34 * 32];
    for (row, out) in bytes
        .chunks_exact(width / 32 * 34)
        .zip(result.chunks_exact_mut(width))
    {
        dequantize_row(QType::Q8_0, row, out).unwrap();
    }
    result
}

struct Layer<'a> {
    dump: &'a Dump,
    step: u32,
    layer: usize,
    anchor: u32,
}

impl<'a> Layer<'a> {
    fn new(dump: &'a Dump, step: u32, layer: usize) -> Self {
        let anchor = dump
            .find(step, &format!("indexer_k_raw-{layer}"))
            .next()
            .unwrap()
            .seq;
        Self {
            dump,
            step,
            layer,
            anchor,
        }
    }

    fn named(&self, name: &str, op: &str) -> &'a TensorEntry {
        let name = format!("{name}-{}", self.layer);
        self.dump
            .tensors()
            .iter()
            .find(|e| e.step == self.step && e.name == name && e.op == op)
            .unwrap_or_else(|| panic!("step {}: {name} {op}", self.step))
    }

    fn relative(&self, offset: i32, op: &str) -> &'a TensorEntry {
        let seq = self.anchor.checked_add_signed(offset).unwrap();
        let entry = self
            .dump
            .tensors()
            .iter()
            .find(|e| e.key() == (self.step, seq))
            .unwrap();
        assert_eq!(
            entry.op, op,
            "step {}, layer {}, seq {seq}",
            self.step, self.layer
        );
        entry
    }

    fn read(&self, e: &TensorEntry) -> Vec<f32> {
        self.dump.read_f32(e).unwrap()
    }

    fn raw(&self, e: &TensorEntry) -> Vec<u8> {
        self.dump.read_raw(e).unwrap()
    }

    fn weight(&self, model: &'a MappedModel, name: &str) -> qx_gguf::MappedTensor<'a> {
        model
            .require(&format!("blk.{}.{name}.weight", self.layer))
            .unwrap()
    }

    fn pool_gather_indices(&self) -> Vec<i32> {
        // The graph shares this view across all layers and dumps it at its first use.
        let first = Layer::new(self.dump, self.step, 3);
        self.dump.read_i32(first.relative(-8, "RESHAPE")).unwrap()
    }
}

struct Context<'a> {
    l: Layer<'a>,
    model: &'a MappedModel,
    pos0: usize,
    n: usize,
    report: &'a mut Report,
}

impl Context<'_> {
    fn named(&self, name: &str, op: &str) -> Vec<f32> {
        self.l.read(self.l.named(name, op))
    }

    fn rel(&self, offset: i32, op: &str) -> Vec<f32> {
        self.l.read(self.l.relative(offset, op))
    }

    fn check(&mut self, name: &'static str, row: usize, got: &[f64], want: &[f32]) {
        let at = format!("step {} layer {} row {row}", self.l.step, self.l.layer);
        self.report.add(name, self.n, &at, got, want);
    }

    fn projection(&mut self, name: &'static str, x: &[f32], want: &[f32], activation: Activation) {
        let weight = self.l.weight(self.model, name);
        let [cols, rows] = weight.info.ne.as_slice() else {
            panic!("{name} weight shape")
        };
        let cols = usize::try_from(*cols).unwrap();
        let rows = usize::try_from(*rows).unwrap();
        let ty = QType::from_ggml_id(weight.info.ty.id()).unwrap();
        assert_eq!(x.len(), self.n * cols);
        for (t, (x, want)) in x.chunks_exact(cols).zip(want.chunks_exact(rows)).enumerate() {
            let got = qsa::project(ty, weight.bytes, rows, x, activation).unwrap();
            self.check(name, t, &got, want);
        }
    }

    fn norm_rope(
        &mut self,
        labels: [&'static str; 3],
        nodes: [&[f32]; 4],
        normalization: &str,
        positions: &[i32],
    ) {
        let [input, rms, weighted, rope] = nodes;
        let gamma = floats(self.l.weight(self.model, normalization).bytes);
        let token_width = input.len() / positions.len();
        for (t, &p) in positions.iter().enumerate() {
            let range = t * token_width..(t + 1) * token_width;
            self.check(
                labels[0],
                t,
                &qsa::rms_heads(&input[range.clone()], gamma.len()),
                &rms[range.clone()],
            );
            self.check(
                labels[1],
                t,
                &qsa::apply_gamma(&rms[range.clone()], &gamma),
                &weighted[range.clone()],
            );
            self.check(
                labels[2],
                t,
                &qsa::imrope(&weighted[range.clone()], gamma.len(), qsa::text_position(p)),
                &rope[range],
            );
        }
    }

    fn main_projections(&mut self, mixed: &[f32]) {
        let q = self.named("Qcur_full", "MUL_MAT");
        let k = self.named("Kcur", "MUL_MAT");
        let v = self.named("Vcur", "MUL_MAT");
        let activation = q8_activation(self.n);
        self.projection("attn_q", mixed, &q, activation);
        self.projection("attn_k", mixed, &k, activation);
        self.projection("attn_v", mixed, &v, activation);
        let q_view = self.named("Qcur_reshaped", "VIEW");
        let gate = self.named("gate_reshaped", "CONT");
        for (t, row) in q.as_chunks::<{ 2 * Q_WIDTH }>().0.iter().enumerate() {
            let (query, got_gate) = qsa::split_query_gate(row);
            assert_eq!(query, q_view[t * Q_WIDTH..(t + 1) * Q_WIDTH]);
            assert_eq!(got_gate, gate[t * Q_WIDTH..(t + 1) * Q_WIDTH]);
        }
        let positions: Vec<_> = (self.pos0..self.pos0 + self.n)
            .map(|p| i32::try_from(p).unwrap())
            .collect();
        self.norm_rope(
            ["Q RMS", "Q weighted RMS", "Q IMRoPE"],
            [
                &q_view,
                &self.rel(16, "RMS_NORM"),
                &self.named("Qcur_normed", "MUL"),
                &self.named("Qcur", "ROPE"),
            ],
            "attn_q_norm",
            &positions,
        );
        self.norm_rope(
            ["K RMS", "K weighted RMS", "K IMRoPE"],
            [
                &k,
                &self.rel(39, "RMS_NORM"),
                &self.named("Kcur_normed", "MUL"),
                &self.named("Kcur", "ROPE"),
            ],
            "attn_k_norm",
            &positions,
        );
        self.check(
            "Q Hadamard",
            0,
            &qsa::hadamard(&self.named("Qcur", "ROPE"), 256),
            &self.rel(24, "MUL_MAT"),
        );
        self.check(
            "K Hadamard",
            0,
            &qsa::hadamard(&self.named("Kcur", "ROPE"), 256),
            &self.rel(43, "MUL_MAT"),
        );
        self.check("V Hadamard", 0, &qsa::hadamard(&v, 64), &self.rel(29, "MUL_MAT"));
    }
}

fn q8_activation(n: usize) -> Activation {
    if n == 1 {
        Activation::F32
    } else {
        Activation::Q8_1Rdna3
    }
}

#[derive(Default)]
struct Caches {
    indexer: Vec<u8>,
    k: Vec<u8>,
    v: Vec<u8>,
}

fn cache_rows(snapshot: &[u8], width: usize, start: usize, end: usize) -> &[u8] {
    &snapshot[start * width..end * width]
}

fn assert_bytes(name: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{name}");
    let diffs: Vec<_> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .take(8)
        .collect();
    assert!(diffs.is_empty(), "{name}: (byte, (ref, dump)) {diffs:?}");
}

impl Context<'_> {
    fn caches(&mut self, cache: &mut Caches) {
        let end = self.pos0 + self.n;
        let raw_snap = self.l.raw(self.l.relative(4, "SET_ROWS"));
        cache.indexer.resize(raw_snap.len(), 0);
        let raw_input = self.rel(3, "VIEW");
        for (slot, row) in raw_input.as_chunks::<{ 2 * qsa::IDX_DIM }>().0.iter().enumerate() {
            qsa::write_q8_0(
                &mut cache.indexer,
                IDX_STRIDE,
                self.pos0 + slot,
                0,
                row,
                Q8Rounding::Rdna3,
            );
        }
        assert_bytes("raw SET_ROWS", &cache.indexer, &raw_snap);

        let pooled_snap = self.l.raw(self.l.relative(38, "SET_ROWS"));
        let pooled_new = self.named("indexer_pool_k_new", "RESHAPE");
        let indices = self.l.pool_gather_indices();
        let groups = indices.as_chunks::<{ qsa::POOL_SIZE }>().0;
        let new_pools = end / qsa::POOL_SIZE - self.pos0 / qsa::POOL_SIZE;
        for (pool, (cells, row)) in groups
            .iter()
            .zip(pooled_new.as_chunks::<{ qsa::IDX_DIM }>().0)
            .enumerate()
        {
            let slot = if pool < new_pools {
                cells[qsa::POOL_SIZE - 1]
            } else {
                // In the noncompact path, padded groups gather the row they overwrite.
                assert!(cells.iter().all(|&c| c == cells[0]));
                cells[0]
            };
            qsa::write_q8_0(
                &mut cache.indexer,
                IDX_STRIDE,
                usize::try_from(slot).unwrap(),
                IDX_ROW_BYTES,
                row,
                Q8Rounding::Rdna3,
            );
        }
        let pooled: Vec<_> = cache
            .indexer
            .as_chunks::<IDX_STRIDE>()
            .0
            .iter()
            .flat_map(|row| row[IDX_ROW_BYTES..].iter().copied())
            .collect();
        assert_bytes("pooled SET_ROWS with padding", &pooled, &pooled_snap);

        for (name, snapshot, input, state) in [
            ("K SET_ROWS", 54, 43, &mut cache.k),
            ("V SET_ROWS", 55, 29, &mut cache.v),
        ] {
            let set_rows = self.l.raw(self.l.relative(snapshot, "SET_ROWS"));
            let rotated = self.rel(input, "MUL_MAT");
            let got = qsa::quantize_q8_0(&rotated, Q8Rounding::Rdna3);
            state.resize(set_rows.len(), 0);
            state[self.pos0 * KV_ROW_BYTES..end * KV_ROW_BYTES].copy_from_slice(&got);
            assert_bytes(
                &format!("{name} layer {} step {}", self.l.layer, self.l.step),
                state,
                &set_rows,
            );
            *state = set_rows;
        }
    }

    fn indexer(&mut self, mixed: &[f32], cache: &Caches) {
        let proj = self.rel(45, "MUL_MAT");
        let k_proj = self.named("indexer_k_raw", "MUL_MAT");
        let activation = if self.n <= 8 {
            Activation::F32
        } else {
            Activation::Bf16
        };
        self.projection("indexer.q_proj", mixed, &proj, activation);
        self.projection("indexer.k_proj", mixed, &k_proj, activation);

        let positions: Vec<_> = (self.pos0..self.pos0 + self.n)
            .map(|p| i32::try_from(p).unwrap())
            .collect();
        self.norm_rope(
            ["indexer Q RMS", "indexer Q weighted RMS", "indexer Q IMRoPE"],
            [
                &proj,
                &self.rel(56, "RMS_NORM"),
                &self.rel(57, "MUL"),
                &self.named("indexer_q", "ROPE"),
            ],
            "indexer.q_norm",
            &positions,
        );

        let indices = self.l.pool_gather_indices();
        let gathered = self.rel(7, "GET_ROWS");
        for (p, &index) in indices.iter().enumerate() {
            let i = usize::try_from(index).unwrap();
            let raw = dequant_cache(
                &cache.indexer[i * IDX_STRIDE..i * IDX_STRIDE + IDX_ROW_BYTES],
                qsa::IDX_DIM,
            );
            assert_eq!(gathered[p * qsa::IDX_DIM..(p + 1) * qsa::IDX_DIM], raw);
        }
        let mean = self.rel(28, "SCALE");
        for (p, group) in gathered
            .as_chunks::<{ qsa::POOL_SIZE * qsa::IDX_DIM }>()
            .0
            .iter()
            .enumerate()
        {
            let want = &mean[p * qsa::IDX_DIM..(p + 1) * qsa::IDX_DIM];
            assert_eq!(qsa::pool_mean(group), want);
        }
        let first_positions: Vec<_> = indices
            .as_chunks::<{ qsa::POOL_SIZE }>()
            .0
            .iter()
            .map(|cells| cells[0])
            .collect();
        self.norm_rope(
            ["pooled K RMS", "pooled K weighted RMS", "pooled K IMRoPE"],
            [
                &mean,
                &self.rel(30, "RMS_NORM"),
                &self.rel(31, "MUL"),
                &self.named("indexer_pool_k_new", "RESHAPE"),
            ],
            "indexer.k_norm",
            &first_positions,
        );
        let keys = self.named("indexer_k", "RESHAPE");
        let n_live = (self.pos0 + self.n) / qsa::POOL_SIZE;
        // Padded gather outputs may be elided by the Vulkan indexer. Their mask
        // is negative infinity, and the pooled write itself was checked above.
        for (pool, want) in keys
            .as_chunks::<{ qsa::IDX_DIM }>()
            .0
            .iter()
            .take(n_live)
            .enumerate()
        {
            let cell = (pool + 1) * qsa::POOL_SIZE - 1;
            let start = cell * IDX_STRIDE + IDX_ROW_BYTES;
            let got = dequant_cache(&cache.indexer[start..start + IDX_ROW_BYTES], qsa::IDX_DIM);
            assert_eq!(got, want);
        }
    }

    fn attend(&mut self, cache: &Caches, selections: &[Vec<i32>]) {
        let query = self.rel(24, "MUL_MAT");
        let attn = self.named("kqv_out", "RESHAPE");
        let mask_ent = self.l.named("indexer_sel", "TOP_K_MASK");
        let n_kv = usize::try_from(mask_ent.ne[0]).unwrap();
        let masks: Vec<_> = self
            .l
            .raw(mask_ent)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_bits(u16::from_le_bytes(b)))
            .collect();
        let k = dequant_cache(cache_rows(&cache.k, KV_ROW_BYTES, 0, n_kv), KV_WIDTH);
        let v = dequant_cache(cache_rows(&cache.v, KV_ROW_BYTES, 0, n_kv), KV_WIDTH);
        // Dense mask padding is all -inf, so the active cache prefix suffices for the dot products.
        for (t, (q, want)) in query
            .as_chunks::<Q_WIDTH>()
            .0
            .iter()
            .zip(attn.as_chunks::<Q_WIDTH>().0.iter())
            .enumerate()
        {
            let mask = &masks[t * n_kv..(t + 1) * n_kv];
            let got = qsa::attention(q, &k, &v, Selection::Mask(mask), None, Attention::CoopMat);
            self.check("flash attention", t, &got, want);
            let sparse = qsa::attention(
                q,
                &k,
                &v,
                Selection::Cells(&selections[t]),
                None,
                Attention::CoopMat,
            );
            self.check("flash attention (cell list)", t, &sparse, want);
        }
        let pregate = self.named("attn_pregate", "RESHAPE");
        let gate = self.named("gate_reshaped", "CONT");
        let sigmoid = self.named("gate_sigmoid", "SIGMOID");
        let gated = self.named("attn_gated", "MUL");
        self.check("V inverse Hadamard", 0, &qsa::hadamard(&attn, 64), &pregate);
        self.check("gate sigmoid", 0, &qsa::gate_sigmoid(&gate), &sigmoid);
        self.check("apply gate", 0, &qsa::apply_gate(&pregate, &sigmoid), &gated);
        self.projection(
            "attn_output",
            &gated,
            &self.named("attn_output", "MUL_MAT"),
            q8_activation(self.n),
        );
    }
}

#[derive(Default)]
struct TopKStats {
    rows: usize,
    tied_rows: usize,
    tied_alternatives: usize,
    model_misses: usize,
}

fn check_top_k(scores: &[f32], oracle: &[usize], stats: &mut TopKStats) {
    let picks = qsa::top_pools(scores);
    let cutoff = scores[*picks.last().unwrap()];
    let a: BTreeSet<_> = picks.into_iter().collect();
    let b: BTreeSet<_> = oracle.iter().copied().collect();
    assert_eq!(a.len(), b.len());
    stats.rows += 1;
    if scores
        .iter()
        .enumerate()
        .any(|(i, &s)| s == cutoff && !a.contains(&i))
    {
        stats.tied_rows += 1;
    }
    let alternatives = a.symmetric_difference(&b).count();
    if alternatives > 0 {
        let ties = a
            .symmetric_difference(&b)
            .filter(|&&p| scores[p] == cutoff)
            .count();
        assert_eq!(alternatives, ties, "TOP_K differs away from cutoff {cutoff}");
        stats.tied_alternatives += ties / 2;
    }
}

fn selection_rows(
    l: &Layer<'_>,
    pos0: usize,
    n: usize,
    sparse: bool,
    report: &mut Report,
    stats: &mut TopKStats,
) -> Vec<Vec<i32>> {
    let scores = l.read(l.named("indexer_score", "LIGHTNING_INDEXER"));
    let top = l.named("indexer_top_k", "TOP_K");
    assert!(is_unordered_op(&top.op));
    let picks = l.dump.read_i32(top).unwrap();
    let query = l.read(l.named("indexer_q", "ROPE"));
    let key = l.read(l.named("indexer_k", "RESHAPE"));
    let n_pool = scores.len() / n;
    let keep = picks.len() / n;
    let selector = if sparse {
        l.named("indexer_cells", "TOP_K_CELLS")
    } else {
        l.named("indexer_sel", "TOP_K_MASK")
    };
    let want = l.raw(selector);
    let n_kv = if sparse {
        (pos0 + n).next_multiple_of(256)
    } else {
        usize::try_from(selector.ne[0]).unwrap()
    };
    let pools: Vec<_> = (0..n_pool)
        .map(|p| std::array::from_fn(|i| p * qsa::POOL_SIZE + i))
        .collect();
    let mut selected = Vec::new();
    for t in 0..n {
        let pos = pos0 + t;
        let visible = (pos + 1) / qsa::POOL_SIZE;
        let q = &query[t * IDX_Q_WIDTH..(t + 1) * IDX_Q_WIDTH];
        let scores = &scores[t * n_pool..(t + 1) * n_pool];
        let path = if n > 8 { Indexer::CoopMat } else { Indexer::Scalar };
        let mut mask = vec![f16::NEG_INFINITY; n_pool];
        mask[..visible].fill(f16::ZERO);
        let got = qsa::indexer_scores(q, &key, &mask, path);
        let at = format!("step {} layer {} token {t}", l.step, l.layer);
        report.add("indexer scores", n, &at, &got, scores);
        let top: Vec<_> = picks[t * keep..(t + 1) * keep]
            .iter()
            .map(|&p| usize::try_from(p).unwrap())
            .collect();
        check_top_k(scores, &top, stats);
        let got_scores = f32_values(&got);
        let model_picks = qsa::top_pools(&got_scores);
        let cutoff = scores[*qsa::top_pools(scores).last().unwrap()];
        let best: BTreeSet<_> = top.iter().copied().collect();
        let model: BTreeSet<_> = model_picks.into_iter().collect();
        stats.model_misses += usize::from(model.symmetric_difference(&best).any(|&p| scores[p] != cutoff));
        let tail: Vec<_> = (0..(pos + 1) % qsa::POOL_SIZE).map(|i| pos - i).collect();
        let cells = qsa::top_k_cells(scores, &top, &pools, &tail, n_kv);
        let row: Vec<u8> = if sparse {
            cells.iter().flat_map(|cell| cell.to_le_bytes()).collect()
        } else {
            qsa::top_k_mask(scores, &top, &pools, &tail, n_kv)
                .iter()
                .flat_map(|mask| mask.to_bits().to_le_bytes())
                .collect()
        };
        let bytes = row.len();
        assert_bytes(&at, &row, &want[t * bytes..(t + 1) * bytes]);
        selected.push(cells);
    }
    selected
}

#[test]
#[ignore = "needs bench_results/engine/oracle/short and models/ (CPU only)"]
fn qsa_short_matches_vulkan_oracle() {
    let dump = dump("short");
    let model = MappedModel::open(&dump.manifest.model).unwrap();
    let mut report = Report::default();
    let mut stats = TopKStats::default();
    for layer in (3..40).step_by(4) {
        let mut cache = Caches::default();
        for step in &dump.manifest.steps {
            let l = Layer::new(&dump, step.step, layer);
            let mut cx = Context {
                l,
                model: &model,
                pos0: step.pos0 as usize,
                n: step.n_tokens as usize,
                report: &mut report,
            };
            cx.caches(&mut cache);
            if ![0, 1, 9, 10].contains(&step.step) {
                continue;
            }
            let mixed = cx.rel(-1, "DSV4_HC_PRE");
            cx.main_projections(&mixed);
            cx.indexer(&mixed, &cache);
            let cells = selection_rows(&cx.l, cx.pos0, cx.n, false, cx.report, &mut stats);
            cx.attend(&cache, &cells);
        }
    }
    report.print();
    println!("short byte-exact SET_ROWS (K, V, raw and pooled indexer) across all 11 steps and 10 layers");
    println!(
        "TOP_K: {} rows, {} tied rows, {} tied alternatives, {} score-model misses",
        stats.rows, stats.tied_rows, stats.tied_alternatives, stats.model_misses
    );
    assert_eq!(stats.model_misses, 0);
    report.assert_tolerance();
}

#[test]
#[ignore = "needs bench_results/engine/oracle/needle (CPU only)"]
fn qsa_needle_indexer_and_cells_match_vulkan_oracle() {
    let dump = dump("needle");
    let mut report = Report::default();
    let mut stats = TopKStats::default();
    for step in &dump.manifest.steps[1..=4] {
        let l = Layer::new(&dump, step.step, 3);
        selection_rows(&l, step.pos0 as usize, 1, true, &mut report, &mut stats);
        // This capture retains only the results of the two attention output projections.
        // Verify the recorded readouts, without treating this as a numeric projection check.
        for layer in [3, 39] {
            let name = format!("attn_output-{layer}");
            let entry = dump.find(step.step, &name).next().unwrap();
            let raw = dump.read_raw(entry).unwrap();
            assert_eq!(format!("{:016x}", fnv1a64(&raw)), entry.fnv1a64);
            let output = floats(&raw);
            assert_eq!(output.len(), qsa::EMBED);
            assert!(output.iter().all(|v| v.is_finite()));
        }
    }
    report.print();
    println!(
        "needle TOP_K_CELLS: byte-exact; TOP_K {} rows, {} tied rows, {} tied alternatives, {} score-model misses",
        stats.rows, stats.tied_rows, stats.tied_alternatives, stats.model_misses
    );
    println!("needle attn_output-3/-39 payload hashes and finiteness verified; capture omits their inputs");
    assert_eq!(stats.model_misses, 0);
    report.assert_tolerance();
}
