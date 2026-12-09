//! `qx-oracle`: reads `qx-oracle-v1` tensor dumps (see `FORMAT.md`) produced by the llama.cpp
//! fork's `llama-dump-tensors`, validates them, and provides the comparison metrics from
//! `engine/PLAN.md` §5.

pub mod metrics;

use qx_gguf::{GgmlType, Model, Value};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "qx-oracle-v1";
pub const PAYLOAD_ALIGN: u64 = 64;
/// Name of the logits tensor in llama.cpp graphs.
pub const LOGITS: &str = "result_output";

#[derive(Debug)]
pub enum Error {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Json { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Invalid(m) => write!(f, "invalid oracle dump: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Deserialize)]
pub struct KvType {
    pub k: String,
    pub v: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Step {
    pub step: u32,
    pub kind: String,
    pub pos0: u32,
    pub n_tokens: u32,
    pub token_range: [u32; 2],
    pub argmax: Vec<i64>,
    pub n_outputs: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntry {
    pub step: u32,
    pub seq: u32,
    pub name: String,
    pub op: String,
    #[serde(rename = "type")]
    pub ty: String,
    pub ne: [u64; 4],
    pub offset: u64,
    pub nbytes: u64,
    pub fnv1a64: String,
    /// Graph sources in ggml slot order, null slots omitted (optional field, patch 0030).
    #[serde(default)]
    pub src: Vec<SrcRef>,
    /// Backing tensor of a view (optional field, patch 0030).
    #[serde(default)]
    pub view_src: Option<SrcRef>,
}

/// One graph source of a dumped tensor (`FORMAT.md`, "Optional fields").
#[derive(Debug, Clone, Deserialize)]
pub struct SrcRef {
    pub name: String,
    pub op: String,
    pub ne: [u64; 4],
    /// `(step, seq)` of the latest earlier dump of this exact tensor object, if any.
    /// `None` for weights, graph inputs, scheduler copies and filtered-out nodes.
    pub dumped: Option<[u32; 2]>,
}

impl SrcRef {
    pub fn key(&self) -> Option<(u32, u32)> {
        self.dumped.map(|[s, q]| (s, q))
    }
}

impl TensorEntry {
    pub fn ggml_type(&self) -> Option<GgmlType> {
        GgmlType::from_name(&self.ty)
    }

    pub fn n_elements(&self) -> u64 {
        self.ne.iter().product()
    }

    /// Layer index from a `name-<il>` suffix (llama.cpp's `cb(t, "name", il)` convention).
    pub fn layer(&self) -> Option<u32> {
        let (_, suffix) = self.name.rsplit_once('-')?;
        suffix.parse().ok()
    }

    /// Name without the `-<il>` layer suffix.
    pub fn base_name(&self) -> &str {
        match self.layer() {
            Some(_) => self.name.rsplit_once('-').map_or(&self.name, |(b, _)| b),
            None => &self.name,
        }
    }

    pub fn key(&self) -> (u32, u32) {
        (self.step, self.seq)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub case: String,
    #[serde(default)]
    pub created_utc: String,
    pub llama_commit: String,
    pub model: String,
    #[serde(default)]
    pub args: Vec<String>,
    pub n_ctx: u64,
    pub kv_type: KvType,
    pub tokens: Vec<i64>,
    pub steps: Vec<Step>,
    pub tensors: Vec<TensorEntry>,
}

/// An opened, structurally validated dump.
#[derive(Debug)]
pub struct Dump {
    pub dir: PathBuf,
    pub manifest: Manifest,
    data_path: PathBuf,
    data_size: u64,
    /// `(step, seq)` -> index into `manifest.tensors`.
    index: HashMap<(u32, u32), usize>,
}

/// FNV-1a 64-bit hash (the dump's per-payload checksum).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl Dump {
    /// Open `dir/manifest.json` + `dir/tensors.bin` and validate structure (no payload reads).
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let mpath = dir.join("manifest.json");
        let file = File::open(&mpath).map_err(|source| Error::Io {
            path: mpath.clone(),
            source,
        })?;
        let manifest: Manifest =
            serde_json::from_reader(BufReader::new(file)).map_err(|source| Error::Json {
                path: mpath.clone(),
                source,
            })?;
        let data_path = dir.join("tensors.bin");
        let data_size = std::fs::metadata(&data_path)
            .map_err(|source| Error::Io {
                path: data_path.clone(),
                source,
            })?
            .len();
        let index = manifest
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.key(), i))
            .collect();
        let dump = Self {
            dir,
            manifest,
            data_path,
            data_size,
            index,
        };
        let problems = dump.structural_problems();
        if !problems.is_empty() {
            return Err(Error::Invalid(format!(
                "{} problem(s) in {}:\n  {}",
                problems.len(),
                dump.dir.display(),
                problems.join("\n  ")
            )));
        }
        Ok(dump)
    }

    fn structural_problems(&self) -> Vec<String> {
        let m = &self.manifest;
        let mut p = Vec::new();
        if m.format != FORMAT {
            p.push(format!("format {:?}, expected {FORMAT:?}", m.format));
        }
        // steps: contiguous, consistent token ranges
        let mut next_token = 0u32;
        for (i, s) in m.steps.iter().enumerate() {
            if s.step as usize != i {
                p.push(format!("step index {} at position {i}", s.step));
            }
            let [a, b] = s.token_range;
            if a != next_token || b < a || b - a != s.n_tokens || b as usize > m.tokens.len() {
                p.push(format!(
                    "step {i}: token_range {:?} inconsistent (expected start {next_token}, n_tokens {})",
                    s.token_range, s.n_tokens
                ));
            }
            if s.pos0 != a {
                p.push(format!("step {i}: pos0 {} != token_range start {a}", s.pos0));
            }
            next_token = b;
        }
        // tensors: known types, exact sizes, aligned, in-bounds, non-overlapping, unique keys
        let mut keys = HashSet::new();
        let mut spans: Vec<(u64, u64, &str)> = Vec::new();
        let mut logits_steps = HashSet::new();
        for t in &m.tensors {
            if !keys.insert(t.key()) {
                p.push(format!("duplicate (step, seq) {:?} ({})", t.key(), t.name));
            }
            if t.step as usize >= m.steps.len() {
                p.push(format!("{}: step {} out of range", t.name, t.step));
            }
            match t.ggml_type().and_then(|ty| ty.row_bytes(&t.ne)) {
                None => p.push(format!(
                    "{}: type {} / ne {:?} not representable",
                    t.name, t.ty, t.ne
                )),
                Some(n) if n != t.nbytes => p.push(format!(
                    "{}: nbytes {} but {} {:?} needs {n}",
                    t.name, t.nbytes, t.ty, t.ne
                )),
                Some(_) => {}
            }
            if t.offset % PAYLOAD_ALIGN != 0 {
                p.push(format!(
                    "{}: offset {} not {PAYLOAD_ALIGN}-aligned",
                    t.name, t.offset
                ));
            }
            if t.offset + t.nbytes > self.data_size {
                p.push(format!("{}: payload past end of tensors.bin", t.name));
            }
            if t.fnv1a64.len() != 16 || u64::from_str_radix(&t.fnv1a64, 16).is_err() {
                p.push(format!("{}: bad fnv1a64 {:?}", t.name, t.fnv1a64));
            }
            if t.name == LOGITS {
                logits_steps.insert(t.step);
            }
            spans.push((t.offset, t.offset + t.nbytes, &t.name));
            for s in t.src.iter().chain(t.view_src.as_ref()) {
                let Some(k) = s.key() else { continue };
                match self.entry(k.0, k.1) {
                    None => p.push(format!("{}: src {} -> {k:?} not in dump", t.name, s.name)),
                    Some(e) if k >= t.key() || e.name != s.name || e.ne != s.ne => p.push(format!(
                        "{}: src {} -> {k:?} mismatched ({} {:?})",
                        t.name, s.name, e.name, e.ne
                    )),
                    Some(_) => {}
                }
            }
        }
        spans.sort_unstable();
        for w in spans.windows(2) {
            if w[0].1 > w[1].0 {
                p.push(format!("payloads overlap: {} and {}", w[0].2, w[1].2));
            }
        }
        for s in &m.steps {
            if !logits_steps.contains(&s.step) {
                p.push(format!("step {}: no {LOGITS} tensor", s.step));
            }
        }
        p.truncate(50);
        p
    }

    pub fn tensors(&self) -> &[TensorEntry] {
        &self.manifest.tensors
    }

    /// The entry recorded at `(step, seq)`.
    pub fn entry(&self, step: u32, seq: u32) -> Option<&TensorEntry> {
        self.index.get(&(step, seq)).map(|&i| &self.manifest.tensors[i])
    }

    /// The dumped entry a source descriptor points at (`None` if it was not dumped).
    pub fn resolve(&self, s: &SrcRef) -> Option<&TensorEntry> {
        s.key().and_then(|(step, seq)| self.entry(step, seq))
    }

    /// `t`'s sources resolved to dumped entries, in ggml slot order (null slots omitted).
    pub fn srcs<'a>(
        &'a self,
        t: &'a TensorEntry,
    ) -> impl Iterator<Item = (&'a SrcRef, Option<&'a TensorEntry>)> + 'a {
        t.src.iter().map(move |s| (s, self.resolve(s)))
    }

    /// All entries with this exact name in `step` (in evaluation order).
    pub fn find<'a>(&'a self, step: u32, name: &'a str) -> impl Iterator<Item = &'a TensorEntry> + 'a {
        self.manifest
            .tensors
            .iter()
            .filter(move |t| t.step == step && t.name == name)
    }

    pub fn read_raw(&self, t: &TensorEntry) -> Result<Vec<u8>> {
        let io_err = |source| Error::Io {
            path: self.data_path.clone(),
            source,
        };
        let mut f = File::open(&self.data_path).map_err(io_err)?;
        f.seek(SeekFrom::Start(t.offset)).map_err(io_err)?;
        let mut buf =
            vec![0u8; usize::try_from(t.nbytes).map_err(|_| Error::Invalid("payload too large".into()))?];
        f.read_exact(&mut buf).map_err(io_err)?;
        Ok(buf)
    }

    /// Payload as `f32` (from f32 / f16 / bf16). Quantized and integer types are rejected.
    pub fn read_f32(&self, t: &TensorEntry) -> Result<Vec<f32>> {
        let raw = self.read_raw(t)?;
        let ty = t
            .ggml_type()
            .ok_or_else(|| Error::Invalid(format!("unknown type {}", t.ty)))?;
        Ok(match ty {
            GgmlType::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            GgmlType::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect(),
            GgmlType::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect(),
            other => {
                return Err(Error::Invalid(format!(
                    "{}: cannot read {} as f32",
                    t.name,
                    other.name()
                )));
            }
        })
    }

    /// Payload as `i32` (from i32 tensors, e.g. router expert ids).
    pub fn read_i32(&self, t: &TensorEntry) -> Result<Vec<i32>> {
        if t.ggml_type() != Some(GgmlType::I32) {
            return Err(Error::Invalid(format!("{}: {} is not i32", t.name, t.ty)));
        }
        Ok(self
            .read_raw(t)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }

    /// Stream every payload and check its FNV-1a hash. Returns names of mismatching tensors.
    pub fn verify_hashes(&self) -> Result<Vec<String>> {
        let io_err = |source| Error::Io {
            path: self.data_path.clone(),
            source,
        };
        let mut f = BufReader::with_capacity(8 << 20, File::open(&self.data_path).map_err(io_err)?);
        let mut order: Vec<&TensorEntry> = self.manifest.tensors.iter().collect();
        order.sort_by_key(|t| t.offset);
        let mut pos = 0u64;
        let mut bad = Vec::new();
        let mut buf = Vec::new();
        for t in order {
            f.seek_relative(i64::try_from(t.offset - pos).unwrap_or(i64::MAX))
                .map_err(io_err)?;
            buf.resize(usize::try_from(t.nbytes).unwrap_or(usize::MAX), 0);
            f.read_exact(&mut buf).map_err(io_err)?;
            pos = t.offset + t.nbytes;
            if format!("{:016x}", fnv1a64(&buf)) != t.fnv1a64 {
                bad.push(format!("step {} seq {} {}", t.step, t.seq, t.name));
            }
        }
        Ok(bad)
    }

    /// Checks against the model's GGUF metadata: vocab size, layer indices, token ids.
    pub fn model_problems(&self, model: &Model) -> Vec<String> {
        let mut p = Vec::new();
        let n_vocab = model
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .map(<[Value]>::len);
        let n_layer = model.arch_u64("block_count");
        let Some(n_vocab) = n_vocab else {
            return vec!["model has no tokenizer.ggml.tokens".into()];
        };
        for (i, &tok) in self.manifest.tokens.iter().enumerate() {
            if usize::try_from(tok).map_or(true, |t| t >= n_vocab) {
                p.push(format!("token[{i}] = {tok} outside vocab {n_vocab}"));
                break;
            }
        }
        // A step with more tokens than n_ubatch evaluates the graph several times; each evaluation
        // emits its own (possibly zero-row) logits tensor. Rows summed over the step must equal
        // n_outputs.
        let mut logit_rows = vec![0u64; self.manifest.steps.len()];
        for t in self.tensors() {
            if t.name == LOGITS {
                if usize::try_from(t.ne[0]) != Ok(n_vocab) || t.ne[2] != 1 || t.ne[3] != 1 {
                    p.push(format!(
                        "step {}: logits ne {:?}, expected [{n_vocab}, rows, 1, 1]",
                        t.step, t.ne
                    ));
                }
                logit_rows[t.step as usize] += t.ne[1];
            }
            if let (Some(il), Some(n)) = (t.layer(), n_layer)
                && u64::from(il) >= n
            {
                p.push(format!("{}: layer {il} >= block_count {n}", t.name));
            }
        }
        for (s, rows) in self.manifest.steps.iter().zip(logit_rows) {
            if rows != u64::from(s.n_outputs) {
                p.push(format!(
                    "step {}: {rows} logits rows in total, n_outputs {}",
                    s.step, s.n_outputs
                ));
            }
        }
        p.truncate(50);
        p
    }

    /// Rows of logits produced in `step`, concatenated in evaluation order (`n_vocab` per row).
    pub fn step_logits(&self, step: u32) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for t in self.find(step, LOGITS).filter(|t| t.ne[1] > 0) {
            out.extend(self.read_f32(t)?);
        }
        Ok(out)
    }

    /// Per-step count and bytes of tensors grouped by base name (for summaries).
    pub fn summary(&self) -> BTreeMap<(u32, String), (u32, u64)> {
        let mut s = BTreeMap::new();
        for t in self.tensors() {
            let e = s.entry((t.step, t.base_name().to_string())).or_insert((0, 0));
            e.0 += 1;
            e.1 += t.nbytes;
        }
        s
    }
}

/// Result of comparing two dumps of the same case by `(step, seq, name)` hashes.
#[derive(Debug, Default)]
pub struct DumpDiff {
    /// Bit-identical payloads.
    pub matched: usize,
    /// Payloads of [`is_unordered_op`] ops that differ in bytes but hold the same set per row.
    pub set_equal: usize,
    /// `(step, seq, name)` of tensors present in both with different hashes, in evaluation order.
    pub mismatched: Vec<(u32, u32, String)>,
    /// Present in only one dump (or with a different name at that key).
    pub unpaired: Vec<String>,
}

/// Ops whose output rows are *sets*: element order within a row is unspecified (the Vulkan radix
/// `TOP_K` assigns output slots with `atomicAdd`). Their consumers canonicalise the order
/// (`TOP_K_CELLS` output is bit-reproducible), so these payloads are compared as sorted rows.
pub fn is_unordered_op(op: &str) -> bool {
    op == "TOP_K"
}

fn sort_rows(v: &mut [i32], row: usize) {
    for r in v.chunks_mut(row.max(1)) {
        r.sort_unstable();
    }
}

/// Reproducibility comparison (the Phase 1 gate): bit-identical payloads, except that
/// [`is_unordered_op`] payloads only need identical per-row sets.
pub fn diff_hashes(a: &Dump, b: &Dump) -> Result<DumpDiff> {
    let index: BTreeMap<(u32, u32), &TensorEntry> = b.tensors().iter().map(|t| (t.key(), t)).collect();
    let mut d = DumpDiff::default();
    let mut seen = HashSet::new();
    for t in a.tensors() {
        match index.get(&t.key()) {
            Some(u) if u.name == t.name => {
                seen.insert(t.key());
                let same_shape = u.ne == t.ne && u.ty == t.ty && u.op == t.op;
                if same_shape && u.fnv1a64 == t.fnv1a64 {
                    d.matched += 1;
                } else if same_shape && is_unordered_op(&t.op) && t.ty == "i32" {
                    let row = usize::try_from(t.ne[0]).unwrap_or(1);
                    let (mut x, mut y) = (a.read_i32(t)?, b.read_i32(u)?);
                    sort_rows(&mut x, row);
                    sort_rows(&mut y, row);
                    if x == y {
                        d.set_equal += 1;
                    } else {
                        d.mismatched.push((t.step, t.seq, t.name.clone()));
                    }
                } else {
                    d.mismatched.push((t.step, t.seq, t.name.clone()));
                }
            }
            _ => d
                .unpaired
                .push(format!("A step {} seq {} {}", t.step, t.seq, t.name)),
        }
    }
    for t in b.tensors().iter().filter(|t| !seen.contains(&t.key())) {
        d.unpaired
            .push(format!("B step {} seq {} {}", t.step, t.seq, t.name));
    }
    d.mismatched.sort_unstable();
    Ok(d)
}

#[cfg(test)]
mod tests;
