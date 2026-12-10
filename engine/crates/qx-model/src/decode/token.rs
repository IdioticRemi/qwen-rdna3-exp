//! One-sequence n=1 decode. The complete trunk and head are recorded once per mode.

use super::*;
use anyhow::{Context, ensure};
use qx_gguf::{Model, Value};
use qx_kernels::qsa_get_rows_q5_k as get_rows;
use qx_ref::{dequant::QType, ple::HashConfig};
use qx_vk::{Kernel, KernelOptions, Recorded, RunReport};
use std::time::{Duration, Instant};

const LAYERS: u32 = 40;
const PLE_HEADS: usize = 16;
const PLE_WIDTH: usize = 128;
const MIB: u64 = 1 << 20;
const HEADROOM: u64 = 1024 * MIB;
// 127 MiB for both GDN representations, 4 MiB for QSA, plus scratch, per-allocation
// padding and driver overhead. Check the actual Vulkan requirements at each allocation.
const BEYOND_WEIGHTS: u64 = 256 * MIB;

#[derive(Clone, Copy, Debug)]
pub enum TokenMode {
    Faithful,
    OptCm1,
    OptScalar,
}

impl TokenMode {
    fn fusions(self) -> Fusions {
        match self {
            Self::Faithful => Fusions::default(),
            Self::OptCm1 | Self::OptScalar => Fusions {
                gdn: true,
                router: true,
                down: true,
                qkv: true,
                attention: matches!(self, Self::OptScalar),
            },
        }
    }
}

/// Snapshot entering the next token. QSA rows are packed Q8_0 and in physical cell order.
#[derive(Debug)]
pub enum MixerState<'a> {
    Gdn {
        history: &'a [f32],
        state: &'a [f32],
    },
    Qsa {
        index: &'a [u8],
        k: &'a [u8],
        v: &'a [u8],
    },
}

struct Engram<'a> {
    bytes: &'a [u8],
    multipliers: [u64; 3],
    offsets: [u64; PLE_HEADS],
    sizes: [u64; PLE_HEADS],
    eos: u32,
}

impl<'a> Engram<'a> {
    fn new(model: &Model, table: &'a MappedModel) -> Result<Self> {
        fn array<const N: usize>(model: &Model, suffix: &str) -> Result<[u64; N]> {
            let key = format!("qwen4exp.ple.{suffix}");
            let Some(Value::Array(values)) = model.get(&key) else {
                anyhow::bail!("missing {key}");
            };
            ensure!(values.len() == N, "expected {N} values in {key}");
            let mut out = [0; N];
            for (dst, val) in out.iter_mut().zip(values) {
                *dst = val.as_u64().with_context(|| format!("invalid {key} value"))?;
            }
            Ok(out)
        }

        let t = table.require("per_layer_token_embd.weight")?;
        ensure!(
            t.info.ty == GgmlType::Q8_0 && t.info.ne.len() == 2 && t.info.ne[0] == PLE_WIDTH as u64,
            "expected the host-mapped Q8_0 Engram table with {PLE_WIDTH}-wide rows"
        );
        ensure!(
            model.arch_u64("ple.heads_per_ngram") == Some(8),
            "expected eight heads per n-gram"
        );
        let offsets = array(model, "head_offsets")?;
        let sizes = array(model, "head_vocab_sizes")?;
        for (&offset, &size) in offsets.iter().zip(&sizes) {
            ensure!(
                size != 0 && offset.checked_add(size).is_some_and(|end| end <= t.info.ne[1]),
                "PLE head row range exceeds the mapped Engram table"
            );
        }
        Ok(Self {
            bytes: t.bytes,
            multipliers: array(model, "layer_multipliers")?,
            offsets,
            sizes,
            eos: u32::try_from(
                model
                    .arch_u64("ple.eos_token_id")
                    .context("missing PLE EOS token")?,
            )?,
        })
    }

    fn gather(&self, token: u32, previous: &[Option<u32>; 2]) -> Result<Vec<f32>> {
        let hash = HashConfig {
            multipliers: &self.multipliers,
            heads_per_ngram: 8,
            head_offsets: &self.offsets,
            head_vocab_sizes: &self.sizes,
            eos: self.eos,
            image: None,
        };
        let rows = hash.rows(Some(token), previous);
        Ok(qx_ref::ple::gather(QType::Q8_0, self.bytes, PLE_WIDTH, &rows)?)
    }
}

/// GPU-resident trunk and scratch storage, with the Engram lookup table mapped on the host.
pub struct TokenPlan<'a> {
    layers: Vec<Layer>,
    decode: Decode,
    ple: ple::Ple,
    head: head::Head,
    engram: Engram<'a>,
    position: Position,
    embedding: GpuTensor,
    get_rows: Kernel,
    repeat: UnaryKernel,
    token_row: Buffer,
    input: Buffer,
    input_norm: Buffer,
    ple_lookup: Buffer,
    snapshot: Buffer,
    routes: Buffer,
}

impl<'a> TokenPlan<'a> {
    /// Estimate all trunk tensors plus device allocation overhead before uploading any weights.
    pub fn required_vram(model: &MappedModel) -> u64 {
        model
            .model()
            .tensors()
            .filter(|(_, t)| {
                t.name.starts_with("output")
                    || t.name == "token_embd.weight"
                    || t.name
                        .strip_prefix("blk.")
                        .and_then(|s| s.split_once('.'))
                        .and_then(|(id, _)| id.parse::<u32>().ok())
                        .is_some_and(|id| id < LAYERS)
            })
            .map(|(_, t)| t.nbytes)
            .sum::<u64>()
            + BEYOND_WEIGHTS
    }

    pub fn load(gpu: &mut Gpu, model: &MappedModel, table: &'a MappedModel) -> Result<Self> {
        let requested = Self::required_vram(model);
        gpu.check_vram(requested, HEADROOM)
            .context("Phase 3a preflight before model allocation")?;
        let engram = Engram::new(model.model(), table)?;
        let t = model.require("token_embd.weight")?;
        ensure!(
            t.info.ty == q5_k() && t.info.ne == [u64::from(WIDTH), u64::from(head::VOCAB)],
            "unexpected token_embd layout"
        );

        let layers = (0..LAYERS)
            .map(|id| Layer::upload(gpu, model, id).with_context(|| format!("upload block {id}")))
            .collect::<Result<_>>()?;

        Ok(Self {
            layers,
            decode: Decode::new(gpu)?,
            ple: ple::Ple::new(gpu, model)?,
            head: head::Head::new(gpu, model)?,
            engram,
            position: Position::new(gpu)?,
            embedding: GpuTensor::upload(gpu, model, "token_embd.weight")?,
            get_rows: Kernel::new(gpu, &get_rows::META, &KernelOptions::default())?,
            repeat: UnaryKernel::new(gpu, Unary::Repeat, false)?,
            token_row: dest(gpu, WIDTH)?,
            input: dest(gpu, WIDE)?,
            input_norm: dest(gpu, WIDE)?,
            ple_lookup: Buffer::new(gpu, u64::from(WIDTH) * 4, MemoryKind::DeviceMapped)?,
            snapshot: Buffer::new(gpu, u64::from(LAYERS * WIDE * 4), MemoryKind::HostReadback)?,
            routes: Buffer::new(gpu, u64::from(LAYERS * SLOTS * 4), MemoryKind::HostReadback)?,
        })
    }

    pub fn restore_mixer(
        &mut self,
        gpu: &mut Gpu,
        layer: u32,
        next_pos: u32,
        state: MixerState<'_>,
    ) -> Result<()> {
        ensure!(next_pos < CONTEXT, "snapshot starts outside the short context");
        let layer = self
            .layers
            .get_mut(layer as usize)
            .context("invalid layer index")?;
        match (&mut layer.mixer, state) {
            (Mixer::Gdn(w), MixerState::Gdn { history, state }) => {
                ensure!(
                    std::mem::size_of_val(history) as u64 == w.history.size(),
                    "invalid GDN convolution history"
                );
                ensure!(
                    std::mem::size_of_val(state) as u64 == w.state.size(),
                    "invalid GDN state"
                );
                let (slots, _) = ring_conv_slots(next_pos);
                let mut ring = vec![0.0; 4 * WIDE as usize];
                for (channel, taps) in history.as_chunks::<3>().0.iter().enumerate() {
                    for (slot, &tap) in slots.into_iter().zip(taps) {
                        ring[slot * WIDE as usize + channel] = tap;
                    }
                }
                gpu.upload(&mut w.history, history)?;
                gpu.upload(&mut w.opt_ring, &ring)?;
                gpu.upload(&mut w.state, state)?;
                gpu.upload(&mut w.opt_state, state)?;
            }
            (Mixer::Qsa(w), MixerState::Qsa { index, k, v }) => {
                for (buf, data) in [(&mut w.index, index), (&mut w.k_cache, k), (&mut w.v_cache, v)] {
                    ensure!(data.len() as u64 == buf.size(), "invalid padded QSA cache length");
                    gpu.upload(buf, data)?;
                }
            }
            _ => anyhow::bail!("mixer snapshot kind does not match block {}", layer.id),
        }
        Ok(())
    }

    pub fn restore_ple(&mut self, gpu: &mut Gpu, history: &[f32]) -> Result<()> {
        ensure!(
            std::mem::size_of_val(history) as u64 == self.ple.history.size(),
            "invalid Engram convolution history"
        );
        gpu.upload(&mut self.ple.history, history)?;
        Ok(())
    }

    /// Borrow the plan exclusively until this recording is dropped. A fresh plan starts at
    /// position zero. For a seeded run the caller restores each mixer and the PLE history first.
    /// Predecessors are newest first.
    pub fn record(
        &mut self,
        gpu: &Gpu,
        mode: TokenMode,
        capture: bool,
        pos: u32,
        previous: [Option<u32>; 2],
    ) -> Result<TokenReplay<'_>> {
        ensure!(
            pos < CONTEXT,
            "short decode position {pos} exceeds capacity {CONTEXT}"
        );
        let mut failure = None;
        let result = gpu.record(|r| {
            if let Err(e) = self.record_token(r, mode, capture) {
                failure = Some(e);
                return Err(qx_vk::Error::Invalid("token graph recording failed".into()));
            }
            Ok(())
        });
        if let Some(e) = failure {
            return Err(e);
        }
        Ok(TokenReplay {
            plan: self,
            recording: result?,
            pos,
            previous,
            capture,
            usable: true,
        })
    }

    fn record_token<'b>(&'b self, r: &mut Recorder<'b>, mode: TokenMode, capture: bool) -> Result<()> {
        let replay = Replay {
            marks: false,
            fusions: mode.fusions(),
        };
        r.timestamp("begin")?;
        // Carries persistent state and scratch hazards over from the previous submit.
        r.barrier();
        r.dispatch_ranges(
            &self.get_rows,
            &[
                self.embedding.all(),
                self.position.binding(9),
                (&self.token_row).into(),
            ],
            &get_rows::Push {
                ne: WIDTH,
                ne00: WIDTH,
                ne01: head::VOCAB,
                ne02: 1,
                ne03: 1,
                nb00: 1,
                nb01: WIDTH / 256,
                nb02: WIDTH / 256 * head::VOCAB,
                ne10: 1,
                ne11: 1,
                ne12: 1,
                ne13: 1,
                nb10: 1,
                ne20: WIDTH,
                ne21: 1,
                ne22: 1,
                ne23: 1,
                nb20: 1,
                nb21: WIDTH,
                ..Default::default()
            },
            [WIDTH / 1024, 1, 1],
        )?;
        r.barrier();
        self.repeat.record(
            r,
            view((&self.token_row).into(), WIDTH, 1),
            view((&self.input).into(), WIDTH, 4),
        )?;
        r.barrier();

        let mut residual = (&self.input).into();
        let mut norm = (&self.input_norm).into();
        self.decode
            .normalize(r, residual, self.layers[0].attention_gamma(), norm)?;
        r.barrier();
        for l in &self.layers {
            if l.id == 1 {
                self.ple
                    .record(r, residual, (&self.ple_lookup).into(), false, false)?;
                residual = (&self.ple.result).into();
                norm = (&self.input_norm).into();
                self.decode.normalize(r, residual, l.attention_gamma(), norm)?;
                r.barrier();
            }
            // PLE precedes layer 1's RMS. The output head has its own normalization.
            let next_gamma = if l.id == 0 {
                None
            } else {
                self.layers.get(l.id as usize + 1).map(Layer::attention_gamma)
            };
            self.decode.record(
                r,
                l,
                LayerInputs {
                    residual,
                    norm,
                    next_gamma,
                    position: &self.position,
                    direct_indexer: false,
                    replay,
                    layer_marks: false,
                },
            )?;
            residual = self.decode.output().into();
            norm = self.decode.next_norm().into();
            if capture {
                r.copy_range(residual, sub(&self.snapshot, l.id * WIDE, WIDE))?;
                r.copy_range(self.decode.routing_ids(), sub(&self.routes, l.id * SLOTS, SLOTS))?;
                r.barrier();
            }
        }
        self.head.record(r, residual, false, false)?;
        r.host_read_barrier();
        r.timestamp("end")?;
        Ok(())
    }
}

/// Replays exactly the recorded commands on each token while advancing one sequence.
pub struct TokenReplay<'a> {
    plan: &'a TokenPlan<'a>,
    recording: Recorded<'a>,
    pos: u32,
    previous: [Option<u32>; 2],
    capture: bool,
    usable: bool,
}

#[derive(Debug)]
pub struct TokenStep {
    pub argmax: u32,
    pub report: RunReport,
    /// Host time for the parameter writes, Engram gather, submit/wait and argmax readback.
    pub wall: Duration,
}

impl TokenReplay<'_> {
    pub fn step(&mut self, gpu: &mut Gpu, token: u32) -> Result<TokenStep> {
        ensure!(
            self.usable,
            "a prior submission failed; restore the sequence before retrying"
        );
        ensure!(token < head::VOCAB, "token {token} exceeds vocabulary");
        let start = Instant::now();
        self.plan.position.write(self.pos, token)?;
        self.plan
            .ple_lookup
            .write(0, &self.plan.engram.gather(token, &self.previous)?)?;
        self.usable = false;
        let report = gpu.replay(&self.recording)?;
        let mut argmax = [0];
        self.plan.head.ids.read(0, &mut argmax)?;
        let wall = start.elapsed();
        self.pos += 1;
        self.previous = [Some(token), self.previous[0]];
        self.usable = true;
        Ok(TokenStep {
            argmax: argmax[0],
            report,
            wall,
        })
    }

    pub fn layer(&self, layer: u32, hidden: &mut [f32], ids: &mut [i32; SLOTS as usize]) -> Result<()> {
        ensure!(
            self.capture && layer < LAYERS && hidden.len() == WIDE as usize,
            "invalid diagnostic layer read"
        );
        self.plan.snapshot.read(u64::from(layer * WIDE * 4), hidden)?;
        self.plan.routes.read(u64::from(layer * SLOTS * 4), ids)?;
        Ok(())
    }

    pub fn logits(&self, gpu: &mut Gpu) -> Result<Vec<f32>> {
        Ok(gpu.download(&self.plan.head.logits)?)
    }
}

impl std::fmt::Debug for TokenPlan<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenPlan")
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for TokenReplay<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenReplay")
            .field("position", &self.pos)
            .finish_non_exhaustive()
    }
}
