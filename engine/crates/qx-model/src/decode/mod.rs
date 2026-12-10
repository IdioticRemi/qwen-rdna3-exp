//! Shared trunk decode chains and the short-context static token plan.

use crate::ops::{hc_gdn::*, matvec::*, opt::*};
use crate::weights::GpuTensor;
use anyhow::Result;
use qx_gguf::{GgmlType, MappedModel};
use qx_vk::{BufRef, Buffer, Gpu, MemoryKind, Recorder};

pub const WIDTH: u32 = 2048;
pub const WIDE: u32 = WIDTH * 4;
const FFN: u32 = 512;
const EXPERTS: u32 = 256;
const SLOTS: u32 = 8;
pub const EPS: f32 = 1e-6;

const HC_DOWN: &str = "MUL_MAT_SCALE MUL_MAT_VEC q8_0 m=260 n=1 k=8192";
const HC_PRE: &str = "Q6_K_HC_PRE DSV4_HC_PRE";
const HC_POST: &str = "HC_POST_SIGMOID_RMS_NORM SIGMOID";
const MIX_OUT: &str = "MUL_MAT_VEC q8_0 m=2048 n=1 k=4096";

// Each adjacent timestamp interval includes the preceding node's synchronization, as in
// the fork logger. A node may contain extra dispatches (quantization or split-K reduction).
macro_rules! node {
    ($rec:expr, $marks:expr, $name:expr, $key:expr, $record:expr) => {{
        $record?;
        if $marks {
            $rec.timestamp(concat_label($name, $key))?;
        }
        $rec.barrier();
    }};
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Fusions {
    pub gdn: bool,
    pub router: bool,
    pub down: bool,
    pub qkv: bool,
    pub attention: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Replay {
    pub marks: bool,
    pub fusions: Fusions,
}

mod attention;
pub mod head;
pub mod ple;
mod token;

pub use token::{MixerState, TokenMode, TokenPlan, TokenReplay, TokenStep};

fn concat_label(name: &str, key: &str) -> String {
    format!("{name}\t{key}")
}

fn matrix(m: u32, k: u32) -> MatrixShape {
    MatrixShape { m, k, n: 1 }
}

fn dense(gpu: &Gpu, m: u32, k: u32, ty: GgmlType) -> Result<Dense> {
    Dense::new(gpu, matrix(m, k), ty)
}

pub fn dest(gpu: &Gpu, words: u32) -> qx_vk::Result<Buffer> {
    device_buffer(gpu, 4 * u64::from(words))
}

fn device_buffer(gpu: &Gpu, bytes: u64) -> qx_vk::Result<Buffer> {
    Buffer::new(gpu, bytes, MemoryKind::Device)
}

fn upload<T: bytemuck::Pod>(gpu: &mut Gpu, data: &[T]) -> qx_vk::Result<Buffer> {
    let mut buffer = device_buffer(gpu, std::mem::size_of_val(data) as u64)?;
    gpu.upload(&mut buffer, data)?;
    Ok(buffer)
}

pub fn view(buf: BufRef<'_>, width: u32, rows: u32) -> View<'_> {
    View::contiguous(buf, [width, rows, 1, 1]).unwrap()
}

pub fn sub(buf: &Buffer, offset: u32, words: u32) -> BufRef<'_> {
    buf.slice(4 * u64::from(offset), 4 * u64::from(words)).unwrap()
}

fn q4_k() -> GgmlType {
    GgmlType::from_id(12).unwrap()
}

fn q5_k() -> GgmlType {
    GgmlType::from_id(13).unwrap()
}

struct Weights<'a> {
    gpu: &'a mut Gpu,
    model: &'a MappedModel,
    layer: u32,
}

impl Weights<'_> {
    fn get(&mut self, suffix: &str) -> Result<GpuTensor> {
        GpuTensor::upload(self.gpu, self.model, &format!("blk.{}.{suffix}", self.layer))
    }
}

struct HcWeights {
    down: GpuTensor,
    up: GpuTensor,
}

impl HcWeights {
    fn upload(w: &mut Weights<'_>, part: &str) -> Result<Self> {
        Ok(Self {
            down: w.get(&format!("hc_{part}_down_inject.weight"))?,
            up: w.get(&format!("hc_{part}_up.weight"))?,
        })
    }
}

struct HcBuffers {
    rank_inject: Buffer,
    mixed: Buffer,
}

impl HcBuffers {
    fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            rank_inject: dest(gpu, 260)?,
            mixed: dest(gpu, WIDTH)?,
        })
    }
}

struct Hc {
    down: Dense,
    pre: Q6HcPre,
    post: HcPostNorm,
    post_only: HcPost,
}

impl Hc {
    fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            down: dense(gpu, 260, WIDE, GgmlType::Q8_0)?,
            pre: Q6HcPre::new(gpu, 1)?,
            post: HcPostNorm::new(gpu, false)?,
            post_only: HcPost::new(gpu, false)?,
        })
    }

    fn mix<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a HcWeights,
        x: BufRef<'a>,
        b: &'a HcBuffers,
        marks: bool,
    ) -> Result<()> {
        node!(
            r,
            marks,
            "HC down + scale",
            HC_DOWN,
            self.down
                .record_scaled(r, w.down.all(), x, (&b.rank_inject).into(), 0.25)
        );
        node!(
            r,
            marks,
            "HC pre (Q6_K, SiLU, mix)",
            HC_PRE,
            self.pre
                .record(r, w.up.all(), (&b.rank_inject).into(), x, (&b.mixed).into(), 0.25)
        );
        Ok(())
    }

    fn combine<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        x: BufRef<'a>,
        b: &'a HcBuffers,
        branch: BufRef<'a>,
        gamma: Option<BufRef<'a>>,
        out: HcPostNormOutputs<'a>,
    ) -> qx_vk::Result<()> {
        let inputs = HcPostInputs {
            branch,
            residual: x,
            inject: (&b.rank_inject).into(),
            inject_offset: 256,
            inject_stride: 260,
        };
        let scale = [1.0, 2.0];
        if let Some(gamma) = gamma {
            self.post.record(r, inputs, gamma, out, 1, scale)
        } else {
            self.post_only.record(
                r,
                inputs,
                HcPostGate::Sigmoid { combine: None, scale },
                out.post,
                1,
            )
        }
    }
}

struct MoeWeights {
    router: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    shared_gate: GpuTensor,
    shared_up: GpuTensor,
    shared_down: GpuTensor,
    shared_dot: GpuTensor,
}

impl MoeWeights {
    fn upload(w: &mut Weights<'_>) -> Result<Self> {
        Ok(Self {
            router: w.get("ffn_gate_inp.weight")?,
            gate: w.get("ffn_gate_exps.weight")?,
            up: w.get("ffn_up_exps.weight")?,
            down: w.get("ffn_down_exps.weight")?,
            shared_gate: w.get("ffn_gate_shexp.weight")?,
            shared_up: w.get("ffn_up_shexp.weight")?,
            shared_down: w.get("ffn_down_shexp.weight")?,
            shared_dot: w.get("ffn_gate_inp_shexp.weight")?,
        })
    }
}

struct Moe {
    router: RouterTop8,
    opt_router: MoeRouterQ8,
    opt_down: MoeDownSharedFuse,
    opt_scratch: Buffer,
    opt_gate: Buffer,
    quantize: QuantizeQ8_1,
    glu: RoutedGlu,
    down: Indexed,
    sum: MultiAdd,
    shared_glu: SharedGlu,
    shared_down: Dense,
    shared_dot: SharedDotAdd,
    scratch: Buffer,
    ids: Buffer,
    route: Buffer,
    q8: Buffer,
    routed_glu: Buffer,
    weighted: Buffer,
    routed: Buffer,
    shared_hidden: Buffer,
    shared: Buffer,
    result: Buffer,
}

impl Moe {
    fn new(gpu: &mut Gpu) -> Result<Self> {
        let expert = |m, k, input_rows| ExpertShape {
            matrix: matrix(m, k),
            experts: EXPERTS,
            slots: SLOTS,
            input_rows,
            id_stride: SLOTS,
        };
        let scratch = device_buffer(gpu, RouterTop8::SCRATCH_BYTES)?;
        let opt_scratch = device_buffer(gpu, MoeRouterQ8::SCRATCH_BYTES)?;
        gpu.run(|r| {
            r.fill(&scratch, 0)?;
            r.fill(&opt_scratch, 0)
        })?;
        Ok(Self {
            router: RouterTop8::new(gpu)?,
            opt_router: MoeRouterQ8::new(gpu)?,
            opt_down: MoeDownSharedFuse::new(gpu)?,
            opt_scratch,
            opt_gate: dest(gpu, 1)?,
            quantize: QuantizeQ8_1::new(gpu)?,
            glu: RoutedGlu::new(gpu, expert(FFN, WIDTH, 1))?,
            down: Indexed::new(gpu, expert(WIDTH, FFN, SLOTS), q4_k())?,
            sum: MultiAdd::new(gpu, SLOTS as usize)?,
            shared_glu: SharedGlu::new(gpu, matrix(FFN, WIDTH))?,
            shared_down: dense(gpu, WIDTH, FFN, GgmlType::Q8_0)?,
            shared_dot: SharedDotAdd::new(gpu)?,
            scratch,
            ids: dest(gpu, EXPERTS)?,
            route: dest(gpu, SLOTS)?,
            q8: device_buffer(gpu, q8_1_bytes(WIDTH))?,
            routed_glu: dest(gpu, FFN * SLOTS)?,
            weighted: dest(gpu, WIDTH * SLOTS)?,
            routed: dest(gpu, WIDTH)?,
            shared_hidden: dest(gpu, FFN)?,
            shared: dest(gpu, WIDTH)?,
            result: dest(gpu, WIDTH)?,
        })
    }

    fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a MoeWeights,
        x: BufRef<'a>,
        replay: Replay,
    ) -> Result<()> {
        let marks = replay.marks;
        let ids = (&self.ids).into();
        let route = (&self.route).into();
        if replay.fusions.router {
            node!(
                r,
                marks,
                "opt router incl. Q8_1 and shared gate",
                "~OPT_ROUTER",
                self.opt_router.record(
                    r,
                    MoeRouterQ8Buffers {
                        router_w: w.router.all(),
                        x,
                        shared_gate_w: w.shared_dot.all(),
                        route_weights: route,
                        route_ids: ids,
                        x_q8_1: (&self.q8).into(),
                        shared_gate_out: (&self.opt_gate).into(),
                        scratch: (&self.opt_scratch).into(),
                    }
                )
            );
        } else {
            node!(
                r,
                marks,
                "router + top 8",
                "MUL_MAT_TOPK_MOE SOFT_MAX",
                self.router.record(
                    r,
                    WIDTH,
                    w.router.all(),
                    x,
                    RouterOutputs {
                        weights: route,
                        ids,
                        scratch: (&self.scratch).into()
                    }
                )
            );
            self.quantize.record(r, x, (&self.q8).into(), WIDTH)?;
            r.barrier();
        }
        node!(
            r,
            marks,
            "routed GLU incl. Q8_1 quantize",
            "MUL_MAT_ID_VEC_GLU GLU",
            self.glu.record(
                r,
                w.gate.all(),
                w.up.all(),
                (&self.q8).into(),
                ids,
                (&self.routed_glu).into()
            )
        );
        if replay.fusions.down {
            node!(
                r,
                marks,
                "shared GLU",
                "MUL_MAT_VEC_F32_GLU GLU",
                self.shared_glu.record(
                    r,
                    w.shared_gate.all(),
                    w.shared_up.all(),
                    x,
                    (&self.shared_hidden).into()
                )
            );
            node!(
                r,
                marks,
                "opt routed + shared down + mix",
                "~OPT_DOWN",
                self.opt_down.record(
                    r,
                    WIDTH,
                    EXPERTS,
                    MoeDownSharedBuffers {
                        routed_w: w.down.all(),
                        routed_x: (&self.routed_glu).into(),
                        route_ids: ids,
                        route_weights: route,
                        shared_w: w.shared_down.all(),
                        shared_x: (&self.shared_hidden).into(),
                        shared_gate: (&self.opt_gate).into(),
                        dst: (&self.result).into(),
                    }
                )
            );
        } else {
            node!(
                r,
                marks,
                "routed down + scale",
                "MUL_MAT_ID_MUL MUL_MAT_ID_VEC q4_K m=2048 n=8 k=512 n_expert=256",
                self.down.record(
                    r,
                    w.down.all(),
                    (&self.routed_glu).into(),
                    ExpertRoutes {
                        ids,
                        weights: Some(route)
                    },
                    (&self.weighted).into()
                )
            );
            let rows: [_; SLOTS as usize] =
                std::array::from_fn(|i| sub(&self.weighted, u32::try_from(i).unwrap() * WIDTH, WIDTH));
            node!(
                r,
                marks,
                "sum eight routed outputs",
                "MULTI_ADD ADD",
                self.sum.record(r, &rows, (&self.routed).into(), WIDTH)
            );
            node!(
                r,
                marks,
                "shared GLU",
                "MUL_MAT_VEC_F32_GLU GLU",
                self.shared_glu.record(
                    r,
                    w.shared_gate.all(),
                    w.shared_up.all(),
                    x,
                    (&self.shared_hidden).into()
                )
            );
            node!(
                r,
                marks,
                "shared down",
                "MUL_MAT_VEC q8_0 m=2048 n=1 k=512",
                self.shared_down.record(
                    r,
                    w.shared_down.all(),
                    (&self.shared_hidden).into(),
                    (&self.shared).into()
                )
            );
            node!(
                r,
                marks,
                "shared gate + mix",
                "SIGMOID_DOT_MUL_ADD ADD",
                self.shared_dot.record(
                    r,
                    [WIDTH, WIDTH],
                    SharedDotInputs {
                        routed: (&self.routed).into(),
                        shared: (&self.shared).into(),
                        gate: w.shared_dot.all(),
                        activation: x,
                    },
                    (&self.result).into()
                )
            );
        }
        Ok(())
    }
}

struct GdnWeights {
    qkvz: GpuTensor,
    beta_alpha: GpuTensor,
    conv: GpuTensor,
    dt: GpuTensor,
    a: GpuTensor,
    gamma: GpuTensor,
    out: GpuTensor,
    history: Buffer,
    state: Buffer,
    opt_ring: Buffer,
    opt_state: Buffer,
}

impl GdnWeights {
    fn upload(w: &mut Weights<'_>) -> Result<Self> {
        const QKV: u32 = 8192;
        let history = dest(w.gpu, 3 * QKV)?;
        let state = dest(w.gpu, 128 * 128 * 32)?;
        let opt_ring = device_buffer(w.gpu, GdnMegaStep::CONV_RING_BYTES)?;
        let opt_state = dest(w.gpu, 128 * 128 * 32)?;
        w.gpu.run(|r| {
            r.fill(&opt_ring, 0)?;
            r.fill(&opt_state, 0)?;
            r.fill(&history, 0)?;
            r.fill(&state, 0)
        })?;
        Ok(Self {
            qkvz: w.get("attn_qkv_gate.weight")?,
            beta_alpha: w.get("ssm_beta_alpha.weight")?,
            conv: w.get("ssm_conv1d.weight")?,
            dt: w.get("ssm_dt.bias")?,
            a: w.get("ssm_a")?,
            gamma: w.get("ssm_norm.weight")?,
            out: w.get("ssm_out.weight")?,
            history,
            state,
            opt_ring,
            opt_state,
        })
    }
}

struct Recurrent {
    qkvz: Dense,
    beta_alpha: Dense,
    quantize: QuantizeQ8_1,
    concat: Concat,
    copy: UnaryKernel,
    conv: SsmConv,
    scan: Gdn,
    opt_step: GdnMegaStep,
    opt_scratch: Buffer,
    norm: RmsNorm,
    out: Dense,
    q8: Buffer,
    projected: Buffer,
    beta: Buffer,
    padded: Buffer,
    convolved: Buffer,
    scanned: Buffer,
    normalized: Buffer,
    mixed: Buffer,
}

impl Recurrent {
    fn new(gpu: &mut Gpu) -> Result<Self> {
        let opt_scratch = device_buffer(gpu, GdnMegaStep::SCRATCH_BYTES)?;
        gpu.run(|r| r.fill(&opt_scratch, 0))?;
        Ok(Self {
            qkvz: dense(gpu, 12288, WIDTH, q5_k())?,
            beta_alpha: dense(gpu, 64, WIDTH, GgmlType::Q8_0)?,
            quantize: QuantizeQ8_1::new(gpu)?,
            concat: Concat::new(gpu)?,
            copy: UnaryKernel::new(gpu, Unary::CopyF32, false)?,
            conv: SsmConv::new(gpu, true)?,
            scan: Gdn::new(gpu, true)?,
            opt_step: GdnMegaStep::new(gpu)?,
            opt_scratch,
            norm: RmsNorm::new(gpu, 128, RmsMode::SigmoidGate)?,
            out: dense(gpu, WIDTH, 4096, GgmlType::Q8_0)?,
            q8: device_buffer(gpu, q8_1_bytes(WIDTH))?,
            projected: dest(gpu, 12288)?,
            beta: dest(gpu, 64)?,
            padded: dest(gpu, WIDE * 4)?,
            convolved: dest(gpu, WIDE)?,
            scanned: dest(gpu, 4096)?,
            normalized: dest(gpu, 4096)?,
            mixed: dest(gpu, WIDTH)?,
        })
    }

    fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        w: &'a GdnWeights,
        x: BufRef<'a>,
        step: BufRef<'a>,
        replay: Replay,
    ) -> Result<()> {
        let marks = replay.marks;
        self.quantize.record(r, x, (&self.q8).into(), WIDTH)?;
        r.barrier();
        node!(
            r,
            marks,
            "QKVZ incl. Q8_1 quantize",
            "MUL_MAT_VEC q5_K m=12288 n=1 k=2048",
            self.qkvz
                .record(r, w.qkvz.all(), (&self.q8).into(), (&self.projected).into())
        );
        if replay.fusions.gdn {
            node!(
                r,
                marks,
                "beta/alpha projection",
                "MUL_MAT_VEC q8_0 m=64 n=1 k=2048",
                self.beta_alpha
                    .record(r, w.beta_alpha.all(), x, (&self.beta).into())
            );
            node!(
                r,
                marks,
                "opt full GDN step",
                "~OPT_GDN",
                self.opt_step.record(
                    r,
                    step,
                    GdnMegaBuffers {
                        qkvz: (&self.projected).into(),
                        conv_w: w.conv.all(),
                        conv_ring: (&w.opt_ring).into(),
                        beta_alpha: (&self.beta).into(),
                        dt_bias: w.dt.all(),
                        ssm_a: w.a.all(),
                        gamma: w.gamma.all(),
                        state: (&w.opt_state).into(),
                        scratch: (&self.opt_scratch).into(),
                        out_norm: (&self.normalized).into(),
                    }
                )
            );
        } else {
            let history = view((&w.history).into(), 3, WIDE);
            let current = View {
                strides: [WIDE, 1, WIDE, WIDE],
                ..view((&self.projected).into(), 1, WIDE)
            };
            let padded = view((&self.padded).into(), 4, WIDE);
            node!(
                r,
                marks,
                "append convolution history",
                "CONCAT",
                self.concat.record(r, history, current, padded)
            );
            let tail = View {
                shape: [3, WIDE, 1, 1],
                offset: 1,
                ..padded
            };
            node!(
                r,
                marks,
                "persist convolution history",
                "CPY",
                self.copy.record(r, tail, history)
            );
            node!(
                r,
                marks,
                "depthwise conv + SiLU",
                "SSM_CONV_SILU SSM_CONV",
                self.conv.record(
                    r,
                    (&self.padded).into(),
                    w.conv.all(),
                    (&self.convolved).into(),
                    1
                )
            );
            node!(
                r,
                marks,
                "beta/alpha projection",
                "MUL_MAT_VEC q8_0 m=64 n=1 k=2048",
                self.beta_alpha
                    .record(r, w.beta_alpha.all(), x, (&self.beta).into())
            );
            let q = view(sub(&self.convolved, 0, WIDTH), 128, 16);
            let k = view(sub(&self.convolved, WIDTH, WIDTH), 128, 16);
            let v = view(sub(&self.convolved, 2 * WIDTH, 4096), 128, 32);
            let state = (&w.state).into();
            node!(
                r,
                marks,
                "GDN pre + in-place scan",
                "GDN_PRE GATED_DELTA_NET",
                self.scan.record(
                    r,
                    GdnInputs {
                        q,
                        k,
                        v,
                        beta: view(sub(&self.beta, 0, 32), 1, 32),
                        decay: view(sub(&self.beta, 32, 32), 1, 32),
                        state,
                    },
                    Some(GdnPreWeights {
                        dt: w.dt.all(),
                        a: w.a.all()
                    }),
                    (&self.scanned).into(),
                    StateOutput::Cache(state),
                    1
                )
            );
            node!(
                r,
                marks,
                "gated GDN output norm",
                "RMS_NORM_MUL_SIGMOID_MUL RMS_NORM(128,32,1,1)",
                self.norm.record(
                    r,
                    view((&self.scanned).into(), 128, 32),
                    Some(view(w.gamma.all(), 128, 1)),
                    Some(view(sub(&self.projected, WIDE, 4096), 128, 32)),
                    view((&self.normalized).into(), 128, 32),
                    EPS
                )
            );
        }
        node!(
            r,
            marks,
            "mixer output projection",
            MIX_OUT,
            self.out
                .record(r, w.out.all(), (&self.normalized).into(), (&self.mixed).into())
        );
        Ok(())
    }
}

enum Mixer {
    Gdn(Box<GdnWeights>),
    Qsa(Box<attention::QsaWeights>),
}

/// Resident weights and persistent mixer state for one trunk layer.
pub struct Layer {
    pub id: u32,
    mixer: Mixer,
    hc_attn: HcWeights,
    hc_ffn: HcWeights,
    moe: MoeWeights,
    attn_gamma: GpuTensor,
    ffn_gamma: GpuTensor,
}

impl Layer {
    pub fn upload(gpu: &mut Gpu, model: &MappedModel, id: u32) -> Result<Self> {
        let mut w = Weights {
            gpu,
            model,
            layer: id,
        };
        let mixer = if id % 4 == 3 {
            Mixer::Qsa(Box::new(attention::QsaWeights::upload(&mut w)?))
        } else {
            Mixer::Gdn(Box::new(GdnWeights::upload(&mut w)?))
        };
        Ok(Self {
            id,
            mixer,
            hc_attn: HcWeights::upload(&mut w, "attn")?,
            hc_ffn: HcWeights::upload(&mut w, "ffn")?,
            moe: MoeWeights::upload(&mut w)?,
            attn_gamma: w.get("hc_attn_norm.weight")?,
            ffn_gamma: w.get("hc_ffn_norm.weight")?,
        })
    }

    pub fn kind(&self) -> &'static str {
        match self.mixer {
            Mixer::Gdn(_) => "GDN",
            Mixer::Qsa(_) => "QSA",
        }
    }

    pub fn attention_gamma(&self) -> BufRef<'_> {
        self.attn_gamma.all()
    }
}

/// Work buffers and pipelines reused as the token advances through the trunk.
pub struct Decode {
    hc: Hc,
    gdn: Recurrent,
    qsa: attention::Attention,
    moe: Moe,
    attn: HcBuffers,
    ffn: HcBuffers,
    attn_post: Buffer,
    ffn_norm: Buffer,
    ffn_post: Buffer,
    next_norm: Buffer,
    norm: RmsNorm,
}

/// Inputs and fixed graph choices for one layer.
#[derive(Debug)]
pub struct LayerInputs<'a> {
    pub residual: BufRef<'a>,
    pub norm: BufRef<'a>,
    pub next_gamma: Option<BufRef<'a>>,
    pub position: &'a Position,
    pub direct_indexer: bool,
    pub replay: Replay,
    pub layer_marks: bool,
}

impl Decode {
    pub fn new(gpu: &mut Gpu) -> Result<Self> {
        Ok(Self {
            hc: Hc::new(gpu)?,
            gdn: Recurrent::new(gpu)?,
            qsa: attention::Attention::new(gpu)?,
            moe: Moe::new(gpu)?,
            attn: HcBuffers::new(gpu)?,
            ffn: HcBuffers::new(gpu)?,
            attn_post: dest(gpu, WIDE)?,
            ffn_norm: dest(gpu, WIDE)?,
            ffn_post: dest(gpu, WIDE)?,
            next_norm: dest(gpu, WIDE)?,
            norm: RmsNorm::new(gpu, WIDTH, RmsMode::Weighted)?,
        })
    }

    pub fn normalize<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        residual: BufRef<'a>,
        gamma: BufRef<'a>,
        out: BufRef<'a>,
    ) -> qx_vk::Result<()> {
        self.norm.record(
            r,
            view(residual, WIDTH, 4),
            Some(view(gamma, WIDTH, 4)),
            None,
            view(out, WIDTH, 4),
            EPS,
        )
    }

    pub fn output(&self) -> &Buffer {
        &self.ffn_post
    }

    pub fn next_norm(&self) -> &Buffer {
        &self.next_norm
    }

    pub fn routing_ids(&self) -> BufRef<'_> {
        sub(&self.moe.ids, 0, SLOTS)
    }

    pub fn record<'a>(&'a self, r: &mut Recorder<'a>, l: &'a Layer, input: LayerInputs<'a>) -> Result<()> {
        let LayerInputs {
            residual: x,
            norm,
            next_gamma,
            position,
            direct_indexer,
            replay,
            layer_marks,
        } = input;
        let marks = replay.marks;
        self.hc.mix(r, &l.hc_attn, norm, &self.attn, marks)?;
        let mixed = (&self.attn.mixed).into();
        let branch = match &l.mixer {
            Mixer::Gdn(w) => {
                self.gdn.record(r, w, mixed, position.binding(0), replay)?;
                (&self.gdn.mixed).into()
            }
            Mixer::Qsa(w) => self.qsa.record(r, w, mixed, position, direct_indexer, replay)?,
        };
        let post = (&self.attn_post).into();
        let ffn_norm = (&self.ffn_norm).into();
        node!(
            r,
            marks,
            "attention HC post + FFN RMS",
            HC_POST,
            self.hc.combine(
                r,
                x,
                &self.attn,
                branch,
                Some(l.ffn_gamma.all()),
                HcPostNormOutputs { post, norm: ffn_norm }
            )
        );
        self.hc.mix(r, &l.hc_ffn, ffn_norm, &self.ffn, marks)?;
        self.moe.record(r, &l.moe, (&self.ffn.mixed).into(), replay)?;
        node!(
            r,
            layer_marks,
            "FFN HC post + next attention RMS",
            HC_POST,
            self.hc.combine(
                r,
                post,
                &self.ffn,
                (&self.moe.result).into(),
                next_gamma,
                HcPostNormOutputs {
                    post: self.output().into(),
                    norm: self.next_norm().into()
                }
            )
        );
        Ok(())
    }
}

pub use attention::KV as CONTEXT;
pub use attention::Position;

impl std::fmt::Debug for Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layer")
            .field("geometry", &self.id)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Decode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decode")
            .field("geometry", &"n=1")
            .finish_non_exhaustive()
    }
}
