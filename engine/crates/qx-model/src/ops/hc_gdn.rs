//! Qwen4 HC, GDN and Engram dispatches using the RDNA 3 fork's shader layouts.

use qx_kernels as kernels;
use qx_vk::{BufRef, Error, Gpu, Kernel, KernelOptions, Recorder, Result, SpecValue};

const FEATURES: u32 = 2048;
const STREAMS: u32 = 4;
const WIDE: u32 = FEATURES * STREAMS;
const HEAD_WIDTH: u32 = 128;
const KEY_HEADS: u32 = 16;
const VALUE_HEADS: u32 = 32;
const QKV: u32 = HEAD_WIDTH * (2 * KEY_HEADS + VALUE_HEADS);
const STATE: u32 = HEAD_WIDTH * HEAD_WIDTH * VALUE_HEADS;
const EPS: f32 = 1e-6;

macro_rules! pipeline {
    ($gpu:expr, $module:ident, $wave:expr, $full:expr $(, $constant:ident => $value:expr)* $(,)?) => {
        Kernel::new(
            $gpu,
            &kernels::$module::META,
            &KernelOptions {
                spec: vec![$((kernels::$module::spec::$constant, $value)),*],
                subgroup_size: $wave,
                full_subgroups: $full,
            },
        )
    };
}

fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::Invalid(message.into()))
    }
}

fn extent(buffer: BufRef<'_>, elements: u32, bytes: u32) -> Result<()> {
    require(
        buffer.size() >= u64::from(elements) * u64::from(bytes),
        "HC/GDN tensor exceeds the bound buffer range",
    )
}

fn token_count(n: u32) -> Result<()> {
    require((1..=8).contains(&n), "HC/GDN token count must be in 1..=8")
}

fn flat_groups(items: u32) -> [u32; 3] {
    let count = items.div_ceil(512);
    [1, count.min(512), count.div_ceil(512)]
}

/// A scalar tensor view relative to its descriptor range. Offsets and strides are in elements.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub buffer: BufRef<'a>,
    pub shape: [u32; 4],
    pub strides: [u32; 4],
    pub offset: u32,
}

impl<'a> View<'a> {
    /// GGML layout, with dimension zero varying fastest.
    pub fn contiguous(buffer: BufRef<'a>, shape: [u32; 4]) -> Result<Self> {
        let [x, y, z, _] = shape;
        Ok(Self {
            buffer,
            shape,
            strides: [
                1,
                x,
                x.checked_mul(y)
                    .ok_or_else(|| Error::Invalid("tensor shape overflow".into()))?,
                x.checked_mul(y)
                    .and_then(|xy| xy.checked_mul(z))
                    .ok_or_else(|| Error::Invalid("tensor shape overflow".into()))?,
            ],
            offset: 0,
        })
    }

    fn count(self) -> Result<u32> {
        self.shape.into_iter().try_fold(1u32, |count, x| {
            require(x != 0, "empty HC/GDN tensor")?;
            count
                .checked_mul(x)
                .ok_or_else(|| Error::Invalid("tensor shape overflow".into()))
        })
    }

    fn check(self, bytes: u32) -> Result<u32> {
        let count = self.count()?;
        let limit = self
            .shape
            .into_iter()
            .zip(self.strides)
            .try_fold(u64::from(self.offset) + 1, |end, (n, stride)| {
                end.checked_add(u64::from(n - 1) * u64::from(stride))
            });
        require(
            limit.is_some_and(|end| {
                end <= self.buffer.size() / u64::from(bytes) && u32::try_from(end).is_ok()
            }),
            "strided tensor exceeds the bound buffer range",
        )?;
        Ok(count)
    }

    fn dense(self) -> Result<bool> {
        let strides = Self::contiguous(self.buffer, self.shape)?.strides;
        Ok((0..4).all(|axis| self.shape[axis] == 1 || self.strides[axis] == strides[axis]))
    }
}

fn fastdiv(d: u32) -> (u32, u32) {
    let l = 32 - (d - 1).leading_zeros();
    let multiplier = ((1u64 << 32) * ((1u64 << l) - u64::from(d)) / u64::from(d)) + 1;
    (
        u32::try_from(multiplier).expect("fastdiv multiplier fits in u32"),
        l,
    )
}

fn unary_divisors(shape: [u32; 4]) -> [u32; 4] {
    let [x, y, z, _] = shape;
    let (a, al) = fastdiv(x * y * z);
    let (b, bl) = fastdiv(x * y);
    let (c, cl) = fastdiv(x);
    [a, b, c, al | (bl << 8) | (cl << 16)]
}

macro_rules! unary_push {
    ($shader:ident, $input:expr, $output:expr, $count:expr, $p1:expr, $p2:expr) => {{
        let input = $input;
        let output = $output;
        let [ne00, ne01, ne02, ne03] = input.shape;
        let [nb00, nb01, nb02, nb03] = input.strides;
        let [ne10, ne11, ne12, ne13] = output.shape;
        let [nb10, nb11, nb12, nb13] = output.strides;
        let [ne0_012mp, ne0_01mp, ne0_0mp, ne0_ls] = unary_divisors(input.shape);
        let [ne1_012mp, ne1_01mp, ne1_0mp, ne1_ls] = unary_divisors(output.shape);
        kernels::$shader::Push {
            ne: $count,
            ne00,
            ne01,
            ne02,
            ne03,
            nb00,
            nb01,
            nb02,
            nb03,
            ne10,
            ne11,
            ne12,
            ne13,
            nb10,
            nb11,
            nb12,
            nb13,
            misalign_offsets: (input.offset << 16) | output.offset,
            param1: $p1,
            param2: $p2,
            param3: 0.0,
            param4: 0.0,
            ne0_012mp,
            ne0_01mp,
            ne0_0mp,
            ne0_Ls: ne0_ls,
            ne1_012mp,
            ne1_01mp,
            ne1_0mp,
            ne1_Ls: ne1_ls,
        }
    }};
}

macro_rules! binary_push {
    ($shader:ident, $a:expr, $b:expr, $d:expr, $ne:expr, $param1:expr, $param3:expr) => {{
        let a = $a;
        let b = $b;
        let d = $d;
        let [ne00, ne01, ne02, ne03] = a.shape;
        let [nb00, nb01, nb02, nb03] = a.strides;
        let [ne10, ne11, ne12, ne13] = b.shape;
        let [nb10, nb11, nb12, nb13] = b.strides;
        let [ne20, ne21, ne22, ne23] = d.shape;
        let [nb20, nb21, nb22, nb23] = d.strides;
        kernels::$shader::Push {
            ne: $ne,
            ne00,
            ne01,
            ne02,
            ne03,
            nb00,
            nb01,
            nb02,
            nb03,
            ne10,
            ne11,
            ne12,
            ne13,
            nb10,
            nb11,
            nb12,
            nb13,
            ne20,
            ne21,
            ne22,
            ne23,
            nb20,
            nb21,
            nb22,
            nb23,
            misalign_offsets: (a.offset << 16) | (b.offset << 8) | d.offset,
            param1: $param1,
            param2: 0.0,
            param3: $param3,
        }
    }};
}

#[derive(Clone, Copy, Debug)]
pub enum Unary {
    Sigmoid,
    Silu,
    Softplus,
    Scale { multiplier: f32, bias: f32 },
    Sign,
    Abs,
    Clamp { min: f32, max: f32 },
    Sqrt,
    CopyF32,
    Repeat,
}

#[derive(Debug)]
pub struct UnaryKernel {
    kernel: Kernel,
    op: Unary,
    contiguous_copy: bool,
}

impl UnaryKernel {
    pub fn new(gpu: &Gpu, op: Unary, contiguous_copy: bool) -> Result<Self> {
        let kernel = match op {
            Unary::Sigmoid => pipeline!(gpu, hc_gdn_sigmoid, None, false),
            Unary::Silu => pipeline!(gpu, hc_gdn_silu, None, false),
            Unary::Softplus => pipeline!(gpu, hc_gdn_softplus, None, false),
            Unary::Scale { .. } => pipeline!(gpu, hc_gdn_scale, None, false),
            Unary::Sign => pipeline!(gpu, hc_gdn_sgn, None, false),
            Unary::Abs => pipeline!(gpu, hc_gdn_abs, None, false),
            Unary::Clamp { .. } => pipeline!(gpu, hc_gdn_clamp, None, false),
            Unary::Sqrt => pipeline!(gpu, hc_gdn_sqrt, None, false),
            Unary::CopyF32 if contiguous_copy => pipeline!(gpu, hc_gdn_contig_cpy, None, false),
            Unary::CopyF32 => pipeline!(gpu, hc_gdn_cpy, None, false),
            Unary::Repeat => pipeline!(gpu, hc_gdn_repeat, None, false),
        }?;
        Ok(Self {
            kernel,
            op,
            contiguous_copy,
        })
    }

    pub fn record<'a>(&'a self, rec: &mut Recorder<'a>, input: View<'a>, output: View<'a>) -> Result<()> {
        let input_count = input.check(4)?;
        let count = output.check(4)?;
        if matches!(self.op, Unary::Repeat) {
            require(
                output
                    .shape
                    .into_iter()
                    .zip(input.shape)
                    .all(|(dst, src)| dst.is_multiple_of(src)),
                "repeat input does not tile to output shape",
            )?;
        } else {
            require(input_count == count, "unary tensor element counts differ")?;
        }
        require(
            input.offset <= 0xffff && output.offset <= 0xffff,
            "unary offset exceeds shader range",
        )?;
        if self.contiguous_copy && matches!(self.op, Unary::CopyF32) {
            require(
                input.dense()? && output.dense()?,
                "contiguous copy requires dense layouts",
            )?;
        }
        let (p1, p2) = match self.op {
            Unary::Scale { multiplier, bias } => (multiplier, bias),
            Unary::Clamp { min, max } => (min, max),
            _ => (0.0, 0.0),
        };
        macro_rules! dispatch {
            ($shader:ident) => {
                rec.dispatch_ranges(
                    &self.kernel,
                    &[input.buffer, output.buffer],
                    &unary_push!($shader, input, output, count, p1, p2),
                    flat_groups(count),
                )
            };
        }
        match self.op {
            Unary::Sigmoid => dispatch!(hc_gdn_sigmoid),
            Unary::Silu => dispatch!(hc_gdn_silu),
            Unary::Softplus => dispatch!(hc_gdn_softplus),
            Unary::Scale { .. } => dispatch!(hc_gdn_scale),
            Unary::Sign => dispatch!(hc_gdn_sgn),
            Unary::Abs => dispatch!(hc_gdn_abs),
            Unary::Clamp { .. } => dispatch!(hc_gdn_clamp),
            Unary::Sqrt => dispatch!(hc_gdn_sqrt),
            Unary::CopyF32 => dispatch!(hc_gdn_cpy),
            Unary::Repeat => dispatch!(hc_gdn_repeat),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Binary {
    Add,
    Mul,
    /// Multiply A by sigmoid(B), with the same broadcasting as Mul.
    SigmoidMul,
}

#[derive(Debug)]
pub struct BinaryKernel {
    kernel: Kernel,
    op: Binary,
    same_shape: bool,
}

impl BinaryKernel {
    pub fn new(gpu: &Gpu, op: Binary, same_shape: bool) -> Result<Self> {
        let same = SpecValue::Bool(same_shape);
        let kernel = match op {
            Binary::Add => pipeline!(gpu, hc_gdn_add, None, false, NOREPEAT => same),
            Binary::Mul => pipeline!(gpu, hc_gdn_mul, None, false, NOREPEAT => same),
            Binary::SigmoidMul => pipeline!(gpu, hc_gdn_sigmoid_mul, None, false,
                NOREPEAT => same, OP_ON_B => SpecValue::Bool(true)),
        }?;
        Ok(Self {
            kernel,
            op,
            same_shape,
        })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        a: View<'a>,
        b: View<'a>,
        dst: View<'a>,
    ) -> Result<()> {
        let count = a.check(4)?;
        b.check(4)?;
        dst.check(4)?;
        require(
            a.shape == dst.shape && a.shape.into_iter().zip(b.shape).all(|(a, b)| a.is_multiple_of(b)),
            "binary input does not broadcast to output shape",
        )?;
        require(
            !self.same_shape || a.shape == b.shape,
            "norepeat binary pipeline requires equal shapes",
        )?;
        require(
            a.offset <= 0xffff && b.offset <= 0xff && dst.offset <= 0xff,
            "binary offset is too large",
        )?;
        let groups = flat_groups(count);
        match self.op {
            Binary::Add => rec.dispatch_ranges(
                &self.kernel,
                &[a.buffer, b.buffer, dst.buffer, dst.buffer],
                &binary_push!(hc_gdn_add, a, b, dst, count, 0.0, 0),
                groups,
            ),
            Binary::Mul => rec.dispatch_ranges(
                &self.kernel,
                &[a.buffer, b.buffer, dst.buffer],
                &binary_push!(hc_gdn_mul, a, b, dst, count, 0.0, 0),
                groups,
            ),
            Binary::SigmoidMul => rec.dispatch_ranges(
                &self.kernel,
                &[a.buffer, b.buffer, dst.buffer],
                &binary_push!(hc_gdn_sigmoid_mul, a, b, dst, count, 0.0, 0),
                groups,
            ),
        }
    }
}

/// Fused left-to-right sum for the two consecutive adds in the PLE residual.
#[derive(Debug)]
pub struct PleResidual {
    kernel: Kernel,
}

impl PleResidual {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            kernel: pipeline!(gpu, hc_gdn_multi_add, None, false, NUM_SRCS => SpecValue::U32(3))?,
        })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        gated: View<'a>,
        conv: View<'a>,
        hidden: View<'a>,
        dst: View<'a>,
    ) -> Result<()> {
        let count = dst.check(4)?;
        let views = [gated, conv, hidden, dst];
        let mut nb = [0; 48];
        let mut buffers = [dst.buffer; 12];
        for (i, view) in views.into_iter().enumerate() {
            view.check(4)?;
            require(
                view.shape == dst.shape && view.offset == 0,
                "PLE residual requires equal shapes and aligned ranges",
            )?;
            nb[i * 4..][..4].copy_from_slice(&view.strides);
            buffers[i] = view.buffer;
        }
        let [ne20, ne21, ne22, ne23] = dst.shape;
        let push = kernels::hc_gdn_multi_add::Push {
            ne20,
            ne21,
            ne22,
            ne23,
            nb,
            rms_partials: 0,
        };
        rec.dispatch_ranges(&self.kernel, &buffers, &push, flat_groups(count))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RmsMode {
    Plain,
    Weighted,
    SigmoidGate,
}

#[derive(Debug)]
pub struct RmsNorm {
    kernel: Kernel,
    width: u32,
    mode: RmsMode,
}

impl RmsNorm {
    pub fn new(gpu: &Gpu, width: u32, mode: RmsMode) -> Result<Self> {
        require((1..=8192).contains(&width), "RMS width out of range")?;
        let block = SpecValue::I32(if width <= 128 {
            128
        } else if width <= 256 {
            256
        } else {
            512
        });
        let kernel = match mode {
            RmsMode::Plain | RmsMode::Weighted => pipeline!(gpu, hc_gdn_rms_norm, None, true,
                NOREPEAT => SpecValue::Bool(false),
                DO_MULTIPLY => SpecValue::Bool(matches!(mode, RmsMode::Weighted)),
                BLOCK_SIZE => block, UNROLL => SpecValue::Bool(true)),
            RmsMode::SigmoidGate => pipeline!(gpu, hc_gdn_rms_norm_gated, None, true,
                NOREPEAT => SpecValue::Bool(false), DO_MULTIPLY => SpecValue::Bool(true),
                DO_POST_MULTIPLY => SpecValue::Bool(false),
                BLOCK_SIZE => block, UNROLL => SpecValue::Bool(true),
                DO_SIGMOID_GATE => SpecValue::Bool(true)),
        }?;
        Ok(Self { kernel, width, mode })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        src: View<'a>,
        weight: Option<View<'a>>,
        gate: Option<View<'a>>,
        dst: View<'a>,
        eps: f32,
    ) -> Result<()> {
        let count = src.check(4)?;
        dst.check(4)?;
        require(
            src.shape == dst.shape && src.shape[0] == self.width && src.strides[0] == 1 && dst.dense()?,
            "invalid RMS layout",
        )?;
        require(
            weight.is_some() == !matches!(self.mode, RmsMode::Plain),
            "unexpected RMS gain",
        )?;
        let gain = weight.unwrap_or(src);
        gain.check(4)?;
        require(
            gain.strides[0] == 1
                && src
                    .shape
                    .into_iter()
                    .zip(gain.shape)
                    .all(|(a, b)| a.is_multiple_of(b)),
            "RMS gain does not broadcast",
        )?;
        require(
            src.offset <= 0xffff && gain.offset <= 0xff && dst.offset <= 0xff,
            "RMS offset exceeds shader range",
        )?;
        let [_, rows, channels, samples] = src.shape;
        let groups = [rows, channels, samples];
        match self.mode {
            RmsMode::Plain | RmsMode::Weighted => {
                require(gate.is_none(), "RMS gate needs a gated pipeline")?;
                rec.dispatch_ranges(
                    &self.kernel,
                    &[src.buffer, gain.buffer, dst.buffer],
                    &binary_push!(hc_gdn_rms_norm, src, gain, dst, count, eps, 0),
                    groups,
                )
            }
            RmsMode::SigmoidGate => {
                let gate = gate.ok_or_else(|| Error::Invalid("missing RMS gate".into()))?;
                gate.check(4)?;
                require(
                    gate.shape == dst.shape && gate.dense()? && gate.offset == dst.offset,
                    "fused RMS requires gate and output to share the same dense layout",
                )?;
                rec.dispatch_ranges(
                    &self.kernel,
                    &[src.buffer, gain.buffer, dst.buffer, gate.buffer, gate.buffer],
                    &binary_push!(hc_gdn_rms_norm_gated, src, gain, dst, count, eps, 0),
                    groups,
                )
            }
        }
    }
}

#[derive(Debug)]
pub struct HcPre {
    kernel: Kernel,
    gated: bool,
}

impl HcPre {
    pub fn new(gpu: &Gpu, gated: bool) -> Result<Self> {
        let kernel = pipeline!(gpu, hc_gdn_dsv4_hc_pre, None, false,
            BLOCK_SIZE => SpecValue::U32(256), GATED => SpecValue::U32(u32::from(gated)))?;
        Ok(Self { kernel, gated })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        normalized: BufRef<'a>,
        gate: BufRef<'a>,
        dst: BufRef<'a>,
        n: u32,
        scale: f32,
    ) -> Result<()> {
        token_count(n)?;
        extent(normalized, WIDE * n, 4)?;
        let gate_width = if self.gated { WIDE } else { STREAMS };
        extent(gate, gate_width * n, 4)?;
        extent(dst, FEATURES * n, 4)?;
        let push = kernels::hc_gdn_dsv4_hc_pre::Push {
            n_embd: FEATURES,
            n_tokens: n,
            nbx0: 1,
            nbx1: FEATURES,
            nbx2: WIDE,
            nbw0: 1,
            nbw1: if self.gated { FEATURES } else { STREAMS },
            nbw2: gate_width,
            nbd0: 1,
            nbd1: FEATURES,
            x_offset: 0,
            w_offset: 0,
            d_offset: 0,
            scale,
        };
        rec.dispatch_ranges(
            &self.kernel,
            &[normalized, gate, dst],
            &push,
            [FEATURES / 256, n, 1],
        )
    }
}

/// The fork's two-wave HC up projection. At n=1 the input is raw rank-256 data.
/// At n=2..8 the input is the dense SiLU result, as selected by the fork.
#[derive(Debug)]
pub struct Q6HcPre {
    kernel: Kernel,
    n: u32,
}

impl Q6HcPre {
    pub fn new(gpu: &Gpu, n: u32) -> Result<Self> {
        token_count(n)?;
        let kernel = if n == 1 {
            pipeline!(gpu, hc_gdn_mul_mat_vec_q6_k_hc_pre, Some(32), true)
        } else {
            pipeline!(gpu, hc_gdn_mul_mat_vec_q6_k_hc_pre_n28, Some(32), true,
                N_TOKENS => SpecValue::U32(n))
        }?;
        Ok(Self { kernel, n })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        weights: BufRef<'a>,
        rank: BufRef<'a>,
        normalized: BufRef<'a>,
        dst: BufRef<'a>,
        scale: f32,
    ) -> Result<()> {
        extent(weights, WIDE, 210)?; // one Q6_K block per rank-256 row
        extent(rank, 256 * self.n, 4)?;
        extent(normalized, WIDE * self.n, 4)?;
        extent(dst, FEATURES * self.n, 4)?;
        let b = [weights, rank, normalized, dst];
        if self.n == 1 {
            let push = kernels::hc_gdn_mul_mat_vec_q6_k_hc_pre::Push {
                n_embd: FEATURES,
                x_offset: 0,
                d_offset: 0,
                scale,
            };
            rec.dispatch_ranges(&self.kernel, &b, &push, [FEATURES, 1, 1])
        } else {
            let push = kernels::hc_gdn_mul_mat_vec_q6_k_hc_pre_n28::Push {
                n_embd: FEATURES,
                x_offset: 0,
                d_offset: 0,
                scale,
            };
            rec.dispatch_ranges(&self.kernel, &b, &push, [FEATURES, self.n.div_ceil(4), 1])
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HcPostInputs<'a> {
    pub branch: BufRef<'a>,
    pub residual: BufRef<'a>,
    pub inject: BufRef<'a>,
    pub inject_offset: u32,
    pub inject_stride: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum HcPostGate<'a> {
    Weights(Option<BufRef<'a>>),
    Sigmoid {
        combine: Option<BufRef<'a>>,
        scale: [f32; 2],
    },
}

impl HcPostInputs<'_> {
    fn check(&self, n: u32, dst: BufRef<'_>) -> Result<()> {
        token_count(n)?;
        require(self.inject_stride >= STREAMS, "HC inject stride is too small")?;
        let inject_end = self
            .inject_stride
            .checked_mul(n - 1)
            .and_then(|v| v.checked_add(self.inject_offset))
            .and_then(|v| v.checked_add(STREAMS))
            .ok_or_else(|| Error::Invalid("HC inject range overflow".into()))?;
        extent(self.branch, FEATURES * n, 4)?;
        extent(self.residual, WIDE * n, 4)?;
        extent(self.inject, inject_end, 4)?;
        extent(dst, WIDE * n, 4)
    }
}

/// Unfused DSV4 combine. Qwen4 uses identity residual mixing.
#[derive(Debug)]
pub struct HcPost {
    kernel: Kernel,
    has_combine: bool,
}

impl HcPost {
    pub fn new(gpu: &Gpu, has_combine: bool) -> Result<Self> {
        let kernel = pipeline!(gpu, hc_gdn_dsv4_hc_post, None, false,
            BLOCK_SIZE => SpecValue::U32(256), HAS_COMB => SpecValue::U32(u32::from(has_combine)))?;
        Ok(Self { kernel, has_combine })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        inputs: HcPostInputs<'a>,
        gate: HcPostGate<'a>,
        dst: BufRef<'a>,
        n: u32,
    ) -> Result<()> {
        inputs.check(n, dst)?;
        let (combine, gate, [gate_scale_in, gate_scale_out]) = match gate {
            HcPostGate::Weights(combine) => (combine, 0, [1.0; 2]),
            HcPostGate::Sigmoid { combine, scale } => (combine, 1, scale),
        };
        require(
            combine.is_some() == self.has_combine,
            "unexpected HC combine matrix",
        )?;
        if let Some(combine) = combine {
            extent(combine, n * STREAMS * STREAMS, 4)?;
        }
        let push = kernels::hc_gdn_dsv4_hc_post::Push {
            n_embd: FEATURES,
            n_tokens: n,
            nbx0: 1,
            nbx1: FEATURES,
            nbr0: 1,
            nbr1: FEATURES,
            nbr2: WIDE,
            nbp0: 1,
            nbp1: inputs.inject_stride,
            nbc0: 1,
            nbc1: STREAMS,
            nbc2: STREAMS * STREAMS,
            nbd0: 1,
            nbd1: FEATURES,
            nbd2: WIDE,
            x_offset: 0,
            r_offset: 0,
            p_offset: inputs.inject_offset,
            c_offset: 0,
            d_offset: 0,
            gate,
            gate_scale_in,
            gate_scale_out,
        };
        rec.dispatch_ranges(
            &self.kernel,
            &[
                inputs.branch,
                inputs.residual,
                inputs.inject,
                combine.unwrap_or(inputs.branch),
                dst,
            ],
            &push,
            [FEATURES / 256, n, 1],
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HcPostNormOutputs<'a> {
    pub post: BufRef<'a>,
    pub norm: BufRef<'a>,
}

#[derive(Debug)]
pub struct HcPostNorm {
    kernel: Kernel,
    batched: bool,
}

impl HcPostNorm {
    pub fn new(gpu: &Gpu, batched: bool) -> Result<Self> {
        let kernel = if batched {
            pipeline!(gpu, hc_gdn_dsv4_hc_post_rms_norm_n28, Some(64), true, BLOCK_SIZE => SpecValue::U32(512))
        } else {
            pipeline!(gpu, hc_gdn_dsv4_hc_post_rms_norm, None, true, BLOCK_SIZE => SpecValue::U32(512))
        }?;
        Ok(Self { kernel, batched })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        inputs: HcPostInputs<'a>,
        gamma: BufRef<'a>,
        outputs: HcPostNormOutputs<'a>,
        n: u32,
        gate_scale: [f32; 2],
    ) -> Result<()> {
        let HcPostNormOutputs { post, norm } = outputs;
        inputs.check(n, post)?;
        require(
            self.batched == (n > 1),
            "HC post pipeline does not match the batch",
        )?;
        extent(gamma, WIDE, 4)?;
        extent(norm, WIDE * n, 4)?;
        let [gate_scale_in, gate_scale_out] = gate_scale;
        let b = [inputs.branch, inputs.residual, inputs.inject, gamma, post, norm];
        if self.batched {
            let push = kernels::hc_gdn_dsv4_hc_post_rms_norm_n28::Push {
                n_embd: FEATURES,
                x_offset: 0,
                r_offset: 0,
                p_offset: inputs.inject_offset,
                w_offset: 0,
                d_post_offset: 0,
                d_norm_offset: 0,
                gate_scale_in,
                gate_scale_out,
                eps: EPS,
                p_token_stride: inputs.inject_stride,
            };
            rec.dispatch_ranges(&self.kernel, &b, &push, [STREAMS, n, 1])
        } else {
            let push = kernels::hc_gdn_dsv4_hc_post_rms_norm::Push {
                n_embd: FEATURES,
                x_offset: 0,
                r_offset: 0,
                p_offset: inputs.inject_offset,
                w_offset: 0,
                d_post_offset: 0,
                d_norm_offset: 0,
                gate_scale_in,
                gate_scale_out,
                eps: EPS,
            };
            rec.dispatch_ranges(&self.kernel, &b, &push, [STREAMS, 1, 1])
        }
    }
}

#[derive(Debug)]
pub struct Concat {
    general: Kernel,
    transpose: Kernel,
}

impl Concat {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            general: pipeline!(gpu, hc_gdn_concat, None, false)?,
            transpose: pipeline!(gpu, hc_gdn_concat_transpose, None, false)?,
        })
    }

    /// Concatenate f32 cache history and current values on GGML dimension 0.
    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        history: View<'a>,
        current: View<'a>,
        dst: View<'a>,
    ) -> Result<()> {
        history.check(4)?;
        current.check(4)?;
        let count = dst.check(4)?;
        require(
            history.shape[0].checked_add(current.shape[0]) == Some(dst.shape[0])
                && history.shape[1..] == dst.shape[1..]
                && current.shape[1..] == dst.shape[1..],
            "concat requires matching trailing dimensions",
        )?;
        require(
            history.offset <= 0xffff && current.offset <= 0xff && dst.offset <= 0xff,
            "concat offset exceeds shader range",
        )?;
        if dst.shape[2..] == [1, 1]
            && history.strides[0] == 1
            && dst.strides[0] == 1
            && current.strides[0] > current.strides[1]
        {
            let tiles_y = dst.shape[0].div_ceil(32);
            let groups_y = tiles_y.min(65535);
            rec.dispatch_ranges(
                &self.transpose,
                &[history.buffer, current.buffer, dst.buffer],
                &binary_push!(hc_gdn_concat_transpose, history, current, dst, count, 0.0, 0),
                [dst.shape[1].div_ceil(32), groups_y, tiles_y.div_ceil(groups_y)],
            )
        } else {
            rec.dispatch_ranges(
                &self.general,
                &[history.buffer, current.buffer, dst.buffer],
                &binary_push!(hc_gdn_concat, history, current, dst, count, 0.0, 0),
                flat_groups(count),
            )
        }
    }
}

#[derive(Debug)]
pub struct SetRows {
    kernel: Kernel,
}

impl SetRows {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            kernel: pipeline!(gpu, hc_gdn_set_rows, None, false,
            NOREPEAT => SpecValue::Bool(true))?,
        })
    }

    /// Scatter dense f32 rows into the cache. The GPU indices must be distinct and below
    /// the destination's row count, as they are for the fork's mixed-slot updates.
    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        rows: View<'a>,
        indices: BufRef<'a>,
        cache: View<'a>,
    ) -> Result<()> {
        let count = rows.check(4)?;
        cache.check(4)?;
        require(
            rows.shape[2..] == [1, 1]
                && cache.shape[2..] == [1, 1]
                && rows.shape[0] == cache.shape[0]
                && rows.shape[1] <= cache.shape[1],
            "invalid f32 SET_ROWS dimensions",
        )?;
        require(
            rows.offset <= 0xffff && cache.offset <= 0xff,
            "SET_ROWS offset exceeds shader range",
        )?;
        let ids = View::contiguous(indices, [rows.shape[1], 1, 1, 1])?;
        ids.check(4)?;
        let groups = count.div_ceil(512);
        let groups = if groups <= 512 {
            [groups, 1, 1]
        } else if groups <= 262144 {
            [512, groups.div_ceil(512), 1]
        } else {
            [512, 512, groups.div_ceil(262144)]
        };
        rec.dispatch_ranges(
            &self.kernel,
            &[rows.buffer, indices, cache.buffer],
            &binary_push!(hc_gdn_set_rows, rows, ids, cache, count, 0.0, 0),
            groups,
        )
    }
}

#[derive(Debug)]
pub struct SsmConv {
    kernel: Kernel,
}

impl SsmConv {
    pub fn new(gpu: &Gpu, silu: bool) -> Result<Self> {
        Ok(Self {
            kernel: pipeline!(gpu, hc_gdn_ssm_conv, None, false,
            BLOCK_SIZE => SpecValue::U32(32), TOKENS_PER_WG => SpecValue::U32(16),
            APPLY_BIAS => SpecValue::Bool(false), APPLY_SILU => SpecValue::Bool(silu))?,
        })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        history_and_qkv: BufRef<'a>,
        weight: BufRef<'a>,
        dst: BufRef<'a>,
        n: u32,
    ) -> Result<()> {
        token_count(n)?;
        let padded = n + 3;
        extent(history_and_qkv, padded * QKV, 4)?;
        extent(weight, 4 * QKV, 4)?;
        extent(dst, n * QKV, 4)?;
        let push = kernels::hc_gdn_ssm_conv::Push {
            nb01: padded * 4,
            nb02: padded * QKV * 4,
            nb11: 4 * 4,
            dst_nb0: 4,
            dst_nb1: QKV * 4,
            dst_nb2: n * QKV * 4,
            nc: 4,
            ncs: padded,
            nr: QKV,
            n_t: n,
            n_s: 1,
        };
        rec.dispatch_ranges(
            &self.kernel,
            &[history_and_qkv, weight, history_and_qkv, dst],
            &push,
            [QKV / 32, n.div_ceil(16), 1],
        )
    }
}

/// Input Q/K/V and beta/decay views have unit stride along dimension 0. To address an
/// aligned view of a projection, slice the descriptor before constructing the view.
#[derive(Clone, Copy, Debug)]
pub struct GdnInputs<'a> {
    pub q: View<'a>,
    pub k: View<'a>,
    pub v: View<'a>,
    pub beta: View<'a>,
    /// Decay after softplus and multiplication, or raw alpha for GDN_PRE.
    pub decay: View<'a>,
    pub state: BufRef<'a>,
}

#[derive(Clone, Copy, Debug)]
pub struct GdnPreWeights<'a> {
    pub dt: BufRef<'a>,
    pub a: BufRef<'a>,
}

/// State at a separate cache binding (which may alias input state), or the fork's packed
/// output with snapshot 0 following the readout and older snapshots after it.
#[derive(Clone, Copy, Debug)]
pub enum StateOutput<'a> {
    Cache(BufRef<'a>),
    Packed { snapshots: u32 },
}

#[derive(Debug)]
pub struct Gdn {
    kernel: Kernel,
    fused: bool,
}

impl Gdn {
    pub fn new(gpu: &Gpu, fused: bool) -> Result<Self> {
        macro_rules! scan {
            ($source:ident) => {
                pipeline!(gpu, $source, Some(64), true,
                    S_V => SpecValue::U32(128), KDA => SpecValue::U32(0),
                    SUBGROUP_SIZE => SpecValue::U32(64), LANES_PER_COLUMN => SpecValue::U32(8),
                    PACKED_ROWS => SpecValue::Bool(false), REPLAY => SpecValue::U32(0))
            };
        }
        let kernel = if fused {
            scan!(hc_gdn_gated_delta_net_pre)
        } else {
            scan!(hc_gdn_gated_delta_net)
        }?;
        Ok(Self { kernel, fused })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        inputs: GdnInputs<'a>,
        pre: Option<GdnPreWeights<'a>>,
        output: BufRef<'a>,
        state_output: StateOutput<'a>,
        n: u32,
    ) -> Result<()> {
        token_count(n)?;
        require(
            pre.is_some() == self.fused,
            "GDN_PRE requires raw inputs and dt/a weights",
        )?;
        let GdnInputs {
            q,
            k,
            v,
            beta,
            decay,
            state,
        } = inputs;
        for (tensor, expected) in [
            (q, [HEAD_WIDTH, KEY_HEADS, n, 1]),
            (k, [HEAD_WIDTH, KEY_HEADS, n, 1]),
            (v, [HEAD_WIDTH, VALUE_HEADS, n, 1]),
            (beta, [1, VALUE_HEADS, n, 1]),
            (decay, [1, VALUE_HEADS, n, 1]),
        ] {
            tensor.check(4)?;
            require(
                tensor.shape == expected && tensor.strides[0] == 1 && tensor.offset == 0,
                "GDN tensor shape or strides do not match the scan",
            )?;
        }
        require(
            self.fused || decay.strides[1..] == beta.strides[1..],
            "unfused GDN beta and decay must share strides",
        )?;
        extent(state, STATE, 4)?;
        let readout = HEAD_WIDTH * VALUE_HEADS * n;
        let (state_dst, state_offset, snapshots) = match state_output {
            StateOutput::Cache(cache) => {
                extent(cache, STATE, 4)?;
                extent(output, readout, 4)?;
                (cache, 0, 1)
            }
            StateOutput::Packed { snapshots } => {
                require((1..=n).contains(&snapshots), "GDN snapshot count out of range")?;
                extent(output, readout + STATE * snapshots, 4)?;
                (output, readout, snapshots)
            }
        };
        let [_, sq1, sq2, sq3] = q.strides;
        let [_, sk1, sk2, sk3] = k.strides;
        let [_, sv1, sv2, sv3] = v.strides;
        let [_, sb1, sb2, sb3] = beta.strides;
        let [_, sg1, sg2, sg3] = decay.strides;
        let scale = 1.0 / 128.0_f32.sqrt();
        let create_push = kernels::hc_gdn_gated_delta_net::Push {
            H: VALUE_HEADS,
            n_tokens: n,
            n_seqs: 1,
            s_off: readout,
            sq1,
            sq2,
            sq3,
            sk1,
            sk2,
            sk3,
            sv1,
            sv2,
            sv3,
            sb1,
            sb2,
            sb3,
            neq1: KEY_HEADS,
            rq3: 1,
            scale,
            K: snapshots,
            state_dst_off: state_offset,
            ..Default::default()
        };
        let groups = [VALUE_HEADS, 1, HEAD_WIDTH / 8];
        if let Some(pre) = pre {
            extent(pre.dt, VALUE_HEADS, 4)?;
            extent(pre.a, VALUE_HEADS, 4)?;
            let push = kernels::hc_gdn_gated_delta_net_pre::Push {
                H: VALUE_HEADS,
                n_tokens: n,
                n_seqs: 1,
                s_off: readout,
                sq1,
                sq2,
                sq3,
                sk1,
                sk2,
                sk3,
                sv1,
                sv2,
                sv3,
                sb1,
                sb2,
                sb3,
                neq1: KEY_HEADS,
                rq3: 1,
                scale,
                K: snapshots,
                state_dst_off: state_offset,
                fuse_flags: 0b1111,
                q_eps: EPS / 128.0,
                k_eps: EPS / 128.0,
                q_scale: scale,
                k_scale: scale,
                sg1,
                sg2,
                sg3,
                ..Default::default()
            };
            rec.dispatch_ranges(
                &self.kernel,
                &[
                    q.buffer,
                    k.buffer,
                    v.buffer,
                    decay.buffer,
                    beta.buffer,
                    state,
                    output,
                    pre.dt,
                    pre.a,
                    q.buffer,
                    q.buffer,
                    state_dst,
                ],
                &push,
                groups,
            )
        } else {
            rec.dispatch_ranges(
                &self.kernel,
                &[
                    q.buffer,
                    k.buffer,
                    v.buffer,
                    decay.buffer,
                    beta.buffer,
                    state,
                    output,
                    q.buffer,
                    q.buffer,
                    q.buffer,
                    q.buffer,
                    state_dst,
                ],
                &create_push,
                groups,
            )
        }
    }
}

#[derive(Debug)]
pub struct SumRows {
    kernel: Kernel,
}

impl SumRows {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            kernel: pipeline!(gpu, hc_gdn_sum_rows, None, false, BLOCK_SIZE => SpecValue::U32(64))?,
        })
    }

    /// The long-row sum used by Engram scoring.
    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        src: BufRef<'a>,
        dst: BufRef<'a>,
        n: u32,
    ) -> Result<()> {
        token_count(n)?;
        extent(src, WIDE * n, 4)?;
        extent(dst, STREAMS * n, 4)?;
        let (ne0_12mp, ne0_12_l) = fastdiv(STREAMS * n);
        let (ne0_1mp, ne0_1_l) = fastdiv(STREAMS);
        let push = kernels::hc_gdn_sum_rows::Push {
            n_cols: FEATURES,
            ne01: STREAMS,
            ne02: n,
            ne03: 1,
            nb01: FEATURES,
            nb02: WIDE,
            nb03: WIDE * n,
            nb11: 1,
            nb12: STREAMS,
            nb13: STREAMS * n,
            weight: 1.0,
            misalign_offsets: 0,
            ne0_12mp,
            ne0_12L: ne0_12_l,
            ne0_1mp,
            ne0_1L: ne0_1_l,
        };
        rec.dispatch_ranges(&self.kernel, &[src, dst], &push, [STREAMS * n, 1, 1])
    }
}

#[derive(Debug)]
pub struct PleIm2Col {
    kernel: Kernel,
}

impl PleIm2Col {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            kernel: pipeline!(gpu, hc_gdn_im2col, None, false, BLOCK_SIZE => SpecValue::U32(64))?,
        })
    }

    /// Gather the four dilation-three taps for each Engram feature.
    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        padded: BufRef<'a>,
        taps: BufRef<'a>,
        n: u32,
    ) -> Result<()> {
        token_count(n)?;
        extent(padded, (n + 9) * WIDE, 4)?;
        extent(taps, n * 4 * WIDE, 4)?;
        let push = kernels::hc_gdn_im2col::Push {
            dst_addr: [0; 2],
            batch_offset: n + 9,
            offset_delta: n + 9,
            IC: 1,
            IW: n + 9,
            IH: 1,
            OW: n,
            OH: 1,
            KW: 4,
            KH: 1,
            OH_batch: WIDE,
            CHW: 4,
            s0: 1,
            s1: 0,
            p0: 0,
            p1: 0,
            d0: 3,
            d1: 0,
            batch_IC: WIDE,
        };
        rec.dispatch_ranges(&self.kernel, &[padded, taps], &push, [1, n, WIDE])
    }
}

#[derive(Debug)]
pub struct PleDecodeDot {
    kernel: Kernel,
}

impl PleDecodeDot {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            kernel: pipeline!(gpu, hc_gdn_ple_dot, Some(64), false,
            BLOCK_SIZE => SpecValue::U32(64), NUM_ROWS => SpecValue::U32(2),
            NUM_COLS => SpecValue::U32(1))?,
        })
    }

    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        weight: BufRef<'a>,
        taps: BufRef<'a>,
        dst: BufRef<'a>,
    ) -> Result<()> {
        extent(weight, 4 * WIDE, 2)?;
        extent(taps, 4 * WIDE, 4)?;
        extent(dst, WIDE, 4)?;
        let push = kernels::hc_gdn_ple_dot::Push {
            ncols: 4,
            stride_a: 4,
            stride_b: 4,
            stride_d: 1,
            batch_stride_a: 4,
            batch_stride_b: 4,
            batch_stride_d: 1,
            ne02: WIDE,
            ne12: WIDE,
            broadcast2: 1,
            broadcast3: 1,
            out_scale: 1.0,
            ..Default::default()
        };
        rec.dispatch_ranges(
            &self.kernel,
            &[weight, taps, dst, taps, taps],
            &push,
            [1, WIDE, 1],
        )
    }
}

/// PLE depthwise convolution dot for n=2..8. The fork uses its narrow Wave32 CM1
/// pipeline, internally converts the f32 taps to f16 and uses f16 accumulation.
#[derive(Debug)]
pub struct PleBatchDot {
    kernel: Kernel,
    transpose: Kernel,
}

impl PleBatchDot {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            kernel: pipeline!(gpu, hc_gdn_ple_dot_batched, Some(32), true,
                BLOCK_SIZE => SpecValue::U32(64), BM => SpecValue::U32(32),
                BN => SpecValue::U32(16), WM => SpecValue::U32(16),
                WN => SpecValue::U32(16), WMITER => SpecValue::U32(2),
                TM => SpecValue::U32(16), TN => SpecValue::U32(16), TK => SpecValue::U32(16),
                WARP => SpecValue::U32(32), ALIGNED => SpecValue::U32(0))?,
            transpose: pipeline!(gpu, hc_gdn_cpy_transpose, None, false)?,
        })
    }

    /// The raw matmul output is channel-major before the fork's permute and CONT.
    pub fn record<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        weight: BufRef<'a>,
        taps: BufRef<'a>,
        raw: BufRef<'a>,
        n: u32,
    ) -> Result<()> {
        require((2..=8).contains(&n), "batched PLE dot requires n=2..8")?;
        extent(weight, 4 * WIDE, 2)?;
        extent(taps, 4 * WIDE * n, 4)?;
        extent(raw, WIDE * n, 4)?;
        let (ne12_mp, l) = fastdiv(WIDE);
        let push = kernels::hc_gdn_ple_dot_batched::Push {
            M: 1,
            N: n,
            K: 4,
            stride_a: 4,
            stride_b: 4,
            stride_d: 1,
            batch_stride_a: 4,
            batch_stride_b: 4 * n,
            batch_stride_d: n,
            num_batches: WIDE,
            k_split: 4,
            ne02: WIDE,
            ne12: WIDE,
            broadcast2: 1,
            broadcast3: 1,
            padded_N: n,
            ne12_mp,
            broadcast2_mp: 1,
            broadcast3_mp: 1,
            div_Ls1: l,
            ..Default::default()
        };
        rec.dispatch_ranges(&self.kernel, &[weight, taps, raw, raw], &push, [1, 1, WIDE])
    }

    pub fn record_contiguous<'a>(
        &'a self,
        rec: &mut Recorder<'a>,
        raw: BufRef<'a>,
        dst: BufRef<'a>,
        n: u32,
    ) -> Result<()> {
        require((2..=8).contains(&n), "batched PLE CONT requires n=2..8")?;
        extent(raw, WIDE * n, 4)?;
        extent(dst, WIDE * n, 4)?;
        let output = View::contiguous(dst, [WIDE, n, 1, 1])?;
        let input = View {
            buffer: raw,
            strides: [n, 1, WIDE * n, WIDE * n],
            ..output
        };
        rec.dispatch_ranges(
            &self.transpose,
            &[raw, dst],
            &unary_push!(hc_gdn_cpy_transpose, input, output, WIDE * n, 0.0, 0.0),
            [WIDE / 32, 1, 1],
        )
    }
}
