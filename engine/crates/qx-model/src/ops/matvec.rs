//! RDNA 3 decode and verification matvecs for contiguous ggml tensors.

use anyhow::{Result, ensure};
use qx_gguf::GgmlType;
use qx_kernels as kernels;
use qx_vk::{BufRef, Error, Gpu, Kernel, KernelOptions, Recorder, Result as VkResult, SpecValue};

const WAVE64: u32 = 64;
const WAVE32: u32 = 32;
const MAX_TOKENS: u32 = 8;
const SCALE_OUTPUT: u32 = 0x80;
const SCALE_EXPERT: u32 = 0x4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activations {
    F32,
    Q8_1,
}

#[derive(Clone, Copy, Debug)]
pub struct MatrixShape {
    pub m: u32,
    pub k: u32,
    pub n: u32,
}

impl MatrixShape {
    /// Default gfx1100 path in ggml_vk_should_use_mmvq, with contiguous f32 activations.
    pub fn activations(self, weights: GgmlType) -> Activations {
        let MatrixShape { m, k, n } = self;
        match weights.name() {
            "q8_0" if n > 1 && (m, k, n) != (260, 8192, 2) => Activations::Q8_1,
            "q4_K" | "q5_K" | "iq4_xs" if n > 1 || k >= 2048 => Activations::Q8_1,
            _ => Activations::F32,
        }
    }

    fn validate(self, ty: GgmlType) -> Result<()> {
        ensure!(
            self.m > 0 && self.k > 0 && (1..=MAX_TOKENS).contains(&self.n),
            "invalid matvec shape {self:?}"
        );
        ensure!(
            u64::from(self.k).is_multiple_of(ty.block_size()),
            "K must be a whole {} block",
            ty.name()
        );
        ensure!(
            self.k.checked_mul(self.m).is_some()
                && self.k.checked_mul(self.n).is_some()
                && self.m.checked_mul(self.n).is_some(),
            "matvec shape exceeds shader indexing"
        );
        Ok(())
    }
}

fn require(buf: BufRef<'_>, bytes: u64, name: &str) -> VkResult<()> {
    if buf.size() < bytes {
        return Err(Error::Invalid(format!(
            "{name}: {} bytes, need {bytes}",
            buf.size()
        )));
    }
    Ok(())
}

fn f32_bytes(elements: u32) -> u64 {
    u64::from(elements) * 4
}

fn weight_bytes(ty: GgmlType, k: u32, rows: u32) -> u64 {
    u64::from(k) / ty.block_size() * ty.type_size() * u64::from(rows)
}

fn activation_bytes(ty: Activations, elements: u32) -> u64 {
    match ty {
        Activations::F32 => f32_bytes(elements),
        Activations::Q8_1 => q8_1_bytes(elements),
    }
}

/// MMVQ stores groups of four 32-element blocks with scales and sums before codes.
pub fn q8_1_bytes(elements: u32) -> u64 {
    u64::from(elements.div_ceil(128)) * 144
}

fn dispatch_rows(m: u32, rows: u32, y: u32, max_x: u32) -> [u32; 3] {
    // The fork splits the vocabulary projection across z before converting rows to groups.
    let z = if m > max_x { 64 } else { 1 };
    [m.div_ceil(z).div_ceil(rows), y, z]
}

#[derive(Debug)]
pub struct QuantizeQ8_1 {
    kernel: Kernel,
    max_x: u32,
}

impl QuantizeQ8_1 {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        use kernels::matvec_quantize_q8_1 as shader;
        Ok(Self {
            kernel: Kernel::new(
                gpu,
                &shader::META,
                &KernelOptions {
                    spec: vec![(shader::spec::GROUP_SIZE, SpecValue::U32(WAVE64))],
                    subgroup_size: None,
                    full_subgroups: true,
                },
            )?,
            max_x: gpu.caps().max_workgroup_count[0],
        })
    }

    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        x: BufRef<'a>,
        out: BufRef<'a>,
        elements: u32,
    ) -> VkResult<()> {
        if elements == 0 || !elements.is_multiple_of(4) {
            return Err(Error::Invalid(
                "q8_1 quantization requires a positive multiple of four elements".into(),
            ));
        }
        require(x, f32_bytes(elements), "q8_1 input")?;
        require(out, q8_1_bytes(elements), "q8_1 output")?;
        let num_blocks = elements.div_ceil(256);
        let push = kernels::matvec_quantize_q8_1::Push {
            ne: elements,
            num_blocks,
        };
        r.dispatch_ranges(&self.kernel, &[x, out], &push, [num_blocks.min(self.max_x), 1, 1])
    }
}

/// A dense projection with the specialization fixed to a single shape.
#[derive(Debug)]
pub struct Dense {
    kernel: Kernel,
    shape: MatrixShape,
    ty: GgmlType,
    activations: Activations,
    rows: u32,
    max_x: u32,
}

impl Dense {
    pub fn new(gpu: &Gpu, shape: MatrixShape, ty: GgmlType) -> Result<Self> {
        Self::with_activations(gpu, shape, ty, shape.activations(ty))
    }

    pub fn with_activations(
        gpu: &Gpu,
        shape: MatrixShape,
        ty: GgmlType,
        activations: Activations,
    ) -> Result<Self> {
        shape.validate(ty)?;
        let MatrixShape { k, n, .. } = shape;
        let (meta, mut rows) = match (ty.name(), activations) {
            ("f32", Activations::F32) => (&kernels::matvec_f32_f32::META, 1),
            ("bf16", Activations::F32) => (&kernels::matvec_bf16_f32::META, 2),
            ("q8_0", Activations::F32) => (&kernels::matvec_q8_0_f32::META, 1),
            ("q6_K", Activations::F32) => (&kernels::matvec_q6_k_f32::META, 2),
            ("q4_K", Activations::F32) => (&kernels::matvec_q4_k_f32::META, 2),
            ("q5_K", Activations::F32) => (&kernels::matvec_q5_k_f32::META, 2),
            ("iq4_xs", Activations::F32) => (&kernels::matvec_iq4_xs_f32::META, 4),
            ("q5_K", Activations::Q8_1) if k == 2048 && n == 1 => (&kernels::matvec_q5_k_q8_1_k2048::META, 1),
            ("q5_K", Activations::Q8_1) => (&kernels::matvec_q5_k_q8_1::META, 1),
            ("q4_K", Activations::Q8_1) => (&kernels::matvec_q4_k_q8_1::META, 1),
            ("iq4_xs", Activations::Q8_1) => (&kernels::matvec_iq4_xs_q8_1::META, 1),
            ("q8_0", Activations::Q8_1) => (&kernels::matvec_q8_0_q8_1::META, 1),
            _ => anyhow::bail!("unsupported matvec {ty:?} with {activations:?} activation"),
        };
        // RDNA3 use_four_rows for n >= 5, with the default-on use_default_rows exemption for Q8_0.
        if activations == Activations::Q8_1 && n >= 5 && ty != GgmlType::Q8_0 {
            rows = 4;
        }
        let short = ty == GgmlType::Q6_K && k == 256;
        let wave = if short { WAVE32 } else { WAVE64 };
        let mut options = dense_options(wave, rows, n);
        if short {
            options
                .spec
                .push((kernels::matvec_q6_k_f32::spec::SHORT_K, SpecValue::U32(1)));
        }
        let kernel = Kernel::new(gpu, meta, &options)?;
        Ok(Self {
            kernel,
            shape,
            ty,
            activations,
            rows,
            max_x: gpu.caps().max_workgroup_count[0],
        })
    }

    pub fn activations(&self) -> Activations {
        self.activations
    }

    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        weights: BufRef<'a>,
        x: BufRef<'a>,
        out: BufRef<'a>,
    ) -> VkResult<()> {
        self.dispatch(r, weights, x, out, None)
    }

    /// The fork's MUL_MAT_SCALE fusion uses the dense shader's output-scale push flag.
    pub fn record_scaled<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        weights: BufRef<'a>,
        x: BufRef<'a>,
        out: BufRef<'a>,
        scale: f32,
    ) -> VkResult<()> {
        self.dispatch(r, weights, x, out, Some(scale))
    }

    fn dispatch<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        weights: BufRef<'a>,
        x: BufRef<'a>,
        out: BufRef<'a>,
        scale: Option<f32>,
    ) -> VkResult<()> {
        let MatrixShape { m, k, n } = self.shape;
        require(weights, weight_bytes(self.ty, k, m), "matvec weights")?;
        require(x, activation_bytes(self.activations, k * n), "matvec activation")?;
        require(out, f32_bytes(m * n), "matvec output")?;
        let push = dense_push(self.shape, scale);
        r.dispatch_ranges(
            &self.kernel,
            &[weights, x, out, out, out],
            &push,
            dispatch_rows(m, self.rows, 1, self.max_x),
        )
    }
}

// All dense shaders and shared GLU include the same mul_mat_vec_base.glsl push block.
fn dense_push(shape: MatrixShape, scale: Option<f32>) -> kernels::matvec_f32_f32::Push {
    let MatrixShape { m, k, n } = shape;
    kernels::matvec_f32_f32::Push {
        ncols: k,
        stride_a: k,
        stride_b: k,
        stride_d: m,
        batch_stride_a: if n == 1 { k * m } else { 0 },
        batch_stride_b: k,
        batch_stride_d: m,
        fusion_flags: if scale.is_some() { SCALE_OUTPUT } else { 0 },
        base_work_group_y: 0,
        ne02: 1,
        ne12: 1,
        broadcast2: 1,
        broadcast3: 1,
        out_scale: scale.unwrap_or(1.0),
    }
}

fn dense_options(wave: u32, rows: u32, columns: u32) -> KernelOptions {
    use kernels::matvec_f32_f32::spec;
    KernelOptions {
        spec: vec![
            (spec::BLOCK_SIZE, SpecValue::U32(wave)),
            (spec::NUM_ROWS, SpecValue::U32(rows)),
            (spec::NUM_COLS, SpecValue::U32(columns)),
        ],
        subgroup_size: Some(wave),
        full_subgroups: true,
    }
}

/// A batch of indexed projections with contiguous f32 or q8_1 activations.
#[derive(Clone, Copy, Debug)]
pub struct ExpertShape {
    pub matrix: MatrixShape,
    pub experts: u32,
    pub slots: u32,
    /// Number of activation rows per token. Gate/up share one row, down has one per slot.
    pub input_rows: u32,
    /// ID row stride in i32 elements (8 packed, or 256 from the unfused argsort).
    pub id_stride: u32,
}

impl ExpertShape {
    fn validate(self, ty: GgmlType) -> Result<()> {
        self.matrix.validate(ty)?;
        let ExpertShape {
            matrix: MatrixShape { m, k, n },
            experts,
            slots,
            input_rows,
            id_stride,
        } = self;
        ensure!(
            experts > 0
                && (1..=8).contains(&slots)
                && (input_rows == 1 || input_rows == slots)
                && id_stride >= slots,
            "invalid expert matvec shape {self:?}"
        );
        ensure!(
            m.checked_mul(k).and_then(|v| v.checked_mul(experts)).is_some()
                && m.checked_mul(slots).and_then(|v| v.checked_mul(n)).is_some()
                && k.checked_mul(input_rows).and_then(|v| v.checked_mul(n)).is_some()
                && id_stride.checked_mul(n).is_some(),
            "expert matvec shape exceeds shader indexing"
        );
        Ok(())
    }

    fn validate_bindings(
        self,
        ty: GgmlType,
        input: Activations,
        weights: BufRef<'_>,
        x: BufRef<'_>,
        ids: BufRef<'_>,
        out: BufRef<'_>,
    ) -> VkResult<()> {
        let ExpertShape {
            matrix: MatrixShape { m, k, n },
            experts,
            slots,
            input_rows,
            id_stride,
        } = self;
        require(weights, weight_bytes(ty, k, m * experts), "expert weights")?;
        require(
            x,
            activation_bytes(input, k * input_rows * n),
            "expert activations",
        )?;
        require(ids, f32_bytes((n - 1) * id_stride + slots), "expert IDs")?;
        require(out, f32_bytes(m * slots * n), "expert output")
    }

    // Indexed shaders share the MUL_MAT_ID push block from mul_mat_vec_base.glsl.
    fn push(self, scaled: bool) -> kernels::matvec_id_q4_k_f32::Push {
        let ExpertShape {
            matrix: MatrixShape { m, k, n },
            slots,
            input_rows,
            id_stride,
            ..
        } = self;
        kernels::matvec_id_q4_k_f32::Push {
            ncols: k,
            stride_a: k,
            stride_b: k,
            stride_d: m,
            batch_stride_a: k * m,
            batch_stride_b: k * input_rows,
            batch_stride_d: m * slots,
            fusion_flags: if scaled { SCALE_EXPERT } else { 0 },
            nei0: slots,
            ne11: input_rows,
            first_token: 0,
            nbi1: id_stride,
            scale_stride: if scaled && n > 1 { slots } else { 0 },
        }
    }
}

#[derive(Debug)]
pub struct Indexed {
    kernel: Kernel,
    shape: ExpertShape,
    ty: GgmlType,
    activations: Activations,
    rows: u32,
    max_x: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct ExpertRoutes<'a> {
    pub ids: BufRef<'a>,
    pub weights: Option<BufRef<'a>>,
}

impl Indexed {
    pub fn new(gpu: &Gpu, shape: ExpertShape, ty: GgmlType) -> Result<Self> {
        shape.validate(ty)?;
        let MatrixShape { m, k, .. } = shape.matrix;
        let activations = shape.matrix.activations(ty);
        let (meta, wave, rows) = match (ty.name(), activations) {
            ("q4_K", Activations::F32) => (&kernels::matvec_id_q4_k_f32::META, WAVE64, 2),
            ("iq4_xs", Activations::F32) => (&kernels::matvec_id_iq4_xs_f32::META, WAVE64, 4),
            ("q4_K", Activations::Q8_1) if k == 512 && m.is_multiple_of(4) => {
                (&kernels::matvec_id_q4_k_q8_1_k512::META, WAVE32, 4)
            }
            ("q4_K", Activations::Q8_1) => (
                &kernels::matvec_id_q4_k_q8_1::META,
                if k == 512 { WAVE32 } else { WAVE64 },
                4,
            ),
            ("iq4_xs", Activations::Q8_1) => (&kernels::matvec_id_iq4_xs_q8_1::META, WAVE64, 4),
            _ => anyhow::bail!("unsupported indexed matvec {ty:?} with {activations:?} activation"),
        };
        let kernel = Kernel::new(gpu, meta, &dense_options(wave, rows, 1))?;
        Ok(Self {
            kernel,
            shape,
            ty,
            activations,
            rows,
            max_x: gpu.caps().max_workgroup_count[0],
        })
    }

    pub fn activations(&self) -> Activations {
        self.activations
    }

    /// Supply tightly packed [slot, token] route weights to enable MUL_MAT_ID_MUL.
    /// GPU IDs must be in 0..experts, or -1 to skip a slot.
    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        weights: BufRef<'a>,
        x: BufRef<'a>,
        routes: ExpertRoutes<'a>,
        out: BufRef<'a>,
    ) -> VkResult<()> {
        let ExpertRoutes {
            ids,
            weights: route_weights,
        } = routes;
        self.shape
            .validate_bindings(self.ty, self.activations, weights, x, ids, out)?;
        let ExpertShape {
            matrix: MatrixShape { m, n, .. },
            slots,
            ..
        } = self.shape;
        if let Some(scale) = route_weights {
            require(scale, f32_bytes(slots * n), "expert routing weights")?;
        }
        r.dispatch_ranges(
            &self.kernel,
            &[weights, x, out, route_weights.unwrap_or(out), out, ids],
            &self.shape.push(route_weights.is_some()),
            dispatch_rows(m, self.rows, slots * n, self.max_x),
        )
    }
}

#[derive(Debug)]
pub struct RoutedGlu {
    kernel: Kernel,
    shape: ExpertShape,
    rows: u32,
    max_x: u32,
}

impl RoutedGlu {
    pub fn new(gpu: &Gpu, shape: ExpertShape) -> Result<Self> {
        shape.validate(GgmlType::IQ4_XS)?;
        let MatrixShape { m, k, n } = shape.matrix;
        ensure!(
            shape.input_rows == 1,
            "routed GLU shares one activation row per token"
        );
        let fixed = k == 2048 && m.is_multiple_of(2);
        // Patch 0025's optional n=2..8 routed GLU uses the fixed shader with four rows.
        ensure!(
            n == 1 || (fixed && m.is_multiple_of(4)),
            "batched routed GLU requires K=2048 and M divisible by four"
        );
        let rows = if n == 1 { 2 } else { 4 };
        let meta = if fixed {
            &kernels::matvec_routed_glu_k2048::META
        } else {
            &kernels::matvec_routed_glu::META
        };
        Ok(Self {
            kernel: Kernel::new(gpu, meta, &dense_options(WAVE64, rows, 1))?,
            shape,
            rows,
            max_x: gpu.caps().max_workgroup_count[0],
        })
    }

    /// GPU IDs must be in 0..experts, or -1 to skip a slot.
    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        gate: BufRef<'a>,
        up: BufRef<'a>,
        x_q8_1: BufRef<'a>,
        ids: BufRef<'a>,
        out: BufRef<'a>,
    ) -> VkResult<()> {
        let ty = GgmlType::IQ4_XS;
        self.shape
            .validate_bindings(ty, Activations::Q8_1, gate, x_q8_1, ids, out)?;
        let ExpertShape {
            matrix: MatrixShape { m, k, n },
            experts,
            slots,
            ..
        } = self.shape;
        require(up, weight_bytes(ty, k, m * experts), "routed GLU up weights")?;
        r.dispatch_ranges(
            &self.kernel,
            &[gate, x_q8_1, out, up, ids],
            &self.shape.push(false),
            dispatch_rows(m, self.rows, slots * n, self.max_x),
        )
    }
}

#[derive(Debug)]
pub struct SharedGlu {
    kernel: Kernel,
    shape: MatrixShape,
    max_x: u32,
}

impl SharedGlu {
    pub fn new(gpu: &Gpu, shape: MatrixShape) -> Result<Self> {
        shape.validate(GgmlType::Q8_0)?;
        ensure!(
            shape.n == 1,
            "production shared GLU uses the f32 activation path at n=1"
        );
        Ok(Self {
            kernel: Kernel::new(
                gpu,
                &kernels::matvec_shared_glu::META,
                &dense_options(WAVE64, 1, 1),
            )?,
            shape,
            max_x: gpu.caps().max_workgroup_count[0],
        })
    }

    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        gate: BufRef<'a>,
        up: BufRef<'a>,
        x: BufRef<'a>,
        out: BufRef<'a>,
    ) -> VkResult<()> {
        let MatrixShape { m, k, .. } = self.shape;
        let bytes = weight_bytes(GgmlType::Q8_0, k, m);
        require(gate, bytes, "shared GLU gate weights")?;
        require(up, bytes, "shared GLU up weights")?;
        require(x, f32_bytes(k), "shared GLU activation")?;
        require(out, f32_bytes(m), "shared GLU output")?;
        r.dispatch_ranges(
            &self.kernel,
            &[gate, x, out, up],
            &dense_push(self.shape, None),
            dispatch_rows(m, 1, 1, self.max_x),
        )
    }
}

fn pinned_wave64() -> KernelOptions {
    KernelOptions {
        subgroup_size: Some(WAVE64),
        full_subgroups: true,
        ..Default::default()
    }
}

#[derive(Debug)]
pub struct RouterTop8(Kernel);

#[derive(Clone, Copy, Debug)]
pub struct RouterOutputs<'a> {
    pub weights: BufRef<'a>,
    pub ids: BufRef<'a>,
    pub scratch: BufRef<'a>,
}

impl RouterTop8 {
    /// The fork allocates one cache-line-padded record of 256 logits + its atomic ticket.
    /// Zero the scratch once before its first dispatch and barrier between scratch reuses.
    pub const SCRATCH_BYTES: u64 = 256 * 4 + 64;

    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self(Kernel::new(
            gpu,
            &kernels::matvec_router_top8::META,
            &pinned_wave64(),
        )?))
    }

    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        k: u32,
        router: BufRef<'a>,
        x: BufRef<'a>,
        outputs: RouterOutputs<'a>,
    ) -> VkResult<()> {
        let RouterOutputs {
            weights,
            ids,
            scratch,
        } = outputs;
        if k == 0 || !k.is_multiple_of(4) || k.checked_mul(256).is_none() {
            return Err(Error::Invalid(
                "router K must be a positive multiple of four and fit the shader index".into(),
            ));
        }
        require(router, f32_bytes(k * 256), "router weight matrix")?;
        require(x, f32_bytes(k), "router activation")?;
        require(weights, f32_bytes(8), "router top-8 weights")?;
        require(ids, f32_bytes(8), "router top-8 IDs")?;
        require(scratch, Self::SCRATCH_BYTES, "router scratch")?;
        let push = kernels::matvec_router_top8::Push {
            ncols: k,
            n_expert_used: 8,
            clamp_min: f32::from_bits(0x3880_0000),
            clamp_max: f32::INFINITY,
            norm_bias: 0.0,
            output_scale: 1.0,
            output_bias: 0.0,
        };
        r.dispatch_ranges(&self.0, &[router, x, weights, ids, scratch], &push, [64, 1, 1])
    }
}

#[derive(Debug)]
pub struct SharedDotAdd(Kernel);

#[derive(Clone, Copy, Debug)]
pub struct SharedDotInputs<'a> {
    pub routed: BufRef<'a>,
    pub shared: BufRef<'a>,
    pub gate: BufRef<'a>,
    pub activation: BufRef<'a>,
}

impl SharedDotAdd {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self(Kernel::new(
            gpu,
            &kernels::matvec_shared_dot_add::META,
            &pinned_wave64(),
        )?))
    }

    /// Compute routed + shared * sigmoid(dot(gate, x)) for one token.
    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        [m, k]: [u32; 2],
        inputs: SharedDotInputs<'a>,
        out: BufRef<'a>,
    ) -> VkResult<()> {
        let SharedDotInputs {
            routed,
            shared,
            gate,
            activation,
        } = inputs;
        if m == 0 || k == 0 || !m.is_multiple_of(4) || !k.is_multiple_of(4) {
            return Err(Error::Invalid(
                "shared gate requires positive M and K divisible by four".into(),
            ));
        }
        require(routed, f32_bytes(m), "routed expert result")?;
        require(shared, f32_bytes(m), "shared expert result")?;
        require(gate, f32_bytes(k), "shared gate weights")?;
        require(activation, f32_bytes(k), "shared gate activations")?;
        require(out, f32_bytes(m), "combined expert result")?;
        let push = kernels::matvec_shared_dot_add::Push {
            ne4: m / 4,
            k4: k / 4,
        };
        r.dispatch_ranges(
            &self.0,
            &[routed, shared, gate, activation, out],
            &push,
            [(m / 4).div_ceil(256), 1, 1],
        )
    }
}

#[derive(Debug)]
pub struct MultiAdd {
    kernel: Kernel,
    sources: usize,
}

impl MultiAdd {
    pub fn new(gpu: &Gpu, sources: usize) -> Result<Self> {
        ensure!(
            (2..=11).contains(&sources),
            "MULTI_ADD needs 2..=11 source buffers"
        );
        use kernels::matvec_multi_add as shader;
        let kernel = Kernel::new(
            gpu,
            &shader::META,
            &KernelOptions {
                spec: vec![(shader::spec::NUM_SRCS, SpecValue::U32(u32::try_from(sources)?))],
                ..Default::default()
            },
        )?;
        Ok(Self { kernel, sources })
    }

    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        sources: &[BufRef<'a>],
        out: BufRef<'a>,
        elements: u32,
    ) -> VkResult<()> {
        if sources.len() != self.sources || elements == 0 || elements > 262_144 {
            return Err(Error::Invalid(
                "MULTI_ADD source count or contiguous element count is invalid".into(),
            ));
        }
        for &source in sources {
            require(source, f32_bytes(elements), "MULTI_ADD source")?;
        }
        require(out, f32_bytes(elements), "MULTI_ADD output")?;
        let mut buffers = [out; 12];
        buffers[..sources.len()].copy_from_slice(sources);
        let mut nb = [0; 48];
        for stride in nb.as_chunks_mut::<4>().0 {
            *stride = [1, elements, elements, elements];
        }
        let push = kernels::matvec_multi_add::Push {
            ne20: elements,
            ne21: 1,
            ne22: 1,
            ne23: 1,
            nb,
            rms_partials: 0,
        };
        let blocks = elements.div_ceil(512);
        r.dispatch_ranges(&self.kernel, &buffers, &push, [1, blocks, 1])
    }
}
