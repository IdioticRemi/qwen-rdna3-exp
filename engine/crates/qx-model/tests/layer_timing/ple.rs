use super::*;

/// GPU portion of the layer-1 Engram branch. Input stands in for 16 host-gathered
/// rows and has the same f32 shape presented to the two BF16 projections.
pub(super) struct Ple {
    key: Dense,
    value: Dense,
    key_weight: GpuTensor,
    value_weight: GpuTensor,
    gamma_key: GpuTensor,
    gamma_query: GpuTensor,
    gamma_conv: GpuTensor,
    filter: GpuTensor,
    repeat: UnaryKernel,
    norm: RmsNorm,
    mul: BinaryKernel,
    sum: SumRows,
    scale: UnaryKernel,
    sign: UnaryKernel,
    abs: UnaryKernel,
    clamp: UnaryKernel,
    sqrt: UnaryKernel,
    gate: BinaryKernel,
    concat: Concat,
    copy: UnaryKernel,
    im2col: PleIm2Col,
    dot: PleDecodeDot,
    cont: UnaryKernel,
    silu: UnaryKernel,
    residual: PleResidual,
    lookup: Buffer,
    key_out: Buffer,
    value_out: Buffer,
    broadcast: Buffer,
    nk: Buffer,
    nq: Buffer,
    product: Buffer,
    sums: Buffer,
    score: Buffer,
    signs: Buffer,
    magnitude: Buffer,
    clamped: Buffer,
    root: Buffer,
    signed: Buffer,
    gated: Buffer,
    conv_norm: Buffer,
    history: Buffer,
    padded: Buffer,
    taps: Buffer,
    dot_out: Buffer,
    contiguous: Buffer,
    conv: Buffer,
    result: Buffer,
}

impl Ple {
    pub(super) fn new(gpu: &mut Gpu, model: &MappedModel, rng: &mut StdRng) -> Self {
        let lookup = upload(
            gpu,
            &(0..WIDTH)
                .map(|_| rng.random_range(-1.0f32..1.0))
                .collect::<Vec<_>>(),
        );
        let history = dest(gpu, 9 * WIDE);
        gpu.run(|r| r.fill(&history, 0)).unwrap();
        let mut w = Weights { gpu, model, layer: 1 };
        let key_weight = w.get("ple_key.weight");
        let value_weight = w.get("ple_value.weight");
        let gamma_key = w.get("ple_norm_key.weight");
        let gamma_query = w.get("ple_norm_query.weight");
        let gamma_conv = w.get("ple_norm_conv.weight");
        let filter = w.get("ple_conv1d.weight");
        let unary = |op| UnaryKernel::new(gpu, op, false).unwrap();
        Self {
            key: dense(gpu, WIDE, WIDTH, GgmlType::BF16),
            value: dense(gpu, WIDTH, WIDTH, GgmlType::BF16),
            key_weight,
            value_weight,
            gamma_key,
            gamma_query,
            gamma_conv,
            filter,
            lookup,
            history,
            repeat: unary(Unary::Repeat),
            norm: RmsNorm::new(gpu, WIDTH, RmsMode::Weighted).unwrap(),
            mul: BinaryKernel::new(gpu, Binary::Mul, true).unwrap(),
            sum: SumRows::new(gpu).unwrap(),
            scale: unary(Unary::Scale {
                multiplier: 1.0 / 2048.0f32.sqrt(),
                bias: 0.0,
            }),
            sign: unary(Unary::Sign),
            abs: unary(Unary::Abs),
            clamp: unary(Unary::Clamp {
                min: 1e-6,
                max: f32::INFINITY,
            }),
            sqrt: unary(Unary::Sqrt),
            gate: BinaryKernel::new(gpu, Binary::SigmoidMul, false).unwrap(),
            concat: Concat::new(gpu).unwrap(),
            copy: unary(Unary::CopyF32),
            im2col: PleIm2Col::new(gpu).unwrap(),
            dot: PleDecodeDot::new(gpu).unwrap(),
            cont: UnaryKernel::new(gpu, Unary::CopyF32, true).unwrap(),
            silu: unary(Unary::Silu),
            residual: PleResidual::new(gpu).unwrap(),
            key_out: dest(gpu, WIDE),
            value_out: dest(gpu, WIDTH),
            broadcast: dest(gpu, WIDE),
            nk: dest(gpu, WIDE),
            nq: dest(gpu, WIDE),
            product: dest(gpu, WIDE),
            sums: dest(gpu, 4),
            score: dest(gpu, 4),
            signs: dest(gpu, 4),
            magnitude: dest(gpu, 4),
            clamped: dest(gpu, 4),
            root: dest(gpu, 4),
            signed: dest(gpu, 4),
            gated: dest(gpu, WIDE),
            conv_norm: dest(gpu, WIDE),
            padded: dest(gpu, 10 * WIDE),
            taps: dest(gpu, 4 * WIDE),
            dot_out: dest(gpu, WIDE),
            contiguous: dest(gpu, WIDE),
            conv: dest(gpu, WIDE),
            result: dest(gpu, WIDE),
        }
    }

    pub(super) fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        residual: BufRef<'a>,
        marks: bool,
    ) -> Result<()> {
        let s = |buf| view(buf, WIDTH, 4);
        let small = |buf| view(buf, 1, 4);
        let lookup = (&self.lookup).into();
        let norm_key = "RMS_NORM_MUL RMS_NORM(2048,4,1,1)";
        node!(
            r,
            marks,
            "PLE value projection",
            "MUL_MAT_VEC bf16 m=2048 n=1 k=2048",
            self.value
                .record(r, self.value_weight.all(), lookup, (&self.value_out).into())
        );
        node!(
            r,
            marks,
            "PLE key projection",
            "MUL_MAT_VEC bf16 m=8192 n=1 k=2048",
            self.key
                .record(r, self.key_weight.all(), lookup, (&self.key_out).into())
        );
        node!(
            r,
            marks,
            "PLE repeat value",
            "REPEAT",
            self.repeat.record(
                r,
                view((&self.value_out).into(), WIDTH, 1),
                s((&self.broadcast).into())
            )
        );
        node!(
            r,
            marks,
            "PLE key norm",
            norm_key,
            self.norm.record(
                r,
                s((&self.key_out).into()),
                Some(s(self.gamma_key.all())),
                None,
                s((&self.nk).into()),
                EPS
            )
        );
        node!(
            r,
            marks,
            "PLE query norm",
            norm_key,
            self.norm.record(
                r,
                s(residual),
                Some(s(self.gamma_query.all())),
                None,
                s((&self.nq).into()),
                EPS
            )
        );
        node!(
            r,
            marks,
            "PLE key-query products",
            "MUL",
            self.mul.record(
                r,
                s((&self.nk).into()),
                s((&self.nq).into()),
                s((&self.product).into())
            )
        );
        node!(
            r,
            marks,
            "PLE sum four rows",
            "SUM_ROWS",
            self.sum.record(r, (&self.product).into(), (&self.sums).into(), 1)
        );
        node!(
            r,
            marks,
            "PLE score scale",
            "SCALE",
            self.scale
                .record(r, small((&self.sums).into()), small((&self.score).into()))
        );
        node!(
            r,
            marks,
            "PLE sign",
            "SGN",
            self.sign
                .record(r, small((&self.score).into()), small((&self.signs).into()))
        );
        node!(
            r,
            marks,
            "PLE absolute value",
            "ABS",
            self.abs
                .record(r, small((&self.score).into()), small((&self.magnitude).into()))
        );
        node!(
            r,
            marks,
            "PLE clamp",
            "CLAMP",
            self.clamp
                .record(r, small((&self.magnitude).into()), small((&self.clamped).into()))
        );
        node!(
            r,
            marks,
            "PLE sqrt",
            "SQRT",
            self.sqrt
                .record(r, small((&self.clamped).into()), small((&self.root).into()))
        );
        node!(
            r,
            marks,
            "PLE apply sign",
            "MUL",
            self.mul.record(
                r,
                small((&self.signs).into()),
                small((&self.root).into()),
                small((&self.signed).into())
            )
        );
        node!(
            r,
            marks,
            "PLE sigmoid + gate",
            "SIGMOID_MUL SIGMOID",
            self.gate.record(
                r,
                s((&self.broadcast).into()),
                small((&self.signed).into()),
                s((&self.gated).into())
            )
        );
        node!(
            r,
            marks,
            "PLE convolution input norm",
            norm_key,
            self.norm.record(
                r,
                s((&self.gated).into()),
                Some(s(self.gamma_conv.all())),
                None,
                s((&self.conv_norm).into()),
                EPS
            )
        );
        let history = view((&self.history).into(), 9, WIDE);
        let padded = view((&self.padded).into(), 10, WIDE);
        let current = View {
            strides: [WIDE, 1, WIDE, WIDE],
            ..view((&self.conv_norm).into(), 1, WIDE)
        };
        node!(
            r,
            marks,
            "PLE append convolution history",
            "CONCAT",
            self.concat.record(r, history, current, padded)
        );
        let tail = View {
            shape: [9, WIDE, 1, 1],
            offset: 1,
            ..padded
        };
        node!(
            r,
            marks,
            "PLE persist convolution history",
            "CPY",
            self.copy.record(r, tail, history)
        );
        node!(
            r,
            marks,
            "PLE IM2COL (descriptors)",
            "~IM2COL",
            self.im2col
                .record(r, (&self.padded).into(), (&self.taps).into(), 1)
        );
        node!(
            r,
            marks,
            "PLE depthwise dot",
            "MUL_MAT_VEC f16 m=1 n=1 k=4 batch=8192",
            self.dot
                .record(r, self.filter.all(), (&self.taps).into(), (&self.dot_out).into())
        );
        node!(
            r,
            marks,
            "PLE contiguous convolution output",
            "CONT",
            self.cont.record(
                r,
                view((&self.dot_out).into(), WIDE, 1),
                view((&self.contiguous).into(), WIDE, 1)
            )
        );
        node!(
            r,
            marks,
            "PLE convolution SiLU",
            "SILU",
            self.silu
                .record(r, s((&self.contiguous).into()), s((&self.conv).into()))
        );
        node!(
            r,
            true,
            "PLE residual sum",
            "MULTI_ADD ADD",
            self.residual.record(
                r,
                s((&self.gated).into()),
                s((&self.conv).into()),
                s(residual),
                s((&self.result).into())
            )
        );
        Ok(())
    }
}
