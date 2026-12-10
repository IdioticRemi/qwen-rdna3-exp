use super::*;
use crate::ops::qsa::Qsa;

pub const VOCAB: u32 = 248_320;

pub struct Head {
    norm: RmsNorm,
    down: Dense,
    up: Dense,
    silu: UnaryKernel,
    mix: HcPre,
    project: Dense,
    argmax: Qsa,
    gamma: GpuTensor,
    down_weight: GpuTensor,
    up_weight: GpuTensor,
    output: GpuTensor,
    normalized: Buffer,
    rank: Buffer,
    activated: Buffer,
    gate: Buffer,
    mixed: Buffer,
    pub(crate) logits: Buffer,
    work: Buffer,
    pub(crate) ids: Buffer,
}

impl Head {
    pub fn new(gpu: &mut Gpu, model: &MappedModel) -> Result<Self> {
        Ok(Self {
            norm: RmsNorm::new(gpu, WIDTH, RmsMode::Weighted)?,
            down: dense(gpu, 256, WIDE, GgmlType::Q8_0)?,
            up: dense(gpu, WIDE, 256, GgmlType::Q8_0)?,
            silu: UnaryKernel::new(gpu, Unary::Silu, false)?,
            mix: HcPre::new(gpu, true)?,
            project: dense(gpu, VOCAB, WIDTH, GgmlType::Q6_K)?,
            argmax: Qsa::new(gpu)?,
            gamma: GpuTensor::upload(gpu, model, "output_hc_norm.weight")?,
            down_weight: GpuTensor::upload(gpu, model, "output_hc_down.weight")?,
            up_weight: GpuTensor::upload(gpu, model, "output_hc_up.weight")?,
            output: GpuTensor::upload(gpu, model, "output.weight")?,
            normalized: dest(gpu, WIDE)?,
            rank: dest(gpu, 256)?,
            activated: dest(gpu, 256)?,
            gate: dest(gpu, WIDE)?,
            mixed: dest(gpu, WIDTH)?,
            logits: dest(gpu, VOCAB)?,
            work: device_buffer(gpu, Qsa::argmax_scratch_bytes(1))?,
            ids: Buffer::new(gpu, 4, MemoryKind::HostReadback)?,
        })
    }

    pub fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        residual: BufRef<'a>,
        marks: bool,
        end_mark: bool,
    ) -> Result<()> {
        let xn = (&self.normalized).into();
        let mixed = (&self.mixed).into();
        let logits = (&self.logits).into();
        node!(
            r,
            marks,
            "head stream norm",
            "RMS_NORM_MUL RMS_NORM(2048,4,1,1)",
            self.norm.record(
                r,
                view(residual, WIDTH, 4),
                Some(view(self.gamma.all(), WIDTH, 4)),
                None,
                view(xn, WIDTH, 4),
                EPS
            )
        );
        node!(
            r,
            marks,
            "head down + scale",
            "MUL_MAT_SCALE MUL_MAT_VEC q8_0 m=256 n=1 k=8192",
            self.down
                .record_scaled(r, self.down_weight.all(), xn, (&self.rank).into(), 0.25)
        );
        node!(
            r,
            marks,
            "head rank SiLU",
            "SILU",
            self.silu.record(
                r,
                view((&self.rank).into(), 256, 1),
                view((&self.activated).into(), 256, 1)
            )
        );
        node!(
            r,
            marks,
            "head up projection",
            "MUL_MAT_VEC q8_0 m=8192 n=1 k=256",
            self.up.record(
                r,
                self.up_weight.all(),
                (&self.activated).into(),
                (&self.gate).into()
            )
        );
        node!(
            r,
            marks,
            "head stream mix",
            "DSV4_HC_PRE",
            self.mix.record(r, xn, (&self.gate).into(), mixed, 1, 0.25)
        );
        node!(
            r,
            marks,
            "language-model logits",
            "MUL_MAT_VEC q6_K m=248320 n=1 k=2048",
            self.project.record(r, self.output.all(), mixed, logits)
        );
        node!(
            r,
            end_mark,
            "argmax (two passes)",
            "-",
            self.argmax
                .argmax(r, logits, (&self.work).into(), (&self.ids).into(), 1)
        );
        Ok(())
    }
}

impl std::fmt::Debug for Head {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Head")
            .field("geometry", &VOCAB)
            .finish_non_exhaustive()
    }
}
