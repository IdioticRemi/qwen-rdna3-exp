//! Device-resident copies of GGUF tensors.

use qx_gguf::{GgmlType, MappedModel};
use qx_vk::{BufRef, Buffer, Gpu, MemoryKind};

/// One GGUF tensor uploaded to device-local VRAM (raw ggml block bytes, unchanged layout).
#[derive(Debug)]
pub struct GpuTensor {
    pub name: String,
    pub ty: GgmlType,
    /// ggml `ne` (dimension 0 fastest).
    pub ne: Vec<u64>,
    pub buffer: Buffer,
}

impl GpuTensor {
    /// Upload tensor `name` from the mapped model (must fit one buffer: <= `maxBufferSize`).
    pub fn upload(gpu: &mut Gpu, model: &MappedModel, name: &str) -> anyhow::Result<Self> {
        let t = model.require(name)?;
        let mut buffer = Buffer::new(gpu, t.bytes.len() as u64, MemoryKind::Device)?;
        gpu.upload_at(&mut buffer, 0, t.bytes)?;
        Ok(Self {
            name: name.to_string(),
            ty: t.info.ty,
            ne: t.info.ne.clone(),
            buffer,
        })
    }

    /// Bytes of one `ne[0]` row.
    pub fn row_bytes(&self) -> u64 {
        self.ty.row_bytes(&self.ne[..1]).unwrap_or(0)
    }

    /// The whole tensor as a binding.
    pub fn all(&self) -> BufRef<'_> {
        (&self.buffer).into()
    }

    /// The 2-D matrix `[ne0, ne1]` at index `i2` of a 3-D tensor (one expert), as a binding.
    pub fn matrix(&self, i2: u64) -> anyhow::Result<BufRef<'_>> {
        let per = self.row_bytes() * self.ne.get(1).copied().unwrap_or(1);
        Ok(self.buffer.slice(i2 * per, per)?)
    }
}
