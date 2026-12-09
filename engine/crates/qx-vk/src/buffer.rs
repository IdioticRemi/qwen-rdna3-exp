//! Storage buffers. Phase 0: one `VkDeviceMemory` per buffer (an arena comes later).

use crate::device::Shared;
use crate::error::{Error, Result, VkContext};
use crate::gpu::Gpu;
use ash::vk;
use std::ptr::NonNull;
use std::sync::Arc;

/// Where a buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    /// `DEVICE_LOCAL` VRAM, not host-visible. Fill via [`Gpu::upload`].
    Device,
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (ReBAR). VRAM the CPU can map.
    DeviceMapped,
    /// System RAM, `HOST_VISIBLE | HOST_COHERENT`, for staging uploads.
    HostUpload,
    /// System RAM, `HOST_VISIBLE | HOST_COHERENT`, `HOST_CACHED` preferred, for readbacks.
    HostReadback,
}

impl MemoryKind {
    fn flags(self) -> (vk::MemoryPropertyFlags, vk::MemoryPropertyFlags) {
        use vk::MemoryPropertyFlags as F;
        match self {
            MemoryKind::Device => (F::DEVICE_LOCAL, F::empty()),
            MemoryKind::DeviceMapped => (F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            MemoryKind::HostUpload => (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            MemoryKind::HostReadback => (F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED),
        }
    }

    pub fn is_mapped(self) -> bool {
        self != MemoryKind::Device
    }
}

/// A GPU buffer usable as a storage/uniform buffer and transfer source/destination.
///
/// Safety model: GPU access only happens inside [`Gpu::run`], which borrows the buffer for the
/// whole submission and waits for completion before returning. Host writes need `&mut self`, so
/// they cannot overlap a submission. `Buffer` is deliberately not `Send`/`Sync` (mapped pointer).
pub struct Buffer {
    pub(crate) shared: Arc<Shared>,
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    kind: MemoryKind,
    mapped: Option<NonNull<u8>>,
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("size", &self.size)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

impl Buffer {
    /// Allocate `size` bytes of `kind` memory. Device-local allocations are checked against the
    /// live WDDM budget first and refused instead of spilling.
    pub fn new(gpu: &Gpu, size: u64, kind: MemoryKind) -> Result<Self> {
        let shared = gpu.shared().clone();
        if size == 0 {
            return Err(Error::Invalid("zero-sized buffer".into()));
        }
        // Check limits before touching Vulkan, so misuse never reaches the driver.
        if matches!(kind, MemoryKind::Device | MemoryKind::DeviceMapped) {
            shared.check_vram(size)?;
        }
        if size > shared.caps.max_buffer_size {
            return Err(Error::Invalid(format!(
                "buffer of {size} bytes exceeds maxBufferSize ({} bytes); split it across buffers",
                shared.caps.max_buffer_size
            )));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let dev = &shared.device;
        // SAFETY: valid device and create info.
        let buffer = unsafe { dev.create_buffer(&info, None) }.vk("vkCreateBuffer")?;
        let destroy_buffer = || {
            // SAFETY: buffer was created above, has no memory bound, and is destroyed once.
            unsafe { dev.destroy_buffer(buffer, None) }
        };

        // SAFETY: buffer is valid.
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let (required, preferred) = kind.flags();
        let Some(memory_type) = shared.memory_type(req.memory_type_bits, required, preferred) else {
            destroy_buffer();
            return Err(Error::Missing(format!("memory type for {kind:?}")));
        };
        if shared.is_vram_type(memory_type)
            && let Err(e) = shared.check_vram(req.size)
        {
            destroy_buffer();
            return Err(e);
        }

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(memory_type);
        // SAFETY: valid device and allocate info.
        let memory = match unsafe { dev.allocate_memory(&alloc, None) }.vk("vkAllocateMemory") {
            Ok(m) => m,
            Err(e) => {
                destroy_buffer();
                return Err(e);
            }
        };
        let free_all = || {
            destroy_buffer();
            // SAFETY: memory was allocated above and is freed once, after the buffer is gone.
            unsafe { dev.free_memory(memory, None) };
        };
        // SAFETY: memory is unbound, large enough (from requirements), offset 0 is aligned.
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) }.vk("vkBindBufferMemory") {
            free_all();
            return Err(e);
        }

        let mapped = if kind.is_mapped() {
            // SAFETY: memory is host-visible (required flags), not currently mapped.
            match unsafe { dev.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                Ok(p) => NonNull::new(p.cast::<u8>()),
                Err(result) => {
                    free_all();
                    return Err(Error::Vk {
                        call: "vkMapMemory",
                        result,
                    });
                }
            }
        } else {
            None
        };

        Ok(Self {
            shared,
            buffer,
            memory,
            size,
            kind,
            mapped,
        })
    }

    /// Allocate a mapped buffer initialised from `data`.
    pub fn from_slice<T: bytemuck::Pod>(gpu: &Gpu, kind: MemoryKind, data: &[T]) -> Result<Self> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let mut b = Self::new(gpu, bytes.len() as u64, kind)?;
        b.write(0, data)?;
        Ok(b)
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn kind(&self) -> MemoryKind {
        self.kind
    }

    fn mapped_range(&self, offset: u64, len: usize) -> Result<NonNull<u8>> {
        let base = self
            .mapped
            .ok_or_else(|| Error::Invalid(format!("buffer of kind {:?} is not host-mapped", self.kind)))?;
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| Error::Invalid("offset overflow".into()))?;
        if end > self.size {
            return Err(Error::Invalid(format!(
                "range {offset}..{end} out of bounds for buffer of {} bytes",
                self.size
            )));
        }
        // offset <= size and the mapping covers the whole allocation, so this stays in bounds.
        Ok(NonNull::new(base.as_ptr().wrapping_add(offset as usize)).expect("non-null mapping"))
    }

    /// Copy `data` into the mapped buffer at byte `offset`.
    pub fn write<T: bytemuck::Pod>(&mut self, offset: u64, data: &[T]) -> Result<()> {
        let src: &[u8] = bytemuck::cast_slice(data);
        let dst = self.mapped_range(offset, src.len())?;
        // SAFETY: dst..dst+len is inside the live mapping (checked above); `&mut self` excludes
        // any concurrent GPU submission using this buffer; src is a distinct host allocation.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), src.len()) };
        Ok(())
    }

    /// Copy from the mapped buffer at byte `offset` into `out`.
    pub fn read<T: bytemuck::Pod>(&self, offset: u64, out: &mut [T]) -> Result<()> {
        let dst: &mut [u8] = bytemuck::cast_slice_mut(out);
        let src = self.mapped_range(offset, dst.len())?;
        // SAFETY: src range is inside the live mapping; no submission is in flight outside
        // `Gpu::run` (which waits); dst is a distinct host allocation.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }

    /// Read the whole buffer as `T`s (size must be a multiple of `size_of::<T>()`).
    pub fn to_vec<T: bytemuck::Pod>(&self) -> Result<Vec<T>> {
        let n = self.size as usize / size_of::<T>();
        if n * size_of::<T>() != self.size as usize {
            return Err(Error::Invalid(format!(
                "buffer size {} not a multiple of {}",
                self.size,
                size_of::<T>()
            )));
        }
        let mut v = vec![T::zeroed(); n];
        self.read(0, &mut v)?;
        Ok(v)
    }
}

/// A bindable byte range of a [`Buffer`] (e.g. one expert matrix inside a 3-D weight tensor).
///
/// Created by [`Buffer::slice`] (bounds- and alignment-checked) or from `&Buffer` (whole buffer).
#[derive(Debug, Clone, Copy)]
pub struct BufRef<'a> {
    pub(crate) buffer: &'a Buffer,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

impl<'a> From<&'a Buffer> for BufRef<'a> {
    fn from(buffer: &'a Buffer) -> Self {
        Self {
            buffer,
            offset: 0,
            size: buffer.size,
        }
    }
}

impl<'a> BufRef<'a> {
    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Buffer {
    /// The range `offset..offset + size`. `offset` must be a multiple of the device's
    /// `minStorageBufferOffsetAlignment` so the range can be bound as a storage buffer.
    pub fn slice(&self, offset: u64, size: u64) -> Result<BufRef<'_>> {
        let align = self.shared.caps.min_storage_buffer_offset_alignment.max(1);
        let end = offset
            .checked_add(size)
            .ok_or_else(|| Error::Invalid("slice overflow".into()))?;
        if size == 0 || end > self.size {
            return Err(Error::Invalid(format!(
                "slice {offset}..{end} out of bounds for buffer of {} bytes",
                self.size
            )));
        }
        if !offset.is_multiple_of(align) {
            return Err(Error::Invalid(format!(
                "slice offset {offset} is not a multiple of minStorageBufferOffsetAlignment {align}"
            )));
        }
        Ok(BufRef {
            buffer: self,
            offset,
            size,
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let dev = &self.shared.device;
        // SAFETY: no submission can be using this buffer (runs are synchronous and borrow it).
        unsafe { dev.destroy_buffer(self.buffer, None) };
        // SAFETY: the buffer bound to this memory is destroyed; freeing also unmaps.
        unsafe { dev.free_memory(self.memory, None) };
    }
}
