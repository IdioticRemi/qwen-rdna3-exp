//! The `Gpu` handle: synchronous record → submit → wait runs with GPU timestamps.
//!
//! A recorded command buffer borrows its resources until it is destroyed. Submission is
//! synchronous for both one-shot runs and reusable recordings.

use crate::buffer::{BufRef, Buffer, MemoryKind};
use crate::device::{self, Caps, GpuOptions, Shared, VramStatus};
use crate::error::{Error, Result, VkContext};
use crate::kernel::{Kernel, descriptor_type};
use ash::vk;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Maximum timestamps per run.
pub const MAX_TIMESTAMPS: u32 = 512;

/// The device plus one command buffer, fence and timestamp pool. Not `Sync`: one run at a time.
pub struct Gpu {
    shared: Arc<Shared>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    queries: vk::QueryPool,
    timeout_ns: u64,
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu")
            .field("device", &self.shared.caps.device_name)
            .finish_non_exhaustive()
    }
}

/// GPU timestamps of one run.
#[derive(Debug, Clone, Default)]
pub struct RunReport {
    /// `(label, ns since the first timestamp)`, in recording order.
    pub timestamps: Vec<(String, f64)>,
    /// Host wall time from submit to fence signal.
    pub wall: Duration,
}

impl RunReport {
    /// GPU nanoseconds between two labelled timestamps.
    pub fn span_ns(&self, from: &str, to: &str) -> Option<f64> {
        let t = |l: &str| self.timestamps.iter().find(|(n, _)| n == l).map(|(_, t)| *t);
        Some(t(to)? - t(from)?)
    }
}

impl Gpu {
    /// Open the RX 7900 XTX (acquires the process GPU guard first).
    pub fn new(opts: GpuOptions) -> Result<Self> {
        let shared = device::create_shared(&opts)?;
        let dev = &shared.device;
        // SAFETY: the family index was validated at device creation; queue 0 exists.
        let queue = unsafe { dev.get_device_queue(shared.caps.queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(shared.caps.queue_family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        // SAFETY: valid device and create info.
        let pool = unsafe { dev.create_command_pool(&pool_info, None) }.vk("vkCreateCommandPool")?;
        let mut gpu = Self {
            shared: shared.clone(),
            queue,
            pool,
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            queries: vk::QueryPool::null(),
            timeout_ns: opts.submit_timeout_ms * 1_000_000,
        };
        // From here, `gpu`'s Drop cleans up whatever was created.
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: valid pool.
        gpu.cmd = unsafe { dev.allocate_command_buffers(&alloc) }.vk("vkAllocateCommandBuffers")?[0];
        // SAFETY: valid device.
        gpu.fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }.vk("vkCreateFence")?;
        let qp = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(MAX_TIMESTAMPS);
        // SAFETY: valid device and create info.
        gpu.queries = unsafe { dev.create_query_pool(&qp, None) }.vk("vkCreateQueryPool")?;
        Ok(gpu)
    }

    pub(crate) fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    pub fn caps(&self) -> &Caps {
        &self.shared.caps
    }

    /// Live WDDM dedicated-VRAM budget/usage.
    pub fn vram(&self) -> VramStatus {
        self.shared.vram_status()
    }

    /// Check a planned batch of local allocations against the same budget as individual buffers.
    pub fn check_vram(&self, bytes: u64, margin: u64) -> Result<()> {
        self.shared.check_vram_with_margin(bytes, margin)
    }

    /// Record with `f`, submit, wait, and return timestamps.
    pub fn run<'a>(&mut self, f: impl FnOnce(&mut Recorder<'a>) -> Result<()>) -> Result<RunReport> {
        let dev = &self.shared.device;
        // SAFETY: the previous run completed before returning, so this pool has no pending work.
        unsafe { dev.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()) }
            .vk("vkResetCommandPool")?;
        let labels = self.record_commands(
            self.cmd,
            self.queries,
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            f,
        )?;
        self.submit(self.cmd, self.queries, &labels)
    }

    /// Record commands once with a dedicated pool and retain all referenced resources.
    pub fn record<'a>(&self, f: impl FnOnce(&mut Recorder<'a>) -> Result<()>) -> Result<Recorded<'a>> {
        let dev = &self.shared.device;
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(self.shared.caps.queue_family);
        // SAFETY: valid device and queue family.
        let pool = unsafe { dev.create_command_pool(&info, None) }.vk("vkCreateCommandPool")?;
        let mut recording = Recorded {
            shared: self.shared.clone(),
            pool,
            cmd: vk::CommandBuffer::null(),
            queries: vk::QueryPool::null(),
            labels: Vec::new(),
            _borrows: std::marker::PhantomData,
        };
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: valid pool; exactly one primary command buffer is allocated.
        recording.cmd = unsafe { dev.allocate_command_buffers(&alloc) }.vk("vkAllocateCommandBuffers")?[0];
        let query_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(MAX_TIMESTAMPS);
        // SAFETY: valid device and create info.
        recording.queries = unsafe { dev.create_query_pool(&query_info, None) }.vk("vkCreateQueryPool")?;
        recording.labels = self.record_commands(
            recording.cmd,
            recording.queries,
            vk::CommandBufferUsageFlags::empty(),
            f,
        )?;
        Ok(recording)
    }

    /// Submit an existing recording. On return it can be submitted again or destroyed.
    pub fn replay(&mut self, recording: &Recorded<'_>) -> Result<RunReport> {
        if !Arc::ptr_eq(&self.shared, &recording.shared) {
            return Err(Error::Invalid("recording belongs to a different Gpu".into()));
        }
        self.submit(recording.cmd, recording.queries, &recording.labels)
    }

    fn record_commands<'a>(
        &self,
        cmd: vk::CommandBuffer,
        queries: vk::QueryPool,
        flags: vk::CommandBufferUsageFlags,
        f: impl FnOnce(&mut Recorder<'a>) -> Result<()>,
    ) -> Result<Vec<String>> {
        let dev = &self.shared.device;
        let begin = vk::CommandBufferBeginInfo::default().flags(flags);
        // SAFETY: the caller passes a freshly allocated command buffer or one from a reset pool.
        unsafe { dev.begin_command_buffer(cmd, &begin) }.vk("vkBeginCommandBuffer")?;
        let mut rec = Recorder {
            shared: self.shared.clone(),
            cmd,
            queries,
            labels: Vec::new(),
            _borrows: std::marker::PhantomData,
        };
        f(&mut rec)?;
        // SAFETY: the command buffer is recording.
        unsafe { dev.end_command_buffer(cmd) }.vk("vkEndCommandBuffer")?;
        Ok(rec.labels)
    }

    fn submit(
        &mut self,
        cmd: vk::CommandBuffer,
        queries: vk::QueryPool,
        labels: &[String],
    ) -> Result<RunReport> {
        let dev = &self.shared.device;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        // SAFETY: no submission is pending, so the shared fence may be reset.
        unsafe { dev.reset_fences(&[self.fence]) }.vk("vkResetFences")?;
        let start = Instant::now();
        // SAFETY: executable command buffer, unsignaled fence, and exclusive queue access.
        unsafe { dev.queue_submit(self.queue, &submit, self.fence) }.vk("vkQueueSubmit")?;
        // SAFETY: fence was just submitted.
        if let Err(result) = unsafe { dev.wait_for_fences(&[self.fence], true, self.timeout_ns) } {
            // SAFETY: exclusive queue access. Drain pending work before resource borrows can end.
            let _ = unsafe { dev.queue_wait_idle(self.queue) };
            return Err(if result == vk::Result::TIMEOUT {
                Error::Timeout {
                    millis: self.timeout_ns / 1_000_000,
                }
            } else {
                Error::Vk {
                    call: "vkWaitForFences",
                    result,
                }
            });
        }
        let wall = start.elapsed();

        let mut timestamps = Vec::with_capacity(labels.len());
        if !labels.is_empty() {
            let mut raw = vec![0u64; labels.len()];
            // SAFETY: queries 0..len were written by the completed submission.
            unsafe { dev.get_query_pool_results(queries, 0, &mut raw, vk::QueryResultFlags::TYPE_64) }
                .vk("vkGetQueryPoolResults")?;
            let bits = self.shared.caps.timestamp_valid_bits;
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            let period = f64::from(self.shared.caps.timestamp_period_ns);
            let t0 = raw[0] & mask;
            for (label, t) in labels.iter().cloned().zip(raw) {
                let dt = (t & mask).wrapping_sub(t0) & mask;
                timestamps.push((label, dt as f64 * period));
            }
        }
        Ok(RunReport { timestamps, wall })
    }

    /// Copy `data` into any buffer (via a temporary staging buffer for device-only memory).
    pub fn upload<T: bytemuck::Pod>(&mut self, dst: &mut Buffer, data: &[T]) -> Result<()> {
        if dst.kind().is_mapped() {
            return dst.write(0, data);
        }
        let staging = Buffer::from_slice(self, MemoryKind::HostUpload, data)?;
        let size = staging.size();
        let dst: &Buffer = dst;
        self.run(|r| r.copy(&staging, dst, size)).map(|_| ())
    }

    /// Copy `data` into `dst` starting at byte `offset` (staging copy for device-only memory).
    pub fn upload_at<T: bytemuck::Pod>(&mut self, dst: &mut Buffer, offset: u64, data: &[T]) -> Result<()> {
        if dst.kind().is_mapped() {
            return dst.write(offset, data);
        }
        let staging = Buffer::from_slice(self, MemoryKind::HostUpload, data)?;
        let size = staging.size();
        let dst: &Buffer = dst;
        let dst_range = BufRef {
            buffer: dst,
            offset,
            size,
        };
        if offset.checked_add(size).is_none_or(|end| end > dst.size()) {
            return Err(Error::Invalid(format!(
                "upload of {size} bytes at {offset} exceeds {} bytes",
                dst.size()
            )));
        }
        self.run(|r| r.copy_range((&staging).into(), dst_range))
            .map(|_| ())
    }

    /// Read any buffer back to the host (via a staging buffer for device-only memory).
    pub fn download<T: bytemuck::Pod>(&mut self, src: &Buffer) -> Result<Vec<T>> {
        if src.kind().is_mapped() {
            return src.to_vec();
        }
        let staging = Buffer::new(self, src.size(), MemoryKind::HostReadback)?;
        self.run(|r| {
            r.barrier();
            r.copy(src, &staging, src.size())?;
            r.host_read_barrier();
            Ok(())
        })?;
        staging.to_vec()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let dev = &self.shared.device;
        // SAFETY: wait for any in-flight work before destroying the objects it uses.
        let _ = unsafe { dev.queue_wait_idle(self.queue) };
        if self.queries != vk::QueryPool::null() {
            // SAFETY: idle; destroyed once.
            unsafe { dev.destroy_query_pool(self.queries, None) };
        }
        if self.fence != vk::Fence::null() {
            // SAFETY: idle; destroyed once.
            unsafe { dev.destroy_fence(self.fence, None) };
        }
        // SAFETY: idle; destroying the pool frees its command buffers.
        unsafe { dev.destroy_command_pool(self.pool, None) };
    }
}

/// A reusable Vulkan recording, with a private command pool and timestamp queries.
#[derive(Debug)]
pub struct Recorded<'a> {
    shared: Arc<Shared>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    queries: vk::QueryPool,
    labels: Vec<String>,
    _borrows: std::marker::PhantomData<&'a Buffer>,
}

impl Drop for Recorded<'_> {
    fn drop(&mut self) {
        let dev = &self.shared.device;
        // SAFETY: replay drains submissions before returning. Destroying the pool frees its commands.
        unsafe { dev.destroy_command_pool(self.pool, None) };
        if self.queries != vk::QueryPool::null() {
            // SAFETY: no pending commands reference the queries, and this owns the pool.
            unsafe { dev.destroy_query_pool(self.queries, None) };
        }
    }
}

/// Records commands while borrowing all referenced resources for the life of the recording.
pub struct Recorder<'a> {
    shared: Arc<Shared>,
    cmd: vk::CommandBuffer,
    queries: vk::QueryPool,
    labels: Vec<String>,
    _borrows: std::marker::PhantomData<&'a Buffer>,
}

impl std::fmt::Debug for Recorder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("timestamps", &self.labels.len())
            .finish_non_exhaustive()
    }
}

impl<'a> Recorder<'a> {
    fn same_device(&self, other: &Arc<Shared>, what: &str) -> Result<()> {
        if Arc::ptr_eq(&self.shared, other) {
            Ok(())
        } else {
            Err(Error::Invalid(format!("{what} belongs to a different Gpu")))
        }
    }

    /// Dispatch `kernel` with `push` constants. `buffers` bind to the kernel's bindings in
    /// ascending binding order.
    pub fn dispatch<P: bytemuck::Pod>(
        &mut self,
        kernel: &'a Kernel,
        buffers: &[&'a Buffer],
        push: &P,
        groups: [u32; 3],
    ) -> Result<()> {
        let refs: Vec<BufRef<'a>> = buffers.iter().map(|&b| b.into()).collect();
        self.dispatch_raw(kernel, &refs, bytemuck::bytes_of(push), groups)
    }

    /// Like [`Self::dispatch`] but binds buffer ranges ([`Buffer::slice`]), e.g. one expert's
    /// weights inside a larger tensor buffer.
    pub fn dispatch_ranges<P: bytemuck::Pod>(
        &mut self,
        kernel: &'a Kernel,
        buffers: &[BufRef<'a>],
        push: &P,
        groups: [u32; 3],
    ) -> Result<()> {
        self.dispatch_raw(kernel, buffers, bytemuck::bytes_of(push), groups)
    }

    /// Dispatch a kernel that has no push-constant block.
    pub fn dispatch_no_push(
        &mut self,
        kernel: &'a Kernel,
        buffers: &[&'a Buffer],
        groups: [u32; 3],
    ) -> Result<()> {
        let refs: Vec<BufRef<'a>> = buffers.iter().map(|&b| b.into()).collect();
        self.dispatch_raw(kernel, &refs, &[], groups)
    }

    fn dispatch_raw(
        &mut self,
        kernel: &'a Kernel,
        buffers: &[BufRef<'a>],
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<()> {
        let meta = kernel.meta;
        self.same_device(&kernel.shared, "kernel")?;
        if push.len() != meta.push_constant_size as usize {
            return Err(Error::Invalid(format!(
                "kernel {}: push constants are {} bytes, expected {}",
                meta.name,
                push.len(),
                meta.push_constant_size
            )));
        }
        if buffers.len() != meta.bindings.len() {
            return Err(Error::Invalid(format!(
                "kernel {}: got {} buffers, kernel has {} bindings ({})",
                meta.name,
                buffers.len(),
                meta.bindings.len(),
                meta.bindings
                    .iter()
                    .map(|b| format!("{}={}", b.binding, b.name))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let max = self.shared.caps.max_workgroup_count;
        if groups.iter().zip(max).any(|(&g, m)| g == 0 || g > m) {
            return Err(Error::Invalid(format!(
                "kernel {}: invalid group count {groups:?} (max {max:?})",
                meta.name
            )));
        }
        for b in buffers {
            self.same_device(&b.buffer.shared, "buffer")?;
        }

        let infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|b| vk::DescriptorBufferInfo {
                buffer: b.buffer.buffer,
                offset: b.offset,
                range: b.size,
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = meta
            .bindings
            .iter()
            .zip(infos.chunks(1))
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(binding.binding)
                    .descriptor_type(descriptor_type(binding.kind))
                    .buffer_info(info)
            })
            .collect();

        let dev = &self.shared.device;
        // SAFETY: recording; pipeline is valid and owned by a kernel borrowed for 'a.
        unsafe { dev.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline) };
        // SAFETY: recording; writes match the push-descriptor set layout built from the same metadata.
        unsafe {
            self.shared.push_descriptor.cmd_push_descriptor_set(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                kernel.layout,
                0,
                &writes,
            )
        };
        if !push.is_empty() {
            // SAFETY: recording; size equals the layout's push-constant range (checked above).
            unsafe {
                dev.cmd_push_constants(self.cmd, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, push)
            };
        }
        // SAFETY: recording; pipeline, descriptors and push constants are bound; counts validated.
        unsafe { dev.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]) };
        Ok(())
    }

    /// Full compute/transfer → compute/transfer memory barrier.
    pub fn barrier(&mut self) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )];
        let dep = vk::DependencyInfo::default().memory_barriers(&mb);
        // SAFETY: recording; synchronization2 is enabled.
        unsafe { self.shared.device.cmd_pipeline_barrier2(self.cmd, &dep) };
    }

    /// Make shader and transfer writes visible to mapped host reads after submission completes.
    pub fn host_read_barrier(&mut self) {
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: the command buffer is recording and synchronization2 is enabled.
        unsafe { self.shared.device.cmd_pipeline_barrier2(self.cmd, &dependency) };
    }

    /// Write a GPU timestamp after all previously recorded work completes.
    pub fn timestamp(&mut self, label: impl Into<String>) -> Result<()> {
        let idx = u32::try_from(self.labels.len()).unwrap_or(u32::MAX);
        if idx >= MAX_TIMESTAMPS {
            return Err(Error::Invalid(format!(
                "more than {MAX_TIMESTAMPS} timestamps in one run"
            )));
        }
        if idx == 0 {
            // SAFETY: recording; this pool belongs to this command buffer and is idle at submission.
            unsafe {
                self.shared
                    .device
                    .cmd_reset_query_pool(self.cmd, self.queries, 0, MAX_TIMESTAMPS)
            };
        }
        // SAFETY: recording; query idx is reset by the preceding command and written once.
        unsafe {
            self.shared.device.cmd_write_timestamp2(
                self.cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.queries,
                idx,
            )
        };
        self.labels.push(label.into());
        Ok(())
    }

    /// Copy `size` bytes from the start of `src` to the start of `dst`.
    pub fn copy(&mut self, src: &'a Buffer, dst: &'a Buffer, size: u64) -> Result<()> {
        self.same_device(&src.shared, "copy source")?;
        self.same_device(&dst.shared, "copy destination")?;
        if size == 0 || size > src.size() || size > dst.size() {
            return Err(Error::Invalid(format!(
                "copy of {size} bytes between buffers of {} and {} bytes",
                src.size(),
                dst.size()
            )));
        }
        let region = [vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size,
        }];
        // SAFETY: recording; both buffers are valid for 'a and the region is in bounds.
        unsafe {
            self.shared
                .device
                .cmd_copy_buffer(self.cmd, src.buffer, dst.buffer, &region)
        };
        Ok(())
    }

    /// Copy `src` into `dst` (equal-sized ranges, possibly at offsets).
    pub fn copy_range(&mut self, src: BufRef<'a>, dst: BufRef<'a>) -> Result<()> {
        self.same_device(&src.buffer.shared, "copy source")?;
        self.same_device(&dst.buffer.shared, "copy destination")?;
        if src.size != dst.size {
            return Err(Error::Invalid(format!(
                "copy_range sizes differ: {} vs {}",
                src.size, dst.size
            )));
        }
        let region = [vk::BufferCopy {
            src_offset: src.offset,
            dst_offset: dst.offset,
            size: src.size,
        }];
        // SAFETY: recording; both buffers are valid for 'a; BufRef ranges are in bounds by construction.
        unsafe {
            self.shared
                .device
                .cmd_copy_buffer(self.cmd, src.buffer.buffer, dst.buffer.buffer, &region)
        };
        Ok(())
    }

    /// Fill the whole buffer with a repeated 32-bit `value` (size must be a multiple of 4).
    pub fn fill(&mut self, buf: &'a Buffer, value: u32) -> Result<()> {
        self.same_device(&buf.shared, "fill target")?;
        if !buf.size().is_multiple_of(4) {
            return Err(Error::Invalid(format!(
                "fill needs a multiple of 4 bytes, got {}",
                buf.size()
            )));
        }
        // SAFETY: recording; buffer valid for 'a; whole range, 4-byte aligned size.
        unsafe {
            self.shared
                .device
                .cmd_fill_buffer(self.cmd, buf.buffer, 0, vk::WHOLE_SIZE, value)
        };
        Ok(())
    }
}
