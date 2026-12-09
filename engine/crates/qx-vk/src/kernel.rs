//! Compute pipelines built purely from generated [`KernelMeta`].

use crate::device::Shared;
use crate::error::{Error, Result, VkContext};
use crate::gpu::Gpu;
use ash::vk;
use qx_spirv::{BindingKind, KernelMeta, ScalarType};
use std::sync::Arc;

/// A typed specialization-constant value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpecValue {
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
}

impl SpecValue {
    fn ty(self) -> ScalarType {
        match self {
            SpecValue::Bool(_) => ScalarType::Bool,
            SpecValue::U32(_) => ScalarType::U32,
            SpecValue::I32(_) => ScalarType::I32,
            SpecValue::F32(_) => ScalarType::F32,
        }
    }

    fn bits(self) -> u32 {
        match self {
            SpecValue::Bool(b) => u32::from(b),
            SpecValue::U32(v) => v,
            SpecValue::I32(v) => v.cast_unsigned(),
            SpecValue::F32(v) => v.to_bits(),
        }
    }
}

/// Pipeline options.
#[derive(Debug, Clone, Default)]
pub struct KernelOptions {
    /// Specialization-constant overrides `(id, value)`; ids must exist in the kernel.
    pub spec: Vec<(u32, SpecValue)>,
    /// Pin the subgroup (wave) size: 32 = Wave32, 64 = Wave64 (`requiredSubgroupSize`).
    pub subgroup_size: Option<u32>,
    /// Require full subgroups (`REQUIRE_FULL_SUBGROUPS`); `local_size_x` must be a multiple of the subgroup size.
    pub full_subgroups: bool,
}

/// A ready-to-dispatch compute pipeline.
pub struct Kernel {
    pub(crate) shared: Arc<Shared>,
    pub(crate) meta: &'static KernelMeta,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    local_size: [u32; 3],
}

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernel")
            .field("name", &self.meta.name)
            .field("local_size", &self.local_size)
            .finish_non_exhaustive()
    }
}

impl Kernel {
    pub fn new(gpu: &Gpu, meta: &'static KernelMeta, opts: &KernelOptions) -> Result<Self> {
        let shared = gpu.shared().clone();
        let caps = &shared.caps;

        // ---- validate options against the metadata ----
        for (id, value) in &opts.spec {
            let Some(sc) = meta.spec_constants.iter().find(|s| s.id == *id) else {
                return Err(Error::Invalid(format!(
                    "kernel {}: no spec constant with id {id}",
                    meta.name
                )));
            };
            if sc.ty != value.ty() {
                return Err(Error::Invalid(format!(
                    "kernel {}: spec constant {} ({id}) is {:?}, got {value:?}",
                    meta.name, sc.name, sc.ty
                )));
            }
        }
        if meta.bindings.iter().any(|b| b.set != 0) {
            return Err(Error::Invalid(format!(
                "kernel {}: only descriptor set 0 is supported",
                meta.name
            )));
        }
        let mut local_size = meta.local_size;
        for (dim, spec_id) in meta.local_size_spec_ids.iter().enumerate() {
            if let Some(id) = spec_id {
                let default = meta
                    .spec_constants
                    .iter()
                    .find(|s| s.id == *id)
                    .map(|s| s.default_bits);
                let overridden = opts.spec.iter().find(|(i, _)| i == id).map(|(_, v)| v.bits());
                if let Some(v) = overridden.or(default) {
                    local_size[dim] = v;
                }
            }
        }
        let invocations: u64 = local_size.iter().map(|&v| u64::from(v)).product();
        if invocations == 0 || invocations > u64::from(caps.max_workgroup_invocations) {
            return Err(Error::Invalid(format!(
                "kernel {}: workgroup {local_size:?} has {invocations} invocations (max {})",
                meta.name, caps.max_workgroup_invocations
            )));
        }
        if let Some(sg) = opts.subgroup_size
            && !(sg.is_power_of_two() && (caps.min_subgroup_size..=caps.max_subgroup_size).contains(&sg))
        {
            return Err(Error::Invalid(format!(
                "kernel {}: subgroup size {sg} outside supported {}..={}",
                meta.name, caps.min_subgroup_size, caps.max_subgroup_size
            )));
        }
        if opts.full_subgroups {
            let sg = opts.subgroup_size.unwrap_or(caps.max_subgroup_size);
            if !local_size[0].is_multiple_of(sg) {
                return Err(Error::Invalid(format!(
                    "kernel {}: full subgroups need local_size_x ({}) to be a multiple of {sg}",
                    meta.name, local_size[0]
                )));
            }
        }
        let pc = meta.push_constant_size;
        if !pc.is_multiple_of(4) || pc > caps.max_push_constants_bytes {
            return Err(Error::Invalid(format!(
                "kernel {}: push-constant block of {pc} bytes (must be a multiple of 4, <= {})",
                meta.name, caps.max_push_constants_bytes
            )));
        }

        let dev = &shared.device;

        // ---- descriptor set layout (push descriptors) + pipeline layout ----
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = meta
            .bindings
            .iter()
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(descriptor_type(b.kind))
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: valid device and create info.
        let set_layout =
            unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }.vk("vkCreateDescriptorSetLayout")?;

        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(pc)];
        let set_layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(if pc > 0 { &ranges[..] } else { &[] });
        // SAFETY: valid device and create info.
        let layout = match unsafe { dev.create_pipeline_layout(&pl_info, None) }.vk("vkCreatePipelineLayout")
        {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: created above, unused, destroyed once.
                unsafe { dev.destroy_descriptor_set_layout(set_layout, None) };
                return Err(e);
            }
        };
        let destroy_layouts = || {
            // SAFETY: created above, unused by any pipeline, destroyed once.
            unsafe { dev.destroy_pipeline_layout(layout, None) };
            // SAFETY: as above.
            unsafe { dev.destroy_descriptor_set_layout(set_layout, None) };
        };

        // ---- shader module + pipeline ----
        let sm_info = vk::ShaderModuleCreateInfo::default().code(meta.spirv);
        // SAFETY: SPIR-V was validated by spirv-val at build time.
        let module = match unsafe { dev.create_shader_module(&sm_info, None) }.vk("vkCreateShaderModule") {
            Ok(m) => m,
            Err(e) => {
                destroy_layouts();
                return Err(e);
            }
        };

        let entries: Vec<vk::SpecializationMapEntry> = opts
            .spec
            .iter()
            .enumerate()
            .map(|(i, (id, _))| vk::SpecializationMapEntry {
                constant_id: *id,
                offset: (i * 4) as u32,
                size: 4,
            })
            .collect();
        let data: Vec<u32> = opts.spec.iter().map(|(_, v)| v.bits()).collect();
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(bytemuck::cast_slice(&data));
        let entry_name = std::ffi::CString::new(meta.entry_point)
            .map_err(|_| Error::Invalid(format!("kernel {}: entry point contains NUL", meta.name)))?;

        let mut required_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(opts.subgroup_size.unwrap_or(0));
        let mut stage_flags = vk::PipelineShaderStageCreateFlags::empty();
        if opts.full_subgroups {
            stage_flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
        }
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .flags(stage_flags)
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_name)
            .specialization_info(&spec_info);
        if opts.subgroup_size.is_some() {
            stage = stage.push_next(&mut required_sg);
        }
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        // SAFETY: valid device; create info and everything it points to is alive for the call.
        let created = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) };
        // SAFETY: module is only needed during pipeline creation; destroyed once.
        unsafe { dev.destroy_shader_module(module, None) };
        let pipeline = match created {
            Ok(p) => p[0],
            Err((_, result)) => {
                destroy_layouts();
                return Err(Error::Vk {
                    call: "vkCreateComputePipelines",
                    result,
                });
            }
        };

        Ok(Self {
            shared,
            meta,
            pipeline,
            layout,
            set_layout,
            local_size,
        })
    }

    pub fn meta(&self) -> &'static KernelMeta {
        self.meta
    }

    /// Effective workgroup size after specialization.
    pub fn local_size(&self) -> [u32; 3] {
        self.local_size
    }

    /// Workgroups needed to cover `n` items along x with this kernel's `local_size_x`.
    pub fn groups_x(&self, n: u32) -> u32 {
        n.div_ceil(self.local_size[0])
    }
}

pub(crate) fn descriptor_type(kind: BindingKind) -> vk::DescriptorType {
    match kind {
        BindingKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        BindingKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let dev = &self.shared.device;
        // SAFETY: runs are synchronous and borrow the kernel, so no submission uses it now.
        unsafe { dev.destroy_pipeline(self.pipeline, None) };
        // SAFETY: the only pipeline using this layout is destroyed above.
        unsafe { dev.destroy_pipeline_layout(self.layout, None) };
        // SAFETY: the pipeline layout referencing it is destroyed above.
        unsafe { dev.destroy_descriptor_set_layout(self.set_layout, None) };
    }
}
