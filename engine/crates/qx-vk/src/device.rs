//! Instance/device creation, capability report, and the WDDM VRAM budget query.

use crate::error::{Error, Result, VkContext};
use crate::guard;
use ash::vk;
use std::ffi::{CStr, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// AMD PCI vendor id.
pub const VENDOR_AMD: u32 = 0x1002;
/// Navi 31 (RX 7900 XTX / XT / GRE) PCI device id.
pub const DEVICE_NAVI31: u32 = 0x744C;

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
static VALIDATION_ERRORS: AtomicU32 = AtomicU32::new(0);

/// Number of validation-layer errors reported in this process so far. Tests assert this is 0.
pub fn validation_error_count() -> u32 {
    VALIDATION_ERRORS.load(Ordering::Relaxed)
}

/// Options for [`crate::Gpu::new`].
#[derive(Debug, Clone)]
pub struct GpuOptions {
    /// Enable `VK_LAYER_KHRONOS_validation` (default: env `QX_VK_VALIDATION=1`).
    /// The layer must be discoverable (`cargo xtask` sets `VK_ADD_LAYER_PATH` to the local SDK).
    pub validation: bool,
    /// Dedicated-VRAM headroom kept free below the WDDM budget, in MiB (default 512).
    pub vram_margin_mib: u64,
    /// Maximum time to wait for one submission, in ms (default 10 000).
    pub submit_timeout_ms: u64,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            validation: std::env::var("QX_VK_VALIDATION").is_ok_and(|v| v == "1"),
            vram_margin_mib: 512,
            submit_timeout_ms: 10_000,
        }
    }
}

/// One supported cooperative-matrix (WMMA) shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoopMatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: String,
    pub b: String,
    pub c: String,
    pub result: String,
    pub scope: String,
}

/// Live device capabilities (the Rust twin of `scripts/vk_hw_caps.py`).
#[derive(Debug, Clone)]
pub struct Caps {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: (u32, u32, u32),
    pub driver_name: String,
    pub driver_info: String,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_shared_memory_bytes: u32,
    pub max_workgroup_invocations: u32,
    pub max_workgroup_size: [u32; 3],
    pub max_workgroup_count: [u32; 3],
    pub max_push_constants_bytes: u32,
    pub max_storage_buffer_range: u32,
    /// `maintenance4` `maxBufferSize` (2 GiB on this driver): weights must be split across buffers.
    pub max_buffer_size: u64,
    /// Required alignment of storage-buffer binding offsets.
    pub min_storage_buffer_offset_alignment: u64,
    pub timestamp_period_ns: f32,
    pub timestamp_valid_bits: u32,
    pub queue_family: u32,
    pub compute_only_queue: bool,
    pub coop_matrix: Vec<CoopMatrixShape>,
}

/// Dedicated-VRAM status from `VK_EXT_memory_budget` (reflects WDDM's live budget).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramStatus {
    pub heap_size: u64,
    pub budget: u64,
    pub usage: u64,
}

/// Device state shared (via `Arc`) by every resource so the device outlives them all.
pub(crate) struct Shared {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub device: ash::Device,
    pub physical: vk::PhysicalDevice,
    pub push_descriptor: ash::khr::push_descriptor::Device,
    pub debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub vram_heap: u32,
    pub vram_margin: u64,
    /// Dedicated VRAM held by *other* processes, measured once on first large allocation.
    pub others_baseline: std::sync::OnceLock<Option<u64>>,
    pub caps: Caps,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared")
            .field("device", &self.caps.device_name)
            .finish_non_exhaustive()
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: every child object holds an Arc<Shared>, so none is alive here; idle first.
        let _ = unsafe { self.device.device_wait_idle() };
        // SAFETY: device is idle and no child objects remain (see above).
        unsafe { self.device.destroy_device(None) };
        if let Some((loader, messenger)) = self.debug.take() {
            // SAFETY: messenger was created from this instance and is destroyed exactly once.
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        // SAFETY: all instance children (device, messenger) were destroyed above.
        unsafe { self.instance.destroy_instance(None) };
        let _ = &self.entry; // the loader library must outlive the instance; dropped after this.
    }
}

impl Shared {
    /// Index of a memory type that has all `required` flags (and prefers `preferred`).
    pub fn memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let candidates = || {
            types
                .iter()
                .enumerate()
                .filter(move |(i, t)| type_bits & (1 << i) != 0 && t.property_flags.contains(required))
        };
        candidates()
            .find(|(_, t)| t.property_flags.contains(preferred))
            .or_else(|| candidates().next())
            .map(|(i, _)| i as u32)
    }

    pub fn is_vram_type(&self, memory_type: u32) -> bool {
        self.memory.memory_types[memory_type as usize].heap_index == self.vram_heap
    }

    pub fn vram_status(&self) -> VramStatus {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: physical device belongs to this instance; the chain is valid for the call.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical, &mut props)
        };
        let heap_size = props.memory_properties.memory_heaps[self.vram_heap as usize].size;
        let h = self.vram_heap as usize;
        VramStatus {
            heap_size,
            budget: budget.heap_budget[h],
            usage: budget.heap_usage[h],
        }
    }

    /// Refuse a device-local allocation that would push usage past `budget - margin`.
    pub fn check_vram(&self, requested: u64) -> Result<()> {
        self.check_vram_with_margin(requested, self.vram_margin)
    }

    pub fn check_vram_with_margin(&self, requested: u64, margin: u64) -> Result<()> {
        let margin = margin.max(self.vram_margin);
        let s = self.vram_status();
        // VK_EXT_memory_budget only sees this process, so it cannot protect the WDDM spill cliff
        // while DWM, browsers, games etc. hold VRAM. Once our own usage gets large, also cap at
        // `ceiling - (system usage of other processes at first measurement)`.
        let mut budget = s.budget;
        if s.usage.saturating_add(requested) > SYSTEM_CHECK_ABOVE {
            let others = self
                .others_baseline
                .get_or_init(|| crate::vram::system_dedicated_usage().map(|sys| sys.saturating_sub(s.usage)))
                .ok_or_else(|| Error::Missing("WDDM system dedicated VRAM usage counter".into()))?;
            budget = budget.min(crate::vram::wddm_ceiling().saturating_sub(others));
        }
        if s.usage.saturating_add(requested).saturating_add(margin) > budget {
            return Err(Error::VramBudget {
                requested,
                usage: s.usage,
                budget,
                margin,
            });
        }
        Ok(())
    }
}

/// Own usage above which the system-wide (other processes) VRAM check kicks in.
const SYSTEM_CHECK_ABOVE: u64 = 4 << 30;

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        VALIDATION_ERRORS.fetch_add(1, Ordering::Relaxed);
    }
    if !data.is_null() {
        // SAFETY: the loader passes a valid callback-data pointer for the duration of the call.
        let p_message = unsafe { (*data).p_message };
        if !p_message.is_null() {
            // SAFETY: p_message is a NUL-terminated string valid for the duration of the call.
            let msg = unsafe { CStr::from_ptr(p_message) };
            eprintln!("[vulkan {severity:?}] {}", msg.to_string_lossy());
        }
    }
    vk::FALSE
}

fn c_str_lossy(r: std::result::Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    r.map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn component_type(t: vk::ComponentTypeKHR) -> String {
    match t {
        vk::ComponentTypeKHR::FLOAT16 => "f16".into(),
        vk::ComponentTypeKHR::FLOAT32 => "f32".into(),
        vk::ComponentTypeKHR::SINT8 => "s8".into(),
        vk::ComponentTypeKHR::UINT8 => "u8".into(),
        vk::ComponentTypeKHR::SINT32 => "s32".into(),
        vk::ComponentTypeKHR::UINT32 => "u32".into(),
        other => format!("{other:?}"),
    }
}

/// Build the shared device. Acquires the GPU guard first.
pub(crate) fn create_shared(opts: &GpuOptions) -> Result<Arc<Shared>> {
    guard::acquire()?;

    // SAFETY: loading the system Vulkan loader (vulkan-1.dll); no other preconditions.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;

    let mut layers: Vec<*const i8> = Vec::new();
    let mut instance_exts: Vec<*const i8> = Vec::new();
    if opts.validation {
        // SAFETY: plain query on a loaded entry.
        let available = unsafe { entry.enumerate_instance_layer_properties() }
            .vk("vkEnumerateInstanceLayerProperties")?;
        let found = available
            .iter()
            .any(|l| l.layer_name_as_c_str() == Ok(VALIDATION_LAYER));
        if !found {
            return Err(Error::Missing(
                "VK_LAYER_KHRONOS_validation not found; run through `cargo xtask` (sets VK_ADD_LAYER_PATH to tools/VulkanSDK/Bin)".into(),
            ));
        }
        layers.push(VALIDATION_LAYER.as_ptr());
        instance_exts.push(ash::ext::debug_utils::NAME.as_ptr());
    }

    let app = vk::ApplicationInfo::default()
        .application_name(c"qx-engine")
        .engine_name(c"qx")
        .api_version(vk::API_VERSION_1_3);
    let ici = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&instance_exts);
    // SAFETY: create info and the arrays it points to are alive for the call.
    let instance = unsafe { entry.create_instance(&ici, None) }.vk("vkCreateInstance")?;

    // From here on, wrap partially-built state so errors still tear down the instance.
    let result = finish_device(entry.clone(), instance.clone(), opts);
    if result.is_err() {
        // SAFETY: finish_device destroys any device/messenger it created before returning Err.
        unsafe { instance.destroy_instance(None) };
    }
    result
}

fn finish_device(entry: ash::Entry, instance: ash::Instance, opts: &GpuOptions) -> Result<Arc<Shared>> {
    let debug = if opts.validation {
        let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
        let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_callback));
        // SAFETY: valid instance with VK_EXT_debug_utils enabled; callback is 'static.
        let messenger = unsafe { loader.create_debug_utils_messenger(&info, None) }
            .vk("vkCreateDebugUtilsMessengerEXT")?;
        Some((loader, messenger))
    } else {
        None
    };
    let destroy_debug = |debug: &Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>| {
        if let Some((loader, messenger)) = debug {
            // SAFETY: created above from this instance, destroyed once on the error path.
            unsafe { loader.destroy_debug_utils_messenger(*messenger, None) };
        }
    };

    match build_device(&entry, &instance, opts, debug.clone()) {
        Ok(shared) => Ok(shared),
        Err(e) => {
            destroy_debug(&debug);
            Err(e)
        }
    }
}

fn pick_physical(instance: &ash::Instance) -> Result<vk::PhysicalDevice> {
    // SAFETY: plain query on a valid instance.
    let devices = unsafe { instance.enumerate_physical_devices() }.vk("vkEnumeratePhysicalDevices")?;
    let mut seen = Vec::new();
    for pd in devices {
        // SAFETY: pd was returned by this instance.
        let p = unsafe { instance.get_physical_device_properties(pd) };
        let name = c_str_lossy(p.device_name_as_c_str());
        if p.vendor_id == VENDOR_AMD && p.device_id == DEVICE_NAVI31 {
            return Ok(pd);
        }
        seen.push(format!("{name} [{:04x}:{:04x}]", p.vendor_id, p.device_id));
    }
    Err(Error::NoDevice(if seen.is_empty() {
        "none".into()
    } else {
        seen.join(", ")
    }))
}

fn build_device(
    entry: &ash::Entry,
    instance: &ash::Instance,
    opts: &GpuOptions,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
) -> Result<Arc<Shared>> {
    let physical = pick_physical(instance)?;

    // ---- extensions ----
    let required_exts: [&CStr; 3] = [
        ash::khr::cooperative_matrix::NAME,
        ash::khr::push_descriptor::NAME,
        ash::ext::memory_budget::NAME,
    ];
    // SAFETY: plain query on a valid physical device.
    let available = unsafe { instance.enumerate_device_extension_properties(physical) }
        .vk("vkEnumerateDeviceExtensionProperties")?;
    for ext in required_exts {
        if !available.iter().any(|e| e.extension_name_as_c_str() == Ok(ext)) {
            return Err(Error::Missing(format!(
                "device extension {}",
                ext.to_string_lossy()
            )));
        }
    }

    // ---- features: query support, then enable exactly what we need ----
    let mut s11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut s12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut scm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut sup = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut s11)
        .push_next(&mut s12)
        .push_next(&mut s13)
        .push_next(&mut scm);
    // SAFETY: valid physical device; chain structs live for the call.
    unsafe { instance.get_physical_device_features2(physical, &mut sup) };
    let core = sup.features;
    let checks = [
        ("shaderInt16", core.shader_int16),
        ("storageBuffer16BitAccess", s11.storage_buffer16_bit_access),
        ("shaderFloat16", s12.shader_float16),
        ("shaderInt8", s12.shader_int8),
        ("storageBuffer8BitAccess", s12.storage_buffer8_bit_access),
        ("vulkanMemoryModel", s12.vulkan_memory_model),
        (
            "vulkanMemoryModelDeviceScope",
            s12.vulkan_memory_model_device_scope,
        ),
        ("timelineSemaphore", s12.timeline_semaphore),
        ("subgroupSizeControl", s13.subgroup_size_control),
        ("computeFullSubgroups", s13.compute_full_subgroups),
        ("synchronization2", s13.synchronization2),
        ("maintenance4", s13.maintenance4),
        ("shaderIntegerDotProduct", s13.shader_integer_dot_product),
        ("cooperativeMatrix", scm.cooperative_matrix),
    ];
    let missing: Vec<&str> = checks
        .iter()
        .filter(|(_, v)| *v != vk::TRUE)
        .map(|(n, _)| *n)
        .collect();
    if !missing.is_empty() {
        return Err(Error::Missing(format!("device features {}", missing.join(", "))));
    }

    let mut e11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
    let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(true)
        .shader_int8(true)
        .storage_buffer8_bit_access(true)
        .vulkan_memory_model(true)
        .vulkan_memory_model_device_scope(true)
        .timeline_semaphore(true);
    let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
        .subgroup_size_control(true)
        .compute_full_subgroups(true)
        .synchronization2(true)
        .maintenance4(true)
        .shader_integer_dot_product(true);
    let mut ecm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let mut enabled = vk::PhysicalDeviceFeatures2::default()
        .features(vk::PhysicalDeviceFeatures::default().shader_int16(true))
        .push_next(&mut e11)
        .push_next(&mut e12)
        .push_next(&mut e13)
        .push_next(&mut ecm);

    // ---- queue: prefer a compute-only family ----
    // SAFETY: plain query on a valid physical device.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let compute = |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::COMPUTE);
    let graphics = |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::GRAPHICS);
    let (queue_family, compute_only_queue) = families
        .iter()
        .position(|f| compute(f) && !graphics(f))
        .map(|i| (i, true))
        .or_else(|| families.iter().position(compute).map(|i| (i, false)))
        .ok_or_else(|| Error::Missing("compute queue family".into()))?;
    let timestamp_valid_bits = families[queue_family].timestamp_valid_bits;
    let queue_family = queue_family as u32;

    let priorities = [1.0f32];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&priorities)];
    let ext_ptrs: Vec<*const i8> = required_exts.iter().map(|e| e.as_ptr()).collect();
    let dci = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_info)
        .enabled_extension_names(&ext_ptrs)
        .push_next(&mut enabled);
    // SAFETY: create info, feature chain and arrays are alive for the call; features verified above.
    let device = unsafe { instance.create_device(physical, &dci, None) }.vk("vkCreateDevice")?;

    // ---- properties / caps ----
    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut pm4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut pdrv = vk::PhysicalDeviceDriverProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut p11)
        .push_next(&mut p12)
        .push_next(&mut p13)
        .push_next(&mut pdrv)
        .push_next(&mut pm4);
    // SAFETY: valid physical device; chain structs live for the call.
    unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
    let p = props2.properties;
    let limits = p.limits;

    // Subgroup ops the ported ggml shaders use (GroupNonUniform* capabilities) in compute.
    let need_ops = vk::SubgroupFeatureFlags::BASIC
        | vk::SubgroupFeatureFlags::VOTE
        | vk::SubgroupFeatureFlags::ARITHMETIC
        | vk::SubgroupFeatureFlags::BALLOT
        | vk::SubgroupFeatureFlags::SHUFFLE
        | vk::SubgroupFeatureFlags::CLUSTERED;
    // Every shipped module carries FP16 RoundingModeRTE + DenormPreserve (qx_spirv::patch, as
    // the fork's ggml_vk_create_pipeline_func does on devices that support them).
    if p12.shader_rounding_mode_rte_float16 != vk::TRUE || p12.shader_denorm_preserve_float16 != vk::TRUE {
        // SAFETY: device was just created and has no children.
        unsafe { device.destroy_device(None) };
        return Err(Error::Missing(
            "shaderRoundingModeRTEFloat16 + shaderDenormPreserveFloat16 (FP16 float controls)".into(),
        ));
    }
    if !p11
        .subgroup_supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        || !p11.subgroup_supported_operations.contains(need_ops)
    {
        // SAFETY: device was just created and has no children.
        unsafe { device.destroy_device(None) };
        return Err(Error::Missing(format!(
            "compute subgroup ops {:?} (have {:?})",
            need_ops, p11.subgroup_supported_operations
        )));
    }

    let cm_loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: extension verified present; valid physical device.
    let cm_props = unsafe { cm_loader.get_physical_device_cooperative_matrix_properties(physical) };
    let coop_matrix = match cm_props {
        Ok(v) => v
            .iter()
            .map(|c| CoopMatrixShape {
                m: c.m_size,
                n: c.n_size,
                k: c.k_size,
                a: component_type(c.a_type),
                b: component_type(c.b_type),
                c: component_type(c.c_type),
                result: component_type(c.result_type),
                scope: format!("{:?}", c.scope),
            })
            .collect(),
        Err(result) => {
            // SAFETY: device was just created and has no children.
            unsafe { device.destroy_device(None) };
            return Err(Error::Vk {
                call: "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
                result,
            });
        }
    };

    // SAFETY: plain query on a valid physical device.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let vram_heap = memory.memory_heaps[..memory.memory_heap_count as usize]
        .iter()
        .enumerate()
        .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|(_, h)| h.size)
        .map(|(i, _)| i as u32)
        .unwrap_or(0);

    let caps = Caps {
        device_name: c_str_lossy(p.device_name_as_c_str()),
        vendor_id: p.vendor_id,
        device_id: p.device_id,
        api_version: (
            vk::api_version_major(p.api_version),
            vk::api_version_minor(p.api_version),
            vk::api_version_patch(p.api_version),
        ),
        driver_name: c_str_lossy(pdrv.driver_name_as_c_str()),
        driver_info: c_str_lossy(pdrv.driver_info_as_c_str()),
        subgroup_size: p11.subgroup_size,
        min_subgroup_size: p13.min_subgroup_size,
        max_subgroup_size: p13.max_subgroup_size,
        max_shared_memory_bytes: limits.max_compute_shared_memory_size,
        max_workgroup_invocations: limits.max_compute_work_group_invocations,
        max_workgroup_size: limits.max_compute_work_group_size,
        max_workgroup_count: limits.max_compute_work_group_count,
        max_push_constants_bytes: limits.max_push_constants_size,
        max_storage_buffer_range: limits.max_storage_buffer_range,
        max_buffer_size: pm4.max_buffer_size,
        min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,
        timestamp_period_ns: limits.timestamp_period,
        timestamp_valid_bits,
        queue_family,
        compute_only_queue,
        coop_matrix,
    };

    let push_descriptor = ash::khr::push_descriptor::Device::new(instance, &device);
    Ok(Arc::new(Shared {
        entry: entry.clone(),
        instance: instance.clone(),
        device,
        physical,
        push_descriptor,
        debug,
        memory,
        vram_heap,
        vram_margin: opts.vram_margin_mib << 20,
        others_baseline: std::sync::OnceLock::new(),
        caps,
    }))
}
