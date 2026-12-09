//! SPIR-V reflection and the static kernel metadata contract shared by
//! `qx-kernels` (generated at build time) and `qx-vk` (consumed at pipeline creation).
//!
//! The `*Meta` types below are the **frozen contract**: `qx-kernels`' build script emits one
//! `KernelMeta` per compiled kernel, and `qx-vk` builds pipelines from nothing but a `KernelMeta`.
//! Change them only together with both consumers.

pub mod patch;
pub mod reflect;
#[doc(hidden)]
pub mod tools;

/// Everything the runtime needs to build a compute pipeline for one compiled kernel variant.
#[derive(Debug, Clone, Copy)]
pub struct KernelMeta {
    /// Unique kernel name from the manifest (snake_case, valid Rust identifier).
    pub name: &'static str,
    /// Validated SPIR-V words.
    pub spirv: &'static [u32],
    /// Entry point name (always `"main"` for GLSL).
    pub entry_point: &'static str,
    /// `local_size_{x,y,z}` literal values (defaults when overridden by spec constants).
    pub local_size: [u32; 3],
    /// Spec-constant id that overrides each workgroup dimension (`local_size_x_id = N`), if any.
    pub local_size_spec_ids: [Option<u32>; 3],
    /// Descriptor bindings, sorted by `(set, binding)`.
    pub bindings: &'static [BindingMeta],
    /// Size in bytes of the push-constant block (0 if the shader has none).
    pub push_constant_size: u32,
    /// Specialization constants, sorted by `id`.
    pub spec_constants: &'static [SpecConstMeta],
}

/// One descriptor binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindingMeta {
    pub set: u32,
    pub binding: u32,
    pub kind: BindingKind,
    /// Instance name of the block variable (or the block type name if the instance is unnamed).
    pub name: &'static str,
    /// `true` if every member is decorated `NonWritable` (GLSL `readonly`).
    pub readonly: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    StorageBuffer,
    UniformBuffer,
}

/// One specialization constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecConstMeta {
    pub id: u32,
    pub name: &'static str,
    pub ty: ScalarType,
    /// Default value as raw 32-bit pattern (bool: 0/1).
    pub default_bits: u32,
}

/// Scalar types allowed in specialization constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarType {
    Bool,
    U32,
    I32,
    F32,
}

impl KernelMeta {
    /// Number of descriptor bindings in set 0 (the engine only uses set 0).
    pub fn binding_count(&self) -> usize {
        self.bindings.iter().filter(|b| b.set == 0).count()
    }
}
