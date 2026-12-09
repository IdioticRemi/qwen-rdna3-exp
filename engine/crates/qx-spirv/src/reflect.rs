//! Reflection for the compute-kernel interface used by the engine.

use std::collections::{BTreeMap, HashMap};

use crate::{BindingKind, ScalarType};

#[derive(Debug, PartialEq, Eq)]
pub struct Reflection {
    pub entry_point: String,
    pub local_size: [u32; 3],
    pub local_size_spec_ids: [Option<u32>; 3],
    pub bindings: Vec<Binding>,
    pub push_constant_size: u32,
    pub push_members: Vec<PushMember>,
    /// Sorted by ID. Before normalization glslang can emit multiple declarations for one ID.
    pub spec_constants: Vec<SpecConstant>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
    pub kind: BindingKind,
    pub name: String,
    pub readonly: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct PushMember {
    pub name: String,
    pub offset: u32,
    pub ty: PushType,
    pub size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushScalar {
    U8,
    I8,
    U16,
    I16,
    F16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl PushScalar {
    pub const fn size(self) -> u32 {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

/// A scalar has one lane and a vector has two to four lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PushElement {
    pub scalar: PushScalar,
    pub lanes: u32,
}

impl PushElement {
    pub const fn size(self) -> u32 {
        self.scalar.size() * self.lanes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushType {
    Value(PushElement),
    Array {
        element: PushElement,
        length: u32,
        stride: u32,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub struct SpecConstant {
    pub id: u32,
    pub name: String,
    pub ty: ScalarType,
    pub default_bits: u32,
}

// SPIR-V core grammar. This parser reads only instructions that describe the interface.
mod op {
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const SPEC_CONSTANT_TRUE: u16 = 48;
    pub const SPEC_CONSTANT_FALSE: u16 = 49;
    pub const SPEC_CONSTANT: u16 = 50;
    pub const SPEC_CONSTANT_COMPOSITE: u16 = 51;
    pub const VARIABLE: u16 = 59;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const EXECUTION_MODE_ID: u16 = 331;
}

const MAGIC: u32 = 0x0723_0203;
const GL_COMPUTE: u32 = 5;
const LOCAL_SIZE: u32 = 17;
const LOCAL_SIZE_ID: u32 = 38;
const WORKGROUP_SIZE: u32 = 25;
const UNIFORM: u32 = 2;
const PUSH_CONSTANT: u32 = 9;
const STORAGE_BUFFER: u32 = 12;

struct Instruction<'a> {
    offset: usize,
    opcode: u16,
    operands: &'a [u32],
}

fn instructions(words: &[u32]) -> Result<impl Iterator<Item = Result<Instruction<'_>, String>>, String> {
    if words.len() < 5 || words[0] != MAGIC {
        return Err("invalid SPIR-V header".into());
    }
    let mut offset = 5;
    Ok(std::iter::from_fn(move || {
        let header = *words.get(offset)?;
        let count = (header >> 16) as usize;
        if count == 0 || count > words.len() - offset {
            let error = format!("invalid SPIR-V instruction word count {count} at word {offset}");
            offset = words.len();
            return Some(Err(error));
        }
        let start = offset;
        offset += count;
        let [lo, hi, ..] = header.to_le_bytes();
        Some(Ok(Instruction {
            offset: start,
            opcode: u16::from_le_bytes([lo, hi]),
            operands: &words[start + 1..offset],
        }))
    }))
}

fn literal_string(words: &[u32]) -> Result<String, String> {
    let bytes: Vec<_> = words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .take_while(|byte| *byte != 0)
        .collect();
    if bytes.len() == words.len() * 4 {
        return Err("unterminated SPIR-V string".into());
    }
    String::from_utf8(bytes).map_err(|error| format!("invalid SPIR-V string: {error}"))
}

#[derive(Default)]
struct Decorations {
    spec_id: Option<u32>,
    block: bool,
    buffer_block: bool,
    array_stride: Option<u32>,
    workgroup_size: bool,
    non_writable: bool,
    binding: Option<u32>,
    set: Option<u32>,
    offset: Option<u32>,
}

impl Decorations {
    fn apply(&mut self, decoration: u32, args: &[u32]) -> Result<(), String> {
        let value = || {
            args.first()
                .copied()
                .ok_or_else(|| format!("missing operand for decoration {decoration}"))
        };
        match decoration {
            1 => self.spec_id = Some(value()?),
            2 => self.block = true,
            3 => self.buffer_block = true,
            6 => self.array_stride = Some(value()?),
            11 => self.workgroup_size = value()? == WORKGROUP_SIZE,
            24 => self.non_writable = true,
            33 => self.binding = Some(value()?),
            34 => self.set = Some(value()?),
            35 => self.offset = Some(value()?),
            _ => {}
        }
        Ok(())
    }
}

enum Type<'a> {
    Bool,
    Int { width: u32, signed: bool },
    Float(u32),
    Vector(u32, u32),
    Array(u32, u32),
    Struct(&'a [u32]),
    Pointer(u32, u32),
}

struct Constant<'a> {
    ty: u32,
    value: ConstantValue<'a>,
}

enum ConstantValue<'a> {
    Literal(&'a [u32]),
    Bool(bool),
    Composite(&'a [u32]),
}

#[derive(Default)]
struct Module<'a> {
    entry: Option<(u32, String)>,
    local_sizes: HashMap<u32, (bool, [u32; 3])>,
    names: HashMap<u32, String>,
    member_names: HashMap<(u32, u32), String>,
    decorations: BTreeMap<u32, Decorations>,
    member_decorations: HashMap<(u32, u32), Decorations>,
    types: HashMap<u32, Type<'a>>,
    constants: HashMap<u32, Constant<'a>>,
    variables: Vec<(u32, u32, u32)>,
}

impl<'a> Module<'a> {
    fn parse(words: &'a [u32]) -> Result<Self, String> {
        let mut module = Self::default();
        for instruction in instructions(words)? {
            let Instruction {
                opcode,
                operands,
                offset,
            } = instruction?;
            match (opcode, operands) {
                (op::NAME, [id, name @ ..]) => {
                    module.names.insert(*id, literal_string(name)?);
                }
                (op::MEMBER_NAME, [id, member, name @ ..]) => {
                    module.member_names.insert((*id, *member), literal_string(name)?);
                }
                (op::ENTRY_POINT, [GL_COMPUTE, id, name @ ..]) => {
                    if module.entry.replace((*id, literal_string(name)?)).is_some() {
                        return Err("expected exactly one GLCompute entry point".into());
                    }
                }
                (op::EXECUTION_MODE, [id, LOCAL_SIZE, x, y, z])
                | (op::EXECUTION_MODE_ID, [id, LOCAL_SIZE_ID, x, y, z]) => {
                    module
                        .local_sizes
                        .insert(*id, (opcode == op::EXECUTION_MODE_ID, [*x, *y, *z]));
                }
                (op::DECORATE, [id, decoration, args @ ..]) => {
                    module
                        .decorations
                        .entry(*id)
                        .or_default()
                        .apply(*decoration, args)?;
                }
                (op::MEMBER_DECORATE, [id, member, decoration, args @ ..]) => {
                    module
                        .member_decorations
                        .entry((*id, *member))
                        .or_default()
                        .apply(*decoration, args)?;
                }
                (op::TYPE_BOOL, [id]) => {
                    module.types.insert(*id, Type::Bool);
                }
                (op::TYPE_INT, [id, width, signed]) => {
                    module.types.insert(
                        *id,
                        Type::Int {
                            width: *width,
                            signed: *signed != 0,
                        },
                    );
                }
                (op::TYPE_FLOAT, [id, width]) | (op::TYPE_FLOAT, [id, width, _]) => {
                    module.types.insert(*id, Type::Float(*width));
                }
                (op::TYPE_VECTOR, [id, element, lanes]) => {
                    module.types.insert(*id, Type::Vector(*element, *lanes));
                }
                (op::TYPE_ARRAY, [id, element, length]) => {
                    module.types.insert(*id, Type::Array(*element, *length));
                }
                (op::TYPE_STRUCT, [id, members @ ..]) => {
                    module.types.insert(*id, Type::Struct(members));
                }
                (op::TYPE_POINTER, [id, storage, ty]) => {
                    module.types.insert(*id, Type::Pointer(*storage, *ty));
                }
                (op::CONSTANT | op::SPEC_CONSTANT, [ty, id, bits @ ..]) => {
                    module.constants.insert(
                        *id,
                        Constant {
                            ty: *ty,
                            value: ConstantValue::Literal(bits),
                        },
                    );
                }
                (op::SPEC_CONSTANT_TRUE | op::SPEC_CONSTANT_FALSE, [ty, id]) => {
                    let value = ConstantValue::Bool(opcode == op::SPEC_CONSTANT_TRUE);
                    module.constants.insert(*id, Constant { ty: *ty, value });
                }
                (op::CONSTANT_COMPOSITE | op::SPEC_CONSTANT_COMPOSITE, [ty, id, parts @ ..]) => {
                    module.constants.insert(
                        *id,
                        Constant {
                            ty: *ty,
                            value: ConstantValue::Composite(parts),
                        },
                    );
                }
                (op::VARIABLE, [ty, id, storage, ..]) => {
                    module.variables.push((*id, *ty, *storage));
                }
                (op::NAME | op::MEMBER_NAME | op::DECORATE | op::MEMBER_DECORATE, _) => {
                    return Err(format!(
                        "invalid operands for SPIR-V opcode {opcode} at word {offset}"
                    ));
                }
                _ => {}
            }
        }
        Ok(module)
    }

    fn name(&self, id: u32) -> &str {
        self.names.get(&id).map_or("", String::as_str)
    }

    fn spec_id(&self, id: u32) -> Option<u32> {
        self.decorations.get(&id)?.spec_id
    }

    fn literal_u32(&self, id: u32) -> Result<u32, String> {
        if let Some(Constant {
            ty,
            value: ConstantValue::Literal([value]),
        }) = self.constants.get(&id)
            && matches!(self.types.get(ty), Some(Type::Int { width: 32, .. }))
        {
            return Ok(*value);
        }
        Err(format!("expected a 32-bit integer constant at SPIR-V id %{id}"))
    }

    fn local_size(&self, entry: u32) -> Result<([u32; 3], [Option<u32>; 3]), String> {
        // The BuiltIn takes precedence over either execution mode in Vulkan.
        let builtin = self.decorations.iter().find(|(_, deco)| deco.workgroup_size);
        let (is_ids, values) = if let Some((&id, _)) = builtin {
            let Some(Constant {
                value: ConstantValue::Composite([x, y, z]),
                ..
            }) = self.constants.get(&id)
            else {
                return Err("expected a three-component BuiltIn WorkgroupSize constant".into());
            };
            (true, [*x, *y, *z])
        } else {
            *self
                .local_sizes
                .get(&entry)
                .ok_or("missing LocalSize or LocalSizeId execution mode")?
        };
        if !is_ids {
            return Ok((values, [None; 3]));
        }
        let [x, y, z] = values;
        Ok((
            [self.literal_u32(x)?, self.literal_u32(y)?, self.literal_u32(z)?],
            values.map(|id| self.spec_id(id)),
        ))
    }

    fn buffer_struct(&self, pointer: u32, storage: u32) -> Result<(u32, &[u32]), String> {
        if let Some(Type::Pointer(class, ty)) = self.types.get(&pointer)
            && *class == storage
            && let Some(Type::Struct(members)) = self.types.get(ty)
        {
            return Ok((*ty, members));
        }
        Err(format!(
            "expected a pointer to a buffer block struct at SPIR-V id %{pointer}"
        ))
    }

    fn bindings(&self) -> Result<Vec<Binding>, String> {
        let mut bindings = BTreeMap::new();
        for &(id, pointer, storage) in &self.variables {
            let decorations = self.decorations.get(&id);
            let Some((set, binding)) = decorations.and_then(|deco| deco.set.zip(deco.binding)) else {
                if matches!(storage, STORAGE_BUFFER | UNIFORM)
                    || decorations.is_some_and(|deco| deco.set.is_some() || deco.binding.is_some())
                {
                    return Err(format!("descriptor %{id} is missing DescriptorSet or Binding"));
                }
                continue;
            };
            let (ty, members) = self
                .buffer_struct(pointer, storage)
                .map_err(|error| format!("descriptor set {set} binding {binding}: {error}"))?;
            let type_deco = self.decorations.get(&ty);
            let kind = match storage {
                STORAGE_BUFFER => BindingKind::StorageBuffer,
                UNIFORM if type_deco.is_some_and(|deco| deco.buffer_block) => BindingKind::StorageBuffer,
                UNIFORM if type_deco.is_some_and(|deco| deco.block) => BindingKind::UniformBuffer,
                _ => {
                    return Err(format!(
                        "unsupported descriptor storage class {storage} at set {set} binding {binding}"
                    ));
                }
            };
            let readonly = !members.is_empty()
                && (0..members.len()).all(|index| {
                    let index = u32::try_from(index).expect("SPIR-V member count fits in u32");
                    self.member_decorations
                        .get(&(ty, index))
                        .is_some_and(|deco| deco.non_writable)
                });
            let instance = self.name(id);
            let name = if instance.is_empty() {
                self.name(ty)
            } else {
                instance
            }
            .to_owned();
            // ggml shaders alias one binding with several typed views (scalar / vec4 / packed).
            // They are one descriptor: coalesce when the kind agrees; readonly only if all are.
            match bindings.entry((set, binding)) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(Binding {
                        set,
                        binding,
                        kind,
                        name,
                        readonly,
                    });
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    let prev = slot.get_mut();
                    if prev.kind != kind {
                        return Err(format!(
                            "aliased descriptor at set {set} binding {binding} mixes {:?} and {kind:?}",
                            prev.kind
                        ));
                    }
                    prev.readonly &= readonly;
                }
            }
        }
        Ok(bindings.into_values().collect())
    }

    fn push_element(&self, id: u32) -> Result<PushElement, String> {
        let (id, lanes) = match self.types.get(&id) {
            Some(Type::Vector(element, lanes @ 2..=4)) => (*element, *lanes),
            _ => (id, 1),
        };
        use PushScalar::*;
        let scalar = match self.types.get(&id) {
            Some(Type::Int {
                width: 8,
                signed: false,
            }) => U8,
            Some(Type::Int {
                width: 8,
                signed: true,
            }) => I8,
            Some(Type::Int {
                width: 16,
                signed: false,
            }) => U16,
            Some(Type::Int {
                width: 16,
                signed: true,
            }) => I16,
            Some(Type::Int {
                width: 32,
                signed: false,
            }) => U32,
            Some(Type::Int {
                width: 32,
                signed: true,
            }) => I32,
            Some(Type::Int {
                width: 64,
                signed: false,
            }) => U64,
            Some(Type::Int {
                width: 64,
                signed: true,
            }) => I64,
            Some(Type::Float(16)) => F16,
            Some(Type::Float(32)) => F32,
            Some(Type::Float(64)) => F64,
            _ => {
                return Err(format!(
                    "unsupported push-constant type %{id}; expected a numeric scalar, vector, or fixed array of either"
                ));
            }
        };
        Ok(PushElement { scalar, lanes })
    }

    fn push_type(&self, id: u32) -> Result<(PushType, u32, u32), String> {
        if let Some(Type::Array(element_ty, length_id)) = self.types.get(&id) {
            // A contiguous multi-dimensional array (`uint nb[N][4]`, outer stride = inner size)
            // has exactly the layout of a flat 1-D array of N * inner elements.
            if let Some(Type::Array(..)) = self.types.get(element_ty) {
                if self.spec_id(*length_id).is_some() {
                    return Err("unsupported push-constant array with specialized length".into());
                }
                let outer = self.literal_u32(*length_id)?;
                let outer_stride = self
                    .decorations
                    .get(&id)
                    .and_then(|deco| deco.array_stride)
                    .ok_or("missing ArrayStride")?;
                let (inner, inner_size, alignment) = self.push_type(*element_ty)?;
                let PushType::Array {
                    element,
                    length,
                    stride,
                } = inner
                else {
                    return Err("unexpected nested push-constant array".into());
                };
                if outer_stride != inner_size || stride != element.size() {
                    return Err(format!(
                        "non-contiguous nested push-constant array (outer stride {outer_stride}, inner size {inner_size})"
                    ));
                }
                let length = outer
                    .checked_mul(length)
                    .ok_or("push-constant array length overflows")?;
                let size = length
                    .checked_mul(stride)
                    .ok_or("push-constant array size overflows")?;
                return Ok((
                    PushType::Array {
                        element,
                        length,
                        stride,
                    },
                    size,
                    alignment,
                ));
            }
            let element = self.push_element(*element_ty)?;
            if self.spec_id(*length_id).is_some() {
                return Err("unsupported push-constant array with specialized length".into());
            }
            let length = self.literal_u32(*length_id)?;
            let stride = self
                .decorations
                .get(&id)
                .and_then(|deco| deco.array_stride)
                .ok_or("missing ArrayStride")?;
            let alignment = element.scalar.size();
            if length == 0 || stride < element.size() || stride % alignment != 0 {
                return Err(format!(
                    "invalid push-constant array length {length} or stride {stride}"
                ));
            }
            let size = length
                .checked_mul(stride)
                .ok_or("push-constant array size overflows u32")?;
            return Ok((
                PushType::Array {
                    element,
                    length,
                    stride,
                },
                size,
                alignment,
            ));
        }
        let element = self.push_element(id)?;
        Ok((PushType::Value(element), element.size(), element.scalar.size()))
    }

    /// Flatten a (possibly nested) push-constant struct. A member `pc` of struct type with fields
    /// `a`, `b` becomes `pc_a`, `pc_b` at absolute offsets, so the Rust mirror stays a flat
    /// `#[repr(C)]` struct with exactly the GPU layout.
    #[allow(clippy::too_many_arguments)]
    fn flatten_push_struct(
        &self,
        ty: u32,
        members: &[u32],
        base: u32,
        prefix: &str,
        out: &mut Vec<PushMember>,
        block_alignment: &mut u32,
        depth: u32,
    ) -> Result<(), String> {
        if depth > 4 {
            return Err("push-constant structs nested deeper than 4 levels".into());
        }
        for (index, &member_ty) in members.iter().enumerate() {
            let index = u32::try_from(index).expect("SPIR-V member count fits in u32");
            let key = (ty, index);
            let local = self.member_names.get(&key).cloned().unwrap_or_default();
            let name = if prefix.is_empty() {
                local
            } else {
                format!("{prefix}_{local}")
            };
            let offset = self
                .member_decorations
                .get(&key)
                .and_then(|deco| deco.offset)
                .ok_or_else(|| format!("push-constant member {index} ({name:?}) is missing Offset"))?;
            let offset = base
                .checked_add(offset)
                .ok_or("push-constant offset overflows u32")?;
            if let Some(Type::Struct(inner)) = self.types.get(&member_ty) {
                self.flatten_push_struct(member_ty, inner, offset, &name, out, block_alignment, depth + 1)?;
                continue;
            }
            let (ty, size, alignment) = self
                .push_type(member_ty)
                .map_err(|error| format!("push-constant member {index} ({name:?}): {error}"))?;
            *block_alignment = (*block_alignment).max(alignment);
            out.push(PushMember {
                name,
                offset,
                ty,
                size,
            });
        }
        Ok(())
    }

    fn push_constants(&self) -> Result<(u32, Vec<PushMember>), String> {
        let mut push = self
            .variables
            .iter()
            .filter(|(_, _, storage)| *storage == PUSH_CONSTANT);
        let Some(&(_, pointer, storage)) = push.next() else {
            return Ok((0, Vec::new()));
        };
        if push.next().is_some() {
            return Err("multiple push-constant blocks".into());
        }
        let (ty, members) = self.buffer_struct(pointer, storage)?;
        // Push ranges are word granular. The Rust mirror also needs its natural scalar alignment.
        let mut block_alignment = 4;
        let mut reflected = Vec::new();
        self.flatten_push_struct(ty, members, 0, "", &mut reflected, &mut block_alignment, 0)?;
        reflected.sort_by_key(|member| member.offset);
        let mut end = 0;
        for member in &reflected {
            if member.offset < end {
                return Err(format!(
                    "overlapping push-constant member {:?} at offset {}",
                    member.name, member.offset
                ));
            }
            end = member
                .offset
                .checked_add(member.size)
                .ok_or("push-constant member end overflows u32")?;
        }
        let size = end
            .checked_next_multiple_of(block_alignment)
            .ok_or("push-constant block size overflows u32")?;
        Ok((size, reflected))
    }

    fn specialization(&self) -> Result<Vec<SpecConstant>, String> {
        let mut spec = Vec::new();
        for (&result, deco) in &self.decorations {
            let Some(id) = deco.spec_id else { continue };
            let error =
                || format!("SpecId {id} (%{result}) must be a bool, u32, i32, or f32 scalar constant");
            let constant = self.constants.get(&result).ok_or_else(error)?;
            let (ty, default_bits) = match (&constant.value, self.types.get(&constant.ty)) {
                (ConstantValue::Bool(value), Some(Type::Bool)) => (ScalarType::Bool, u32::from(*value)),
                (ConstantValue::Literal([bits]), Some(Type::Int { width: 32, signed })) => {
                    (if *signed { ScalarType::I32 } else { ScalarType::U32 }, *bits)
                }
                (ConstantValue::Literal([bits]), Some(Type::Float(32))) => (ScalarType::F32, *bits),
                _ => return Err(error()),
            };
            spec.push(SpecConstant {
                id,
                name: self.name(result).into(),
                ty,
                default_bits,
            });
        }
        spec.sort_by_key(|constant| constant.id);
        Ok(spec)
    }
}

/// Read a little-endian SPIR-V file into native words.
pub fn read_words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let (words, tail) = bytes.as_chunks();
    if !tail.is_empty() {
        return Err("SPIR-V byte length is not a multiple of four".into());
    }
    Ok(words.iter().copied().map(u32::from_le_bytes).collect())
}

/// Read the entry point, workgroup size, bindings, push layout, and spec constants.
pub fn reflect(words: &[u32]) -> Result<Reflection, String> {
    let module = Module::parse(words)?;
    let (entry, entry_point) = module.entry.as_ref().ok_or("missing GLCompute entry point")?;
    let (local_size, local_size_spec_ids) = module.local_size(*entry)?;
    let (push_constant_size, push_members) = module.push_constants()?;
    Ok(Reflection {
        entry_point: entry_point.clone(),
        local_size,
        local_size_spec_ids,
        bindings: module.bindings()?,
        push_constant_size,
        push_members,
        spec_constants: module.specialization()?,
    })
}

/// Keep glslang's workgroup-size defaults in sync with explicit GLSL spec declarations.
///
/// With `local_size_x_id = N` and `constant_id = N`, glslang emits separate constants
/// for the dimension and the named declaration. When the declared value differs from
/// glslang's implicit default of 1, the shader's workgroup must use the declared value
/// even if optimization removes the named declaration. Rewrite only these implicit
/// workgroup defaults, before validation and structural comparison.
pub fn normalize_workgroup_defaults(named: &mut [u32], optimized: &mut [u32]) -> Result<(), String> {
    let reflection = reflect(named)?;
    let mut defaults = BTreeMap::new();
    for spec in reflection
        .spec_constants
        .iter()
        .filter(|spec| !spec.name.is_empty())
    {
        let int32 = |ty: ScalarType| matches!(ty, ScalarType::U32 | ScalarType::I32);
        if !reflection.local_size_spec_ids.contains(&Some(spec.id)) || !int32(spec.ty) {
            continue;
        }
        let aliases: Vec<_> = reflection
            .spec_constants
            .iter()
            .filter(|alias| alias.id == spec.id)
            .collect();
        if aliases
            .iter()
            .all(|alias| alias.default_bits == spec.default_bits)
        {
            continue;
        }
        if spec.default_bits == 0
            || (spec.ty == ScalarType::I32 && spec.default_bits.cast_signed() < 0)
            || aliases.iter().any(|alias| {
                !int32(alias.ty)
                    || (alias.default_bits != spec.default_bits
                        && (!alias.name.is_empty() || alias.default_bits != 1))
                    || (!alias.name.is_empty() && alias.name != spec.name)
            })
        {
            return Err(format!(
                "conflicting defaults or types for workgroup SpecId {}",
                spec.id
            ));
        }
        defaults.insert(spec.id, spec.default_bits);
    }

    if defaults.is_empty() {
        return Ok(());
    }
    let shipped = reflect(optimized)?;
    if reflection.local_size != shipped.local_size
        || reflection.local_size_spec_ids != shipped.local_size_spec_ids
    {
        return Err(format!(
            "optimizer changed the workgroup size before normalization: {:?}/{:?} -> {:?}/{:?}",
            reflection.local_size,
            reflection.local_size_spec_ids,
            shipped.local_size,
            shipped.local_size_spec_ids
        ));
    }
    for words in [named, optimized] {
        let module = Module::parse(words)?;
        let mut patches = Vec::new();
        for instruction in instructions(words)? {
            let Instruction {
                opcode,
                operands,
                offset,
            } = instruction?;
            if let (op::SPEC_CONSTANT, [ty, result, 1]) = (opcode, operands)
                && matches!(
                    module.types.get(ty),
                    Some(Type::Int {
                        width: 32,
                        signed: false
                    })
                )
                && let Some(value) = module.spec_id(*result).and_then(|id| defaults.get(&id))
            {
                patches.push((offset + 3, *value));
            }
        }
        for (offset, value) in patches {
            words[offset] = value;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
