use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};

use qx_spirv::ScalarType;
use qx_spirv::reflect::{PushElement, PushScalar, PushType, Reflection, SpecConstant, reflect};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    kernel: Vec<Kernel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Kernel {
    name: String,
    src: PathBuf,
    #[serde(default)]
    defines: BTreeMap<String, String>,
    /// Ship the unoptimized SPIR-V (the fork compiles some shaders without `-O` to avoid driver
    /// issues, e.g. RoPE and CM1 flash attention).
    #[serde(default)]
    no_opt: bool,
    /// glslc / spirv-val target environment: `vulkan1.2` or `vulkan1.3` (default).
    #[serde(default = "default_target_env")]
    target_env: String,
}

fn default_target_env() -> String {
    "vulkan1.3".into()
}

fn main() -> ExitCode {
    match build() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn build() -> Result<(), String> {
    for var in ["QX_GLSLC", "QX_SPIRV_VAL", "VULKAN_SDK"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=kernels.toml");
    println!("cargo:rerun-if-changed=manifests");
    println!("cargo:rerun-if-changed=shaders");

    let crate_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let shaders = crate_dir.join("shaders");
    // `kernels.toml` plus every `manifests/*.toml` (sorted), so parallel workstreams each own a
    // manifest file. Kernel names must be unique across all of them.
    let mut manifest_paths = vec![crate_dir.join("kernels.toml")];
    if let Ok(dir) = fs::read_dir(crate_dir.join("manifests")) {
        let mut extra: Vec<PathBuf> = dir
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "toml"))
            .collect();
        extra.sort();
        manifest_paths.extend(extra);
    }
    let mut manifest = Manifest { kernel: Vec::new() };
    for path in &manifest_paths {
        let part: Manifest =
            toml::from_slice(&read(path)?).map_err(|error| format!("{}: {error}", path.display()))?;
        manifest.kernel.extend(part.kernel);
    }
    let glslc = qx_spirv::tools::find("QX_GLSLC", "glslc", &crate_dir)?;
    let spirv_val = qx_spirv::tools::find("QX_SPIRV_VAL", "spirv-val", &crate_dir)?;

    let spv_dir = out.join("spv");
    fs::create_dir_all(&spv_dir).map_err(|error| format!("create {}: {error}", spv_dir.display()))?;
    let mut generated = String::new();
    let mut names = HashSet::new();
    let mut modules = Vec::new();
    for kernel in &manifest.kernel {
        let mut generate = || {
            let module = rust_ident(&kernel.name)?;
            if !kernel.name.bytes().all(|byte| !byte.is_ascii_uppercase()) {
                return Err("kernel module name must be snake_case".into());
            }
            if !names.insert(&kernel.name) {
                return Err("duplicate kernel name".into());
            }
            if kernel.src.as_os_str().is_empty()
                || !kernel
                    .src
                    .components()
                    .all(|part| matches!(part, Component::Normal(_)))
            {
                return Err("src must be a relative path under shaders/".into());
            }
            let spv = spv_dir.join(format!("{}.spv", kernel.name));
            let reflected = compile(kernel, &glslc, &spirv_val, &shaders, &out, &spv)?;
            generate_module(&mut generated, &module, &kernel.name, &spv, reflected)?;
            modules.push(module);
            Ok(())
        };
        generate().map_err(|error: String| format!("kernel {}: {error}", kernel.name))?;
    }
    writeln!(generated, "pub const ALL: &[&qx_spirv::KernelMeta] = &[").unwrap();
    for module in modules {
        writeln!(generated, "    &{module}::META,").unwrap();
    }
    writeln!(generated, "];").unwrap();
    write(&out.join("kernels.rs"), generated.as_bytes())
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))
}

fn write(path: &Path, contents: &[u8]) -> Result<(), String> {
    fs::write(path, contents).map_err(|error| format!("write {}: {error}", path.display()))
}

fn run(command: &mut Command, name: &str) -> Result<(), String> {
    let output = command
        .output()
        .map_err(|error| format!("could not run {name}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{name} failed ({}):\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

fn compile(
    kernel: &Kernel,
    glslc: &Path,
    spirv_val: &Path,
    shaders: &Path,
    out: &Path,
    spv: &Path,
) -> Result<Reflection, String> {
    let named_path = out.join("named.spv");
    let optimized_path = out.join("optimized.spv");
    if !matches!(kernel.target_env.as_str(), "vulkan1.2" | "vulkan1.3") {
        return Err(format!(
            "target_env must be vulkan1.2 or vulkan1.3, got {:?}",
            kernel.target_env
        ));
    }
    let compile = |path: &Path, optimize: bool| {
        let mut command = Command::new(glslc);
        command
            .arg(format!("--target-env={}", kernel.target_env))
            .args(["-fshader-stage=compute", "-I"])
            .arg(shaders.join("include"));
        for (name, value) in &kernel.defines {
            command.arg(format!("-D{name}={value}"));
        }
        if optimize {
            command.arg("-O");
        }
        run(
            command.arg("-o").arg(path).arg(shaders.join(&kernel.src)),
            "glslc",
        )
    };
    compile(&named_path, false)?;
    compile(&optimized_path, !kernel.no_opt)?;
    let mut named = qx_spirv::reflect::read_words(&read(&named_path)?)?;
    let mut optimized = qx_spirv::reflect::read_words(&read(&optimized_path)?)?;
    qx_spirv::reflect::normalize_workgroup_defaults(&mut named, &mut optimized)?;
    // What the fork hands the driver: ggml_vk_create_pipeline_func adds FP16 RTE + DenormPreserve.
    qx_spirv::patch::add_fp16_float_controls(&mut optimized)?;

    let shipped: Vec<_> = optimized.iter().flat_map(|word| word.to_le_bytes()).collect();
    write(&optimized_path, &shipped)?;
    run(
        Command::new(spirv_val)
            .args(["--target-env", kernel.target_env.as_str()])
            .arg(&optimized_path),
        "spirv-val",
    )?;

    let mut named = reflect(&named).map_err(|error| format!("reflect unoptimized SPIR-V: {error}"))?;
    let mut optimized = reflect(&optimized).map_err(|error| format!("reflect optimized SPIR-V: {error}"))?;
    merge_spec_constants(&mut named)?;
    merge_spec_constants(&mut optimized)?;
    check_optimized(&named, &optimized)?;
    write(spv, &shipped)?;
    Ok(named)
}

fn merge_spec_constants(reflection: &mut Reflection) -> Result<(), String> {
    let mut merged: BTreeMap<u32, SpecConstant> = BTreeMap::new();
    for spec in reflection.spec_constants.drain(..) {
        use std::collections::btree_map::Entry;
        match merged.entry(spec.id) {
            Entry::Vacant(slot) => {
                slot.insert(spec);
            }
            Entry::Occupied(mut slot) => {
                let prev = slot.get_mut();
                // An `int` spec constant may alias the uint workgroup-size constant of the same
                // id (e.g. topk_radix_select BLOCK_SIZE); keep the named declaration's type.
                let int_alias = matches!(
                    (prev.ty, spec.ty),
                    (ScalarType::I32, ScalarType::U32) | (ScalarType::U32, ScalarType::I32)
                );
                if int_alias && prev.name.is_empty() && !spec.name.is_empty() {
                    prev.ty = spec.ty;
                }
                if (prev.ty != spec.ty && !int_alias)
                    || prev.default_bits != spec.default_bits
                    || (!prev.name.is_empty() && !spec.name.is_empty() && prev.name != spec.name)
                {
                    return Err(format!(
                        "conflicting declarations for SpecId {}: {prev:?} and {spec:?}",
                        spec.id
                    ));
                }
                if prev.name.is_empty() {
                    prev.name = spec.name;
                }
            }
        }
    }
    reflection.spec_constants = merged.into_values().collect();
    Ok(())
}

fn check_optimized(named: &Reflection, shipped: &Reflection) -> Result<(), String> {
    if named.entry_point != shipped.entry_point {
        return Err(format!(
            "optimizer changed entry point {:?} to {:?}",
            named.entry_point, shipped.entry_point
        ));
    }
    if named.local_size != shipped.local_size || named.local_size_spec_ids != shipped.local_size_spec_ids {
        return Err(format!(
            "optimizer changed the workgroup size: {:?}/{:?} -> {:?}/{:?}",
            named.local_size, named.local_size_spec_ids, shipped.local_size, shipped.local_size_spec_ids
        ));
    }
    let binding_layout = |reflection: &Reflection| {
        reflection
            .bindings
            .iter()
            .map(|b| (b.set, b.binding, b.kind))
            .collect::<Vec<_>>()
    };
    let _ = binding_layout;
    for s in &shipped.bindings {
        let Some(n) = named
            .bindings
            .iter()
            .find(|n| (n.set, n.binding) == (s.set, s.binding))
        else {
            return Err(format!(
                "optimizer introduced binding set {} binding {}",
                s.set, s.binding
            ));
        };
        if n.kind != s.kind {
            return Err(format!(
                "optimizer changed binding {} kind {:?} -> {:?}",
                s.binding, n.kind, s.kind
            ));
        }
        if n.readonly && !s.readonly {
            return Err(format!("optimizer made binding {} writable", s.binding));
        }
    }
    // A signed `constant_id` declaration may alias a (uint) workgroup-size constant; when `-O`
    // drops the named declaration only the uint one survives. Compare int32 types loosely for
    // workgroup-size ids (the metadata keeps the named declaration's type).
    let spec_layout = |reflection: &Reflection| {
        reflection
            .spec_constants
            .iter()
            .map(|s| {
                let workgroup = named.local_size_spec_ids.contains(&Some(s.id));
                let ty = if workgroup && s.ty == ScalarType::I32 {
                    ScalarType::U32
                } else {
                    s.ty
                };
                (s.id, ty, s.default_bits)
            })
            .collect::<Vec<_>>()
    };
    // `-O` may drop unused spec constants; Vulkan ignores specialization entries for ids the module
    // does not contain, so the shipped set must be a subset of the named one with identical entries.
    let before = spec_layout(named);
    let after = spec_layout(shipped);
    if let Some(changed) = after.iter().find(|entry| !before.contains(entry)) {
        return Err(format!(
            "optimizer changed specialization constant (id, type, default bits) {changed:?}; named: {before:?}"
        ));
    }
    for member in &shipped.push_members {
        let original = named
            .push_members
            .iter()
            .find(|original| original.offset == member.offset);
        if !original.is_some_and(|original| original.ty == member.ty && original.size == member.size) {
            return Err(format!(
                "optimized push-constant member at byte {} has type {:?} and size {}; original member: {original:?}",
                member.offset, member.ty, member.size
            ));
        }
    }
    if shipped.push_constant_size > named.push_constant_size
        || (shipped.push_members.len() == named.push_members.len()
            && shipped.push_constant_size != named.push_constant_size)
    {
        return Err(format!(
            "optimizer changed push-constant size from {} to {} bytes",
            named.push_constant_size, shipped.push_constant_size
        ));
    }
    Ok(())
}

fn generate_module(
    generated: &mut String,
    module: &str,
    name: &str,
    spv: &Path,
    reflection: Reflection,
) -> Result<(), String> {
    let path = spv.to_str().ok_or("SPIR-V output path is not UTF-8")?;
    writeln!(generated, "pub mod {module} {{").unwrap();
    writeln!(generated, "    pub const SPV_PATH: &str = {path:?};").unwrap();
    writeln!(
        generated,
        "    const SPV_BYTES: &[u8] = include_bytes!({path:?});"
    )
    .unwrap();
    writeln!(
        generated,
        "    pub const META: qx_spirv::KernelMeta = qx_spirv::KernelMeta {{"
    )
    .unwrap();
    writeln!(generated, "        name: {name:?},").unwrap();
    writeln!(
        generated,
        "        spirv: &super::spirv_words::<{{ SPV_BYTES.len() / 4 }}>(SPV_BYTES),"
    )
    .unwrap();
    writeln!(generated, "        entry_point: {:?},", reflection.entry_point).unwrap();
    writeln!(generated, "        local_size: {:?},", reflection.local_size).unwrap();
    writeln!(
        generated,
        "        local_size_spec_ids: {:?},",
        reflection.local_size_spec_ids
    )
    .unwrap();
    writeln!(
        generated,
        "        push_constant_size: {},",
        reflection.push_constant_size
    )
    .unwrap();
    writeln!(generated, "        bindings: &[").unwrap();
    for binding in &reflection.bindings {
        writeln!(
            generated,
            "            qx_spirv::BindingMeta {{ set: {}, binding: {}, kind: qx_spirv::BindingKind::{:?}, name: {:?}, readonly: {} }},",
            binding.set, binding.binding, binding.kind, binding.name, binding.readonly
        ).unwrap();
    }
    writeln!(generated, "        ],\n        spec_constants: &[").unwrap();
    let mut spec_names = Vec::new();
    for spec in &reflection.spec_constants {
        let name = match (
            spec.name.is_empty(),
            reflection
                .local_size_spec_ids
                .iter()
                .position(|id| *id == Some(spec.id)),
        ) {
            (true, Some(axis)) => ["LOCAL_SIZE_X", "LOCAL_SIZE_Y", "LOCAL_SIZE_Z"][axis],
            (true, None) => return Err(format!("missing name for SpecId {}", spec.id)),
            (false, _) => &spec.name,
        };
        writeln!(
            generated,
            "            qx_spirv::SpecConstMeta {{ id: {}, name: {name:?}, ty: qx_spirv::ScalarType::{:?}, default_bits: {} }},",
            spec.id, spec.ty, spec.default_bits
        ).unwrap();
        spec_names.push((name, spec.id));
    }
    writeln!(generated, "        ],\n    }};").unwrap();
    if !reflection.push_members.is_empty() {
        generate_push(generated, &reflection)?;
    }
    generate_constants(generated, "spec", spec_names)?;
    generate_constants(
        generated,
        "binding",
        reflection.bindings.iter().map(|b| (b.name.as_str(), b.binding)),
    )?;
    writeln!(generated, "}}\n").unwrap();
    Ok(())
}

fn generate_constants<'a>(
    generated: &mut String,
    module: &str,
    values: impl IntoIterator<Item = (&'a str, u32)>,
) -> Result<(), String> {
    writeln!(generated, "    pub mod {module} {{").unwrap();
    let mut names = HashSet::new();
    for (name, value) in values {
        let mut constant = String::new();
        let mut previous = '_';
        let mut chars = name.chars().peekable();
        while let Some(c) = chars.next() {
            if c.is_ascii_uppercase()
                && (previous.is_ascii_lowercase()
                    || (previous.is_ascii_uppercase() && chars.peek().is_some_and(char::is_ascii_lowercase)))
            {
                constant.push('_');
            }
            constant.push(c.to_ascii_uppercase());
            previous = c;
        }
        let constant = rust_ident(&constant).map_err(|error| format!("{module} {value}: {error}"))?;
        if !names.insert(constant.clone()) {
            return Err(format!("duplicate generated {module} constant {constant}"));
        }
        writeln!(generated, "        pub const {constant}: u32 = {value};").unwrap();
    }
    writeln!(generated, "    }}").unwrap();
    Ok(())
}

fn rust_ident(name: &str) -> Result<String, String> {
    let mut chars = name.bytes();
    if !chars.next().is_some_and(|c| c == b'_' || c.is_ascii_alphabetic())
        || !chars.all(|c| c == b'_' || c.is_ascii_alphanumeric())
        || matches!(name, "_" | "self" | "Self" | "super" | "crate")
    {
        return Err(format!("{name:?} cannot be used as a Rust identifier"));
    }
    let keyword = matches!(
        name,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "static"
            | "struct"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "gen"
            | "macro"
            | "override"
            | "priv"
            | "try"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
    );
    Ok(if keyword { format!("r#{name}") } else { name.into() })
}

fn rust_element(element: PushElement) -> String {
    use PushScalar::*;
    let scalar = match element.scalar {
        U8 => "u8",
        I8 => "i8",
        U16 | F16 => "u16",
        I16 => "i16",
        U32 => "u32",
        I32 => "i32",
        F32 => "f32",
        U64 => "u64",
        I64 => "i64",
        F64 => "f64",
    };
    if element.lanes == 1 {
        scalar.into()
    } else {
        format!("[{scalar}; {}]", element.lanes)
    }
}

fn generate_push(generated: &mut String, reflection: &Reflection) -> Result<(), String> {
    let mut fields = String::new();
    let mut asserts = String::new();
    let mut pads = (0..)
        .map(|index| format!("_pad{index}"))
        .filter(|pad| reflection.push_members.iter().all(|member| member.name != *pad));
    let mut end = 0;
    let mut derive_default = true;
    for (index, member) in reflection.push_members.iter().enumerate() {
        let name = rust_ident(&member.name)
            .map_err(|error| format!("push member at byte {}: {error}", member.offset))?;
        let gap = member.offset - end;
        if gap > 0 {
            writeln!(fields, "        {}: [u8; {gap}],", pads.next().unwrap()).unwrap();
            derive_default &= gap <= 32;
        }
        let (ty, element) = match member.ty {
            PushType::Value(element) => (rust_element(element), element),
            PushType::Array {
                element,
                length,
                stride,
            } => {
                let mut ty = rust_element(element);
                let padding = stride - element.size();
                if padding > 0 {
                    let wrapper = format!("PushArrayElement{index}");
                    let default = if padding <= 32 { "Default, " } else { "" };
                    writeln!(generated, "    #[repr(C)]\n    #[allow(non_snake_case)] // field names mirror the GLSL push-constant names").unwrap();
                    writeln!(generated, "    #[derive(Clone, Copy, Debug, {default}PartialEq, bytemuck::Pod, bytemuck::Zeroable)]").unwrap();
                    writeln!(generated, "    pub struct {wrapper} {{").unwrap();
                    if element.scalar == PushScalar::F16 {
                        writeln!(generated, "        /// Raw IEEE 754 binary16 bits.").unwrap();
                    }
                    writeln!(
                        generated,
                        "        pub value: {ty},\n        _pad: [u8; {padding}],\n    }}"
                    )
                    .unwrap();
                    writeln!(
                        generated,
                        "    const _: () = assert!(core::mem::size_of::<{wrapper}>() == {stride});"
                    )
                    .unwrap();
                    derive_default &= padding <= 32;
                    ty = wrapper;
                }
                derive_default &= length <= 32;
                (format!("[{ty}; {length}]"), element)
            }
        };
        if member.offset % element.scalar.size() != 0 {
            return Err(format!(
                "push member {name} has offset {}, which Rust cannot align for {ty}",
                member.offset
            ));
        }
        if element.scalar == PushScalar::F16 {
            writeln!(fields, "        /// Raw IEEE 754 binary16 bits.").unwrap();
        }
        writeln!(fields, "        pub {name}: {ty},").unwrap();
        writeln!(
            asserts,
            "    const _: () = assert!(core::mem::offset_of!(Push, {name}) == {});",
            member.offset
        )
        .unwrap();
        end = member.offset + member.size;
    }
    let tail = reflection.push_constant_size - end;
    if tail > 0 {
        writeln!(fields, "        {}: [u8; {tail}],", pads.next().unwrap()).unwrap();
        derive_default &= tail <= 32;
    }
    let default = if derive_default { "Default, " } else { "" };
    writeln!(
        generated,
        "    #[repr(C)]\n    #[allow(non_snake_case)] // field names mirror the GLSL push-constant names"
    )
    .unwrap();
    writeln!(
        generated,
        "    #[derive(Clone, Copy, Debug, {default}PartialEq, bytemuck::Pod, bytemuck::Zeroable)]"
    )
    .unwrap();
    writeln!(generated, "    pub struct Push {{\n{fields}    }}").unwrap();
    if !derive_default {
        writeln!(
            generated,
            "    impl Default for Push {{ fn default() -> Self {{ bytemuck::Zeroable::zeroed() }} }}"
        )
        .unwrap();
    }
    writeln!(
        generated,
        "    const _: () = assert!(core::mem::size_of::<Push>() == META.push_constant_size as usize);"
    )
    .unwrap();
    generated.push_str(&asserts);
    Ok(())
}
