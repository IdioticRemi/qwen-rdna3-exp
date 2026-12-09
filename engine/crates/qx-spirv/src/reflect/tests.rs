use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

struct FixtureDir(PathBuf);

impl Drop for FixtureDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile(source: &str, target: &str, optimize: bool) -> Vec<u32> {
    static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);
    let temp = FixtureDir(std::env::temp_dir().join(format!(
        "qx-reflect-{}-{}",
        std::process::id(),
        NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed),
    )));
    fs::create_dir_all(&temp.0).unwrap();
    let input = temp.0.join("fixture.comp");
    let output = temp.0.join("fixture.spv");
    fs::write(&input, source).unwrap();

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let glslc = crate::tools::find("QX_GLSLC", "glslc", manifest).unwrap();
    let mut command = Command::new(glslc);
    command.arg(format!("--target-env={target}"));
    if optimize {
        command.arg("-O");
    }
    let status = command.arg("-o").arg(&output).arg(input).output().unwrap();
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    read_words(&fs::read(output).unwrap()).unwrap()
}

const MIXED: &str = r#"
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
layout(local_size_x = 8, local_size_x_id = 7, local_size_y = 2, local_size_z = 3) in;
layout(constant_id = 7) const uint BLOCK_SIZE = 8u;
layout(constant_id = 2) const bool ENABLE = true;
layout(constant_id = 3) const uint SHIFT = 5u;
layout(constant_id = 4) const int BIAS = -7;
layout(constant_id = 5) const float SCALE = 1.25;
layout(set = 1, binding = 3) readonly buffer Source { float value; uint count; } inputData;
layout(set = 0, binding = 6) writeonly buffer Output { float value; };
layout(set = 1, binding = 1) uniform Params { float bias; } params;
layout(push_constant) uniform Push {
    uint count;
    layout(offset = 16) vec3 vec;
    layout(offset = 32) vec3 samples[2];
    layout(offset = 64) f16vec2 halves;
    layout(offset = 72) double fp64;
    layout(offset = 80) int8_t tag;
} p;
void main() {
    value = ENABLE ? inputData.value + params.bias + p.vec.x + p.samples[1].y
        + float(p.halves.x) + float(p.fp64) + float(p.tag) + float(BIAS)
        + float(SHIFT + p.count + BLOCK_SIZE + inputData.count) : SCALE;
}
"#;

#[test]
fn reflects_layout_and_specialization_in_modern_and_legacy_modules() {
    for target in ["vulkan1.3", "vulkan1.0"] {
        let reflection = reflect(&compile(MIXED, target, false)).unwrap();
        assert_eq!(reflection.entry_point, "main");
        assert_eq!(reflection.local_size, [8, 2, 3]);
        assert_eq!(reflection.local_size_spec_ids, [Some(7), None, None]);
        assert_eq!(
            reflection
                .bindings
                .iter()
                .map(|b| (b.set, b.binding, b.kind, b.name.as_str(), b.readonly))
                .collect::<Vec<_>>(),
            [
                (0, 6, BindingKind::StorageBuffer, "Output", false),
                (1, 1, BindingKind::UniformBuffer, "params", false),
                (1, 3, BindingKind::StorageBuffer, "inputData", true),
            ]
        );
        assert_eq!(reflection.push_constant_size, 88);
        assert_eq!(
            reflection
                .push_members
                .iter()
                .map(|m| (m.name.as_str(), m.offset, m.size))
                .collect::<Vec<_>>(),
            [
                ("count", 0, 4),
                ("vec", 16, 12),
                ("samples", 32, 32),
                ("halves", 64, 4),
                ("fp64", 72, 8),
                ("tag", 80, 1)
            ]
        );
        let vec3 = PushElement {
            scalar: PushScalar::F32,
            lanes: 3,
        };
        assert_eq!(reflection.push_members[1].ty, PushType::Value(vec3));
        assert_eq!(
            reflection.push_members[2].ty,
            PushType::Array {
                element: vec3,
                length: 2,
                stride: 16
            }
        );
        assert_eq!(
            reflection.push_members[3].ty,
            PushType::Value(PushElement {
                scalar: PushScalar::F16,
                lanes: 2
            })
        );
        assert_eq!(
            reflection
                .spec_constants
                .iter()
                .filter(|s| !s.name.is_empty())
                .map(|s| (s.id, s.name.as_str(), s.ty, s.default_bits))
                .collect::<Vec<_>>(),
            [
                (2, "ENABLE", ScalarType::Bool, 1),
                (3, "SHIFT", ScalarType::U32, 5),
                (
                    4,
                    "BIAS",
                    ScalarType::I32,
                    u32::from_ne_bytes((-7_i32).to_ne_bytes())
                ),
                (5, "SCALE", ScalarType::F32, 1.25_f32.to_bits()),
                (7, "BLOCK_SIZE", ScalarType::U32, 8),
            ]
        );
    }
}

#[test]
fn reflects_literal_size_without_a_push_block() {
    let source = "#version 450\nlayout(local_size_x = 4, local_size_y = 2) in;\nvoid main() {}\n";
    let reflection = reflect(&compile(source, "vulkan1.0", false)).unwrap();
    assert_eq!(reflection.local_size, [4, 2, 1]);
    assert_eq!(reflection.local_size_spec_ids, [None; 3]);
    assert_eq!(reflection.push_constant_size, 0);
    assert!(reflection.push_members.is_empty());
}

#[test]
fn rejects_matrix_push_members() {
    let source = r#"
        #version 450
        layout(local_size_x = 1) in;
        layout(push_constant) uniform Push { mat2 transform; } p;
        layout(binding = 0) buffer Output { vec2 value; };
        void main() { value = p.transform[0]; }
    "#;
    let err = reflect(&compile(source, "vulkan1.3", false)).unwrap_err();
    assert!(
        err.contains("push-constant member 0 (\"transform\"): unsupported push-constant type"),
        "{err}"
    );
}

#[test]
fn normalizes_the_workgroup_default_when_the_explicit_declaration_is_elided() {
    let source = r#"
        #version 450
        layout(local_size_x_id = 7, local_size_y = 2) in;
        layout(constant_id = 7) const uint BLOCK_SIZE = 64;
        void main() {}
    "#;
    let mut named = compile(source, "vulkan1.3", false);
    let mut shipped = compile(source, "vulkan1.3", true);
    assert_eq!(reflect(&named).unwrap().local_size, [1, 2, 1]);
    assert_eq!(reflect(&shipped).unwrap().local_size, [1, 2, 1]);
    normalize_workgroup_defaults(&mut named, &mut shipped).unwrap();
    for words in [named, shipped] {
        let reflection = reflect(&words).unwrap();
        assert_eq!(reflection.local_size, [64, 2, 1]);
        assert_eq!(reflection.local_size_spec_ids, [Some(7), None, None]);
        assert!(
            reflection
                .spec_constants
                .iter()
                .all(|s| s.id == 7 && s.default_bits == 64)
        );
    }
}

const NESTED_ALIASED: &str = r#"
#version 450
layout(local_size_x_id = 0) in;
layout(constant_id = 0) const int BLOCK_SIZE = 128;
struct rope_params { uint n_dims; float theta_scale; uint sections[4]; };
layout(push_constant) uniform PC { uint ne; rope_params pc; float tail; } p;
layout(binding = 0) readonly buffer A { float data_a[]; };
layout(binding = 0) readonly buffer A4 { vec4 data_a4[]; };
layout(binding = 1) buffer D { float data_d[]; };
layout(binding = 1) buffer D4 { vec4 data_d4[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < p.ne) {
        data_d[i] = data_a[i] * p.pc.theta_scale + float(p.pc.sections[2] + p.pc.n_dims) + p.tail;
        data_d4[i] = data_a4[i] + vec4(float(BLOCK_SIZE));
    }
}
"#;

#[test]
fn nested_push_structs_aliased_bindings_and_signed_workgroup_alias() {
    let named = reflect(&compile(NESTED_ALIASED, "vulkan1.3", false)).unwrap();
    // nested struct flattened with absolute offsets
    let members: Vec<(&str, u32)> = named
        .push_members
        .iter()
        .map(|m| (m.name.as_str(), m.offset))
        .collect();
    assert_eq!(
        members,
        vec![
            ("ne", 0),
            ("pc_n_dims", 4),
            ("pc_theta_scale", 8),
            ("pc_sections", 12),
            ("tail", 28)
        ]
    );
    assert_eq!(named.push_constant_size, 32);
    // two typed views per binding coalesce into one descriptor each
    assert_eq!(
        named
            .bindings
            .iter()
            .map(|b| (b.binding, b.readonly))
            .collect::<Vec<_>>(),
        vec![(0, true), (1, false)]
    );
    // int BLOCK_SIZE aliasing the uint workgroup constant normalises without error
    let mut n = compile(NESTED_ALIASED, "vulkan1.3", false);
    let mut o = compile(NESTED_ALIASED, "vulkan1.3", true);
    normalize_workgroup_defaults(&mut n, &mut o).unwrap();
    assert_eq!(reflect(&o).unwrap().local_size[0], 128);
}
