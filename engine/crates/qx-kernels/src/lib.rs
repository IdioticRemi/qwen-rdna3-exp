//! Compiled Vulkan compute kernels and their typed interfaces.
//!
//! To add a kernel, put its GLSL source under `shaders/` and register a variant in
//! `kernels.toml`. Its manifest name becomes a module with validated SPIR-V,
//! `META`, binding and specialization constant IDs, and a `Push` type if needed.
//! Variant-specific preprocessor definitions go in the manifest's `defines` table.

const fn spirv_words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    assert!(bytes.len() == N * 4);
    let mut words = [0; N];
    let mut i = 0;
    while i < N {
        let offset = i * 4;
        words[i] = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]);
        i += 1;
    }
    words
}

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

#[cfg(test)]
mod tests {
    use super::*;
    use qx_spirv::{BindingKind, ScalarType, reflect};

    #[test]
    fn generated_interfaces_match_the_shipped_spirv() {
        // `ALL` grows with every workstream manifest: check it is consistent, not its size.
        let mut names: Vec<&str> = ALL.iter().map(|m| m.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ALL.len(), "duplicate kernel names in ALL");
        for name in ["vec_add", "coopmat_gemm_f16"] {
            assert!(names.contains(&name), "{name} missing from ALL");
        }
        for meta in ALL {
            assert_eq!(meta.spirv[0], 0x0723_0203, "{}", meta.name);
            assert_eq!(meta.entry_point, "main", "{}", meta.name);
        }
        assert_eq!(vec_add::spec::BLOCK_SIZE, 0);
        assert_eq!(coopmat_gemm_f16::spec::SUBGROUP_SIZE, 0);
        assert_eq!(
            [vec_add::binding::A, vec_add::binding::B, vec_add::binding::C],
            [0, 1, 2]
        );
        assert_eq!(
            [
                coopmat_gemm_f16::binding::A,
                coopmat_gemm_f16::binding::B,
                coopmat_gemm_f16::binding::C
            ],
            [0, 1, 2]
        );
        for (meta, spv_path, push_size, spec_name, default) in [
            (vec_add::META, vec_add::SPV_PATH, 8, "BLOCK_SIZE", 256),
            (
                coopmat_gemm_f16::META,
                coopmat_gemm_f16::SPV_PATH,
                12,
                "SUBGROUP_SIZE",
                64,
            ),
        ] {
            assert_eq!(meta.spirv[0], 0x0723_0203);
            assert_eq!(meta.entry_point, "main");
            assert_eq!(meta.local_size, [default, 1, 1]);
            assert_eq!(meta.local_size_spec_ids, [Some(0), None, None]);
            assert_eq!(meta.push_constant_size, push_size);
            assert_eq!(
                meta.bindings
                    .iter()
                    .map(|b| (b.set, b.binding, b.kind, b.name, b.readonly))
                    .collect::<Vec<_>>(),
                [
                    (0, 0, BindingKind::StorageBuffer, "A", true),
                    (0, 1, BindingKind::StorageBuffer, "B", true),
                    (0, 2, BindingKind::StorageBuffer, "C", false),
                ]
            );
            let [spec] = meta.spec_constants else {
                panic!("expected one specialization constant")
            };
            assert_eq!(
                (spec.id, spec.name, spec.ty, spec.default_bits),
                (0, spec_name, ScalarType::U32, default)
            );
            let file = std::fs::read(spv_path).unwrap();
            assert_eq!(reflect::read_words(&file).unwrap(), meta.spirv);
            let shipped = reflect::reflect(meta.spirv).unwrap();
            assert_eq!(shipped.local_size, meta.local_size);
            assert_eq!(shipped.push_constant_size, meta.push_constant_size);
        }
    }
}
