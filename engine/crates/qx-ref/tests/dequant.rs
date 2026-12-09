use qx_ref::dequant::{DequantError, QType, dequantize_row};

fn decode(ty: QType, src: &[u8]) -> Vec<f32> {
    let mut dst = vec![f32::NAN; src.len() / ty.block_bytes() * ty.block_elems()];
    dequantize_row(ty, src, &mut dst).unwrap();
    dst
}

fn expect_repeated(ty: QType, src: &[u8], group_elems: usize, expected: &[f32]) {
    let dst = decode(ty, src);
    assert_eq!(dst.len(), expected.len() * group_elems);
    for (group, (&expected, values)) in expected.iter().zip(dst.chunks_exact(group_elems)).enumerate() {
        for (lane, &got) in values.iter().enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{ty:?} group {group} lane {lane}"
            );
        }
    }
}

#[test]
fn scalar_float_bits() {
    let f32_bits = [0x8000_0000u32, 0x0000_0001, 0x3f80_0000, 0x7fa0_1234];
    let src: Vec<_> = f32_bits.into_iter().flat_map(u32::to_le_bytes).collect();
    let dst = decode(QType::F32, &src);
    assert_eq!(dst.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), f32_bits);

    let src: Vec<_> = [0x8000u16, 0x0001, 0xbe00, 0x7c00, 0xfc01]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    expect_repeated(
        QType::F16,
        &src,
        1,
        &[
            -0.0,
            f32::from_bits(0x3380_0000),
            -1.5,
            f32::INFINITY,
            f32::from_bits(0xffc0_2000),
        ],
    );

    let src: Vec<_> = [0x8000u16, 0x0001, 0xbf80, 0x7f80, 0x7fa1]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    expect_repeated(
        QType::Bf16,
        &src,
        1,
        &[
            -0.0,
            f32::from_bits(0x0001_0000),
            -1.0,
            f32::INFINITY,
            f32::from_bits(0x7fa1_0000),
        ],
    );
}

#[test]
fn q4_0_subnormal_scale_and_nibble_order() {
    let mut blocks = [0xf0; 36];
    blocks[..2].copy_from_slice(&0x0001u16.to_le_bytes());
    blocks[18..20].copy_from_slice(&0x8000u16.to_le_bytes());
    let tiny = f32::from_bits(0x3380_0000);
    expect_repeated(QType::Q4_0, &blocks, 16, &[-8.0 * tiny, 7.0 * tiny, 0.0, -0.0]);
}

#[test]
fn q8_0_quants_are_signed_and_keep_zero_sign() {
    let mut blocks = [0; 68];
    blocks[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // +0.5
    blocks[2..18].fill(0x80); // -128
    blocks[18..34].fill(0x7f); // +127
    blocks[34..36].copy_from_slice(&0x8000u16.to_le_bytes()); // -0.0
    blocks[36..52].fill(0x80);
    expect_repeated(QType::Q8_0, &blocks, 16, &[-64.0, 63.5, 0.0, -0.0]);
}

#[test]
fn q4_k_and_q5_k_affine_groups() {
    // d=1, dmin=0.5. Scale codes: [0,63,0,1,63,0,32,31].
    // Min codes: [63,0,2,1,0,63,63,32]. Groups alternate low quant 3 and 10.
    let header = [
        0x00, 0x3c, 0x00, 0x38, 0xc0, 0x3f, 0x80, 0x41, 0x3f, 0xc0, 0xc2, 0x81, 0x0f, 0xf0, 0xf0, 0x0f,
    ];
    let mut q4 = [0xa3; 144];
    q4[..16].copy_from_slice(&header);
    expect_repeated(
        QType::Q4K,
        &q4,
        32,
        &[-31.5, 630.0, -1.0, 9.5, 189.0, -31.5, 64.5, 294.0],
    );

    let mut q5 = [0xa3; 176];
    q5[..16].copy_from_slice(&header);
    q5[16..48].fill(0xda); // Add 16 in groups 1, 3, 4, 6, 7.
    expect_repeated(
        QType::Q5K,
        &q5,
        32,
        &[-31.5, 1638.0, -1.0, 25.5, 1197.0, -31.5, 576.5, 790.0],
    );
}

#[test]
fn q6_k_bit_planes_and_i8_scales() {
    let mut block = [0; 210];
    block[..64].fill(0x20);
    block[64..128].fill(0x3f);
    block[128..160].fill(0xe4); // First half quants: -32, -16, 2, 18.
    block[160..192].fill(0x1b); // Second half quants: 31, 15, -13, -29.
    block[192..208].copy_from_slice(&[
        0x80, 0x7f, 1, 0xff, 2, 0xfe, 3, 0xfd, 0x7f, 0x80, 3, 0xfd, 0xff, 1, 0xfe, 2,
    ]);
    block[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
    expect_repeated(
        QType::Q6K,
        &block,
        16,
        &[
            4096.0, -4064.0, -16.0, 16.0, 4.0, -4.0, 54.0, -54.0, 3937.0, -3968.0, 45.0, -45.0, 13.0, -13.0,
            58.0, -58.0,
        ],
    );
}

#[test]
fn iq4_lookup_and_group_scales() {
    let mut nl = [0xf0; 18];
    nl[..2].copy_from_slice(&0x3800u16.to_le_bytes());
    expect_repeated(QType::Iq4Nl, &nl, 16, &[-63.5, 56.5]);

    let mut xs = [0xf0; 136];
    xs[..8].copy_from_slice(&[0x00, 0x3c, 0xac, 0x8d, 0xf0, 0x10, 0x0f, 0x0f]);
    // d=1, group scales [-32, 31, 0, 1, -1, 16, -17, 0].
    expect_repeated(
        QType::Iq4Xs,
        &xs,
        16,
        &[
            4064.0, -3616.0, -3937.0, 3503.0, -0.0, 0.0, -127.0, 113.0, 127.0, -113.0, -2032.0, 1808.0,
            2159.0, -1921.0, -0.0, 0.0,
        ],
    );
}

#[test]
fn validates_blocks_before_writing() {
    for id in [0, 1, 2, 8, 12, 13, 14, 20, 23, 30] {
        let ty = QType::from_ggml_id(id).unwrap();
        assert_eq!(ty.ggml_id(), id);
        dequantize_row(ty, &[], &mut []).unwrap();
        let bytes = ty.block_bytes();
        let elems = ty.block_elems();
        for (src_bytes, dst_elems) in [
            (2 * bytes - 1, 2 * elems),
            (2 * bytes, 2 * elems - 1),
            (bytes, 2 * elems),
        ] {
            let mut dst = vec![1.0; dst_elems];
            assert_eq!(
                dequantize_row(ty, &vec![0; src_bytes], &mut dst),
                Err(DequantError {
                    ty,
                    src_bytes,
                    dst_elems
                }),
            );
            assert_eq!(dst, vec![1.0; dst_elems]);
        }
    }
    assert_eq!(QType::from_ggml_id(3), None);
    assert_eq!(QType::from_ggml_id(u32::MAX), None);
}
