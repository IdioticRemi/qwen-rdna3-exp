use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;

use qx_gguf::{GgmlType, GgufFile, Model, TensorInfo};
use qx_ref::dequant::{QType, dequantize_row};

const MODEL: &str = "models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
const GGML_REF: &str = "engine/tools/ggml-dequant-ref/ggml-dequant-ref.exe";

#[test]
#[ignore = "needs models/ and the C harness"]
fn matches_ggml_bit_for_bit() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let harness = repo.join(GGML_REF);
    assert!(
        harness.is_file(),
        "run engine/tools/ggml-dequant-ref/build.sh first"
    );
    let model = Model::open(repo.join(MODEL)).unwrap();
    for id in [0, 1, 8, 12, 13, 14, 20, 23, 30] {
        let ty = QType::from_ggml_id(id).unwrap();
        let name = GgmlType::from_id(id).unwrap().name();
        let candidates: Vec<_> = model.tensors().filter(|(_, t)| t.ty.id() == id).collect();
        assert!(!candidates.is_empty(), "the target model is missing {name}");
        let mut sample = vec![0, candidates.len() / 2, candidates.len() - 1];
        sample.dedup();
        let mut expert = sample.iter().any(|&i| is_expert(candidates[i].1));
        if !expert && let Some(i) = candidates.iter().position(|&(_, t)| is_expert(t)) {
            sample[1] = i;
            expert = true;
        }

        let (mut rows, mut elems) = (0, 0);
        for &i in &sample {
            let (shard, tensor) = candidates[i];
            let (nrows, nelems) = compare_tensor_rows(&harness, ty, shard, tensor);
            rows += nrows;
            elems += nelems;
        }
        let expert_note = if expert { ", including expert rows" } else { "" };
        println!(
            "{name}: {rows} rows, {elems} elements, 0 mismatches ({} of {} model tensors{expert_note})",
            sample.len(),
            candidates.len(),
        );
    }

    let ty = QType::Q4_0;
    let rows = 8;
    let blocks_per_row = 128;
    let width = blocks_per_row * ty.block_elems();
    let stride = blocks_per_row * ty.block_bytes();
    let raw = q4_0_blocks(rows * blocks_per_row);
    let expected = reference(&harness, ty, &raw, rows * width);
    let mut decoded = vec![0.0; width];
    for row in 0..rows {
        compare_row(
            ty,
            "synthetic KV cache",
            u64::try_from(row).unwrap(),
            &raw[row * stride..][..stride],
            &expected[row * width * 4..][..width * 4],
            &mut decoded,
        );
    }
    println!(
        "q4_0: {rows} synthetic KV rows, {} elements, 0 mismatches",
        rows * width
    );

    // Include every normal, subnormal, zero, infinity, and NaN encoding.
    let all_half_bits: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    for (ty, name) in [(QType::F16, "f16"), (QType::Bf16, "bf16")] {
        let width = all_half_bits.len() / ty.block_bytes();
        let expected = reference(&harness, ty, &all_half_bits, width);
        compare_row(
            ty,
            "all 16-bit encodings",
            0,
            &all_half_bits,
            &expected,
            &mut vec![0.0; width],
        );
        println!("{name}: 1 synthetic row, {width} elements, 0 mismatches (all 16-bit encodings)");
    }
}

fn is_expert(tensor: &TensorInfo) -> bool {
    tensor.ne.len() == 3 && tensor.name.contains(".ffn_") && tensor.name.contains("_exps.")
}

fn compare_tensor_rows(harness: &Path, ty: QType, shard: &GgufFile, tensor: &TensorInfo) -> (usize, usize) {
    // ne[0] is the fastest axis. Flattening the remaining axes into a row
    // index visits the first, middle and last experts in a 3D tensor.
    let width = usize::try_from(tensor.ne[0]).unwrap();
    let row_count = tensor.ne[1..].iter().product::<u64>();
    let stride = width / ty.block_elems() * ty.block_bytes();
    let mut rows = vec![0, row_count / 2, row_count - 1];
    rows.dedup();

    let mut file = File::open(&shard.path).unwrap();
    let mut raw = vec![0; rows.len() * stride];
    for (&row, bytes) in rows.iter().zip(raw.chunks_exact_mut(stride)) {
        let offset = shard.data_offset + tensor.offset + row * u64::try_from(stride).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.read_exact(bytes).unwrap();
    }

    let elems = rows.len() * width;
    let expected = reference(harness, ty, &raw, elems);
    let mut decoded = vec![0.0; width];
    for (i, &row) in rows.iter().enumerate() {
        compare_row(
            ty,
            &tensor.name,
            row,
            &raw[i * stride..][..stride],
            &expected[i * width * 4..][..width * 4],
            &mut decoded,
        );
    }
    (rows.len(), elems)
}

fn compare_row(ty: QType, name: &str, row: u64, raw: &[u8], expected: &[u8], decoded: &mut [f32]) {
    dequantize_row(ty, raw, decoded).unwrap();
    let expected = expected.as_chunks::<4>();
    assert!(expected.1.is_empty());
    assert_eq!(decoded.len(), expected.0.len());
    for (col, (&got, &bytes)) in decoded.iter().zip(expected.0).enumerate() {
        let want = u32::from_le_bytes(bytes);
        assert_eq!(
            got.to_bits(),
            want,
            "{ty:?} {name} row {row}, column {col}: Rust {got:?}, ggml {:?}",
            f32::from_bits(want)
        );
    }
}

fn reference(harness: &Path, ty: QType, raw: &[u8], elems: usize) -> Vec<u8> {
    let mut child = Command::new(harness)
        .args([ty.ggml_id().to_string(), elems.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the CPU ggml dequant harness");
    let mut input = child.stdin.take().unwrap();
    // Feed stdin while draining stdout; either payload can exceed the pipe capacity.
    let (result, write) = thread::scope(|scope| {
        let writer = scope.spawn(move || input.write_all(raw));
        (child.wait_with_output().unwrap(), writer.join().unwrap())
    });
    assert!(
        result.status.success(),
        "ggml {ty:?} failed ({}): {}",
        result.status,
        String::from_utf8_lossy(&result.stderr),
    );
    write.unwrap();
    assert_eq!(result.stdout.len(), elems * 4);
    result.stdout
}

fn q4_0_blocks(count: usize) -> Vec<u8> {
    const BYTES: usize = QType::Q4_0.block_bytes();
    let mut state = 0x79_00_a3_bdu32;
    let mut raw = vec![0; count * BYTES];
    let (blocks, _) = raw.as_chunks_mut::<BYTES>();
    for block in blocks {
        for byte in block.iter_mut() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *byte = state.to_le_bytes()[0];
        }
        if block[1] & 0x7c == 0x7c {
            block[1] ^= 0x04; // Keep f16 scales finite.
        }
    }
    raw
}
