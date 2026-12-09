use super::*;
use std::io::Write;

/// Write a small synthetic dump: two steps, logits + one f16 layer tensor + one i32 tensor.
fn synth(tag: &str, mutate: impl FnOnce(&mut serde_json::Value, &mut Vec<u8>)) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qx-oracle-test-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut bin = Vec::new();
    let mut tensors = Vec::new();
    let mut push = |step: u32, seq: u32, name: &str, ty: &str, ne: [u64; 4], bytes: Vec<u8>| {
        bin.resize(bin.len().next_multiple_of(64), 0);
        let offset = bin.len();
        bin.extend_from_slice(&bytes);
        tensors.push(serde_json::json!({
            "step": step, "seq": seq, "name": name, "op": "X", "type": ty, "ne": ne,
            "offset": offset, "nbytes": bytes.len(), "fnv1a64": format!("{:016x}", fnv1a64(&bytes)),
        }));
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    push(
        0,
        0,
        "attn_norm-0",
        "f16",
        [4, 2, 1, 1],
        (0..8)
            .flat_map(|i| half::f16::from_f32(i as f32).to_le_bytes())
            .collect(),
    );
    push(
        0,
        1,
        "ffn_moe_topk-0",
        "i32",
        [2, 2, 1, 1],
        [3i32, 7, 1, 0].iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
    push(0, 2, LOGITS, "f32", [3, 1, 1, 1], f32s(&[0.1, 2.0, -1.0]));
    push(1, 0, LOGITS, "f32", [3, 1, 1, 1], f32s(&[1.0, 0.0, 0.5]));
    let mut manifest = serde_json::json!({
        "format": FORMAT, "case": tag, "created_utc": "", "llama_commit": "test", "model": "m.gguf",
        "args": [], "n_ctx": 64, "kv_type": {"k": "q8_0", "v": "q8_0"}, "tokens": [1, 2, 0],
        "steps": [
            {"step": 0, "kind": "prefill", "pos0": 0, "n_tokens": 2, "token_range": [0, 2], "argmax": [1], "n_outputs": 1},
            {"step": 1, "kind": "decode", "pos0": 2, "n_tokens": 1, "token_range": [2, 3], "argmax": [0], "n_outputs": 1},
        ],
        "tensors": tensors,
    });
    mutate(&mut manifest, &mut bin);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    std::fs::File::create(dir.join("tensors.bin"))
        .unwrap()
        .write_all(&bin)
        .unwrap();
    dir
}

#[test]
fn opens_reads_and_verifies() {
    let d = Dump::open(synth("ok", |_, _| {})).unwrap();
    assert!(d.verify_hashes().unwrap().is_empty());
    let norm = d.find(0, "attn_norm-0").next().unwrap();
    assert_eq!((norm.layer(), norm.base_name()), (Some(0), "attn_norm"));
    assert_eq!(
        d.read_f32(norm).unwrap(),
        (0..8).map(|i| i as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        d.read_i32(d.find(0, "ffn_moe_topk-0").next().unwrap()).unwrap(),
        vec![3, 7, 1, 0]
    );
    assert_eq!(
        d.read_f32(d.find(1, LOGITS).next().unwrap()).unwrap(),
        vec![1.0, 0.0, 0.5]
    );
}

#[test]
fn detects_corrupted_payload() {
    let d = Dump::open(synth("corrupt", |_, bin| bin[0] ^= 1)).unwrap();
    assert_eq!(
        d.verify_hashes().unwrap(),
        vec!["step 0 seq 0 attn_norm-0".to_string()]
    );
}

#[test]
fn rejects_structural_errors() {
    let err = Dump::open(synth("size", |m, _| m["tensors"][0]["nbytes"] = 15.into()))
        .unwrap_err()
        .to_string();
    assert!(err.contains("needs 16"), "{err}");
    let err = Dump::open(synth("nologits", |m, _| {
        m["tensors"].as_array_mut().unwrap().pop();
    }))
    .unwrap_err()
    .to_string();
    assert!(err.contains("step 1: no result_output"), "{err}");
    let err = Dump::open(synth("range", |m, _| {
        m["steps"][1]["token_range"] = serde_json::json!([1, 2])
    }))
    .unwrap_err()
    .to_string();
    assert!(err.contains("inconsistent"), "{err}");
}

#[test]
fn diff_hashes_reports_mismatches() {
    let a = Dump::open(synth("diff-a", |_, _| {})).unwrap();
    let b = Dump::open(synth("diff-b", |m, bin| {
        // change the step-1 logits and fix up its hash, as a different build would
        let off = usize::try_from(m["tensors"][3]["offset"].as_u64().unwrap()).unwrap();
        bin[off] ^= 1;
        m["tensors"][3]["fnv1a64"] = format!("{:016x}", fnv1a64(&bin[off..off + 12])).into();
    }))
    .unwrap();
    let d = diff_hashes(&a, &b).unwrap();
    assert_eq!(d.matched, 3);
    assert_eq!(d.mismatched, vec![(1, 0, LOGITS.to_string())]);
    assert!(d.unpaired.is_empty());
}

fn set_top_k(m: &mut serde_json::Value, bin: &mut [u8], values: [i32; 4]) {
    // tensor 1 is ffn_moe_topk-0 (i32 [2, 2]); relabel it TOP_K and overwrite its payload
    m["tensors"][1]["op"] = "TOP_K".into();
    let off = usize::try_from(m["tensors"][1]["offset"].as_u64().unwrap()).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    bin[off..off + 16].copy_from_slice(&bytes);
    m["tensors"][1]["fnv1a64"] = format!("{:016x}", fnv1a64(&bytes)).into();
}

#[test]
fn unordered_top_k_rows_compare_as_sets() {
    let a = Dump::open(synth("set-a", |m, bin| set_top_k(m, bin, [3, 7, 1, 0]))).unwrap();
    let b = Dump::open(synth("set-b", |m, bin| set_top_k(m, bin, [7, 3, 0, 1]))).unwrap();
    let d = diff_hashes(&a, &b).unwrap();
    assert_eq!((d.matched, d.set_equal, d.mismatched.len()), (3, 1, 0));

    // a different set is still a mismatch
    let c = Dump::open(synth("set-c", |m, bin| set_top_k(m, bin, [3, 9, 1, 0]))).unwrap();
    assert_eq!(diff_hashes(&a, &c).unwrap().mismatched.len(), 1);
}
