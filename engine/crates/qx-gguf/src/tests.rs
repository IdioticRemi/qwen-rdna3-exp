use super::*;
use std::io::Write;

/// Minimal GGUF v3 writer for tests: `(key, type, encoded value)` and `(name, ne, type, payload)`.
struct Builder {
    kv: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    alignment: u64,
}

fn s(v: &str) -> Vec<u8> {
    let mut b = (v.len() as u64).to_le_bytes().to_vec();
    b.extend_from_slice(v.as_bytes());
    b
}

impl Builder {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }

    fn kv(mut self, key: &str, ty: u32, value: Vec<u8>) -> Self {
        self.kv.push((key.into(), ty, value));
        self
    }

    fn tensor(mut self, name: &str, ne: &[u64], ty: GgmlType, payload_len: usize) -> Self {
        self.tensors
            .push((name.into(), ne.to_vec(), ty.id(), vec![0xAB; payload_len]));
        self
    }

    fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, ty, v) in &self.kv {
            b.extend(s(k));
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(v);
        }
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for (name, ne, ty, payload) in &self.tensors {
            b.extend(s(name));
            b.extend_from_slice(&u32::try_from(ne.len()).unwrap().to_le_bytes());
            for d in ne {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&offset.to_le_bytes());
            offsets.push(offset);
            offset = (offset + payload.len() as u64).next_multiple_of(self.alignment);
        }
        b.resize(
            b.len().next_multiple_of(usize::try_from(self.alignment).unwrap()),
            0,
        );
        let data_start = b.len();
        for ((_, _, _, payload), off) in self.tensors.iter().zip(offsets) {
            b.resize(data_start + usize::try_from(off).unwrap(), 0);
            b.extend_from_slice(payload);
        }
        b
    }

    fn write(&self, tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("qx-gguf-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{tag}-{}.gguf", std::process::id()));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&self.bytes())
            .unwrap();
        path
    }
}

#[test]
fn parses_metadata_and_tensor_table() {
    let mut arr = 8u32.to_le_bytes().to_vec(); // array of strings
    arr.extend_from_slice(&2u64.to_le_bytes());
    arr.extend(s("a"));
    arr.extend(s("bc"));
    let path = Builder::new()
        .kv("general.architecture", 8, s("qwen4exp"))
        .kv("qwen4exp.block_count", 4, 40u32.to_le_bytes().to_vec())
        .kv("tokenizer.ggml.tokens", 9, arr)
        .tensor("w.q8", &[64, 3], GgmlType::Q8_0, 2 * 34 * 3)
        .tensor("w.f32", &[5], GgmlType::F32, 20)
        .tensor("w.iq4", &[256, 2], GgmlType::IQ4_XS, 2 * 136)
        .write("ok");
    let g = GgufFile::open(&path).unwrap();
    assert_eq!(
        g.get("general.architecture").and_then(Value::as_str),
        Some("qwen4exp")
    );
    assert_eq!(g.get("qwen4exp.block_count").and_then(Value::as_u64), Some(40));
    assert_eq!(
        g.get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .map(<[_]>::len),
        Some(2)
    );
    let t = g.tensor("w.q8").unwrap();
    assert_eq!((t.ty, t.nbytes, t.n_elements()), (GgmlType::Q8_0, 204, 192));
    assert_eq!(g.tensor("w.f32").unwrap().offset, 224); // 204 rounded up to 32
    let bytes = g.read_tensor_bytes(g.tensor("w.f32").unwrap(), 1 << 20).unwrap();
    assert_eq!(bytes, vec![0xAB; 20]);
    let model = Model::open(&path).unwrap();
    assert_eq!(model.arch_u64("block_count"), Some(40));
}

#[test]
fn rejects_wrong_type_size_as_overlap() {
    // Declared as q8_0 [64] = 68 bytes, but the next tensor starts 32 bytes later.
    let mut b = Builder::new()
        .tensor("a", &[64], GgmlType::Q8_0, 68)
        .tensor("b", &[8], GgmlType::F32, 32);
    b.tensors[0].3.truncate(20); // payload shorter than the type table says
    let err = GgufFile::open(b.write("overlap")).unwrap_err().to_string();
    assert!(err.contains("overlaps"), "{err}");
}

#[test]
fn rejects_bad_magic_and_partial_blocks() {
    let path = Builder::new().write("magic");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[0] = b'X';
    std::fs::write(&path, bytes).unwrap();
    assert!(
        GgufFile::open(&path)
            .unwrap_err()
            .to_string()
            .contains("bad magic")
    );

    let err = GgufFile::open(
        Builder::new()
            .tensor("p", &[48], GgmlType::Q8_0, 64)
            .write("partial"),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("not a multiple"), "{err}");
}

#[test]
fn type_table_round_trips() {
    for name in ["f32", "q8_0", "q6_K", "Q6_K", "iq4_xs", "bf16", "nvfp4"] {
        let t = GgmlType::from_name(name).unwrap();
        assert_eq!(GgmlType::from_id(t.id()), Some(t));
    }
    assert_eq!(GgmlType::IQ4_XS.row_bytes(&[2048, 512]), Some(8 * 136 * 512));
    assert!(GgmlType::from_id(4).is_none());
}

/// Opens the real model shards and the Q8_0 engram file; validation proves the type table matches
/// every tensor actually used by Qwen4-35B-A3B. CPU-only (headers), but needs `models/`.
#[test]
#[ignore = "reads the real model from models/; run via `cargo xtask test-gpu` or `-- --ignored`"]
fn real_model_validates() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/Qwen4-35B-A3B-GGUF");
    let model = Model::open(root.join("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")).unwrap();
    assert_eq!(model.shards.len(), 2);
    let arch = model.architecture().unwrap();
    let mut by_type = BTreeMap::<&str, (usize, u64)>::new();
    for (_, t) in model.tensors() {
        let e = by_type.entry(t.ty.name()).or_default();
        e.0 += 1;
        e.1 += t.nbytes;
    }
    println!("arch {arch}, block_count {:?}", model.arch_u64("block_count"));
    for (ty, (n, bytes)) in &by_type {
        println!(
            "  {ty:>8}: {n:>5} tensors, {:>8.1} MiB",
            *bytes as f64 / 1048576.0
        );
    }
    let engram = GgufFile::open(root.join("engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file")).unwrap();
    println!("engram: {} tensors", engram.tensors.len());
}

/// Maps the real model: mapped bytes equal `read_tensor_bytes`, rows/expert slices are in bounds
/// (including the 10.9 GiB PLE tensor in shard 2), and the share lock blocks writers while mapped.
#[test]
#[ignore = "reads the real model from models/; run via `-- --ignored`"]
fn real_model_maps() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/Qwen4-35B-A3B-GGUF");
    let first = root.join("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    let m = MappedModel::open(&first).unwrap();
    let mut checked = 0;
    for (g, t) in m.model().tensors().filter(|(_, t)| t.nbytes <= 8 << 20).take(64) {
        let mapped = m.require(&t.name).unwrap();
        assert_eq!(
            mapped.bytes,
            g.read_tensor_bytes(t, 8 << 20).unwrap().as_slice(),
            "{}",
            t.name
        );
        checked += 1;
    }
    let (_, ple) = m
        .model()
        .tensors()
        .find(|(_, t)| t.ty.name() == "iq4_nl")
        .unwrap();
    let ple = m.require(&ple.name).unwrap();
    let last = ple.row(ple.n_rows() - 1).unwrap();
    assert_eq!(last.len(), ple.row_bytes());
    let exps = m
        .model()
        .tensors()
        .find(|(_, t)| t.name.ends_with("ffn_down_exps.weight"))
        .unwrap()
        .1;
    let exps = m.require(&exps.name).unwrap();
    let n_exp = usize::try_from(exps.info.ne[2]).unwrap();
    assert!(exps.matrix(n_exp - 1).is_some() && exps.matrix(n_exp).is_none());
    println!(
        "compared {checked} tensors; PLE {} rows of {} B; {} experts",
        ple.n_rows(),
        ple.row_bytes(),
        n_exp
    );

    let denied = std::fs::OpenOptions::new().write(true).open(&first);
    assert!(
        denied.is_err(),
        "writer must be refused while the model is mapped"
    );
}
