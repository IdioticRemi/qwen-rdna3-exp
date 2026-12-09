//! GPU: upload real layer tensors and read them back byte-for-byte (incl. one expert slice).

use qx_gguf::MappedModel;
use qx_model::weights::GpuTensor;
use qx_vk::{Gpu, GpuOptions};
use std::path::Path;

#[test]
#[ignore = "needs the RX 7900 XTX and models/; run via `cargo xtask test-gpu`"]
fn upload_layer_tensors_round_trip() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/Qwen4-35B-A3B-GGUF");
    let model =
        MappedModel::open(root.join("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")).unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    for name in [
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.3.ffn_gate_exps.weight",
    ] {
        let t = GpuTensor::upload(&mut gpu, &model, name).unwrap();
        let back: Vec<u8> = gpu.download(&t.buffer).unwrap();
        assert_eq!(back.as_slice(), model.require(name).unwrap().bytes, "{name}");
    }
    let exps = GpuTensor::upload(&mut gpu, &model, "blk.3.ffn_down_exps.weight").unwrap();
    let e = exps.matrix(255).unwrap();
    assert_eq!(e.offset() + e.size(), exps.buffer.size());
    assert_eq!(qx_vk::validation_error_count(), 0);
}
