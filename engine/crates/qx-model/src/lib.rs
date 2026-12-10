//! `qx-model`: the Qwen4-35B-A3B model on top of `qx-vk`.
//!
//! - [`weights`]: upload GGUF tensors (zero-copy mmap via `qx-gguf`) into device buffers.
//! - [`ops`]: typed GPU ops wrapping the ported kernels in `qx-kernels`, one module per
//!   workstream. Every op has a GPU test against `qx-ref` (random inputs) and an oracle test on
//!   real layer data (`tests/`).

pub mod decode;
pub mod ops;
pub mod weights;
