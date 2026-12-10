//! `qx-vk`: a deliberately narrow Vulkan compute runtime for exactly one GPU, the AMD RX 7900 XTX
//! (`gfx1100`, PCI `1002:744C`), on Windows.
//!
//! This is one of the only two crates in the engine allowed to use `unsafe` (the other is
//! `qx-gguf`, for mmap). Rules enforced by lints:
//! - every `unsafe` block carries a `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks`);
//! - one unsafe operation per block (`clippy::multiple_unsafe_ops_per_block`).
//!
//! Safety model:
//! - Every Vulkan object holds an `Arc` to the device, so the device is destroyed last.
//! - [`Gpu::run`] and [`Gpu::replay`] wait for submitted work before returning. Reusable
//!   recordings borrow buffers and kernels until dropped. Mapped buffers can be updated by
//!   the owning thread between submissions, and never expose references to mapped memory.
//! - Opening a [`Gpu`] first takes the process-wide GPU guard ([`guard`]): it refuses to run while
//!   any `llama-*` process is alive or another `qx` process holds the GPU lock.
//! - Device-local allocations are checked against the live WDDM budget and refused rather than
//!   spilled to shared memory.

mod buffer;
mod device;
mod error;
mod gpu;
pub mod guard;
mod kernel;
pub mod vram;

pub use buffer::{BufRef, Buffer, MemoryKind};
pub use device::{
    Caps, CoopMatrixShape, DEVICE_NAVI31, GpuOptions, VENDOR_AMD, VramStatus, validation_error_count,
};
pub use error::{Error, Result};
pub use gpu::{Gpu, MAX_TIMESTAMPS, Recorded, Recorder, RunReport};
pub use kernel::{Kernel, KernelOptions, SpecValue};
