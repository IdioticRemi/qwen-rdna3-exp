use ash::vk;
use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

/// All runtime failures. Messages are written for an agent reading a test log: say what was
/// expected, what was found, and what to do.
#[derive(Debug)]
pub enum Error {
    /// A Vulkan call failed.
    Vk { call: &'static str, result: vk::Result },
    /// The Vulkan loader could not be loaded.
    Loader(String),
    /// No RX 7900 XTX (`gfx1100`) found; lists what was found.
    NoDevice(String),
    /// A required device feature or extension is missing.
    Missing(String),
    /// Refused to touch the GPU (another GPU process, lock held, ...).
    Guard(String),
    /// Allocation would exceed the WDDM dedicated-VRAM budget (would spill to shared memory).
    VramBudget {
        requested: u64,
        usage: u64,
        budget: u64,
        margin: u64,
    },
    /// Caller passed something inconsistent with the kernel metadata or buffer sizes.
    Invalid(String),
    /// A submission did not finish within the timeout.
    Timeout { millis: u64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const MIB: u64 = 1 << 20;
        match self {
            Error::Vk { call, result } => write!(f, "Vulkan call {call} failed: {result:?}"),
            Error::Loader(m) => write!(f, "cannot load the Vulkan loader: {m}"),
            Error::NoDevice(m) => write!(f, "no AMD RX 7900 XTX (gfx1100) found; devices seen: {m}"),
            Error::Missing(m) => write!(f, "required Vulkan capability missing: {m}"),
            Error::Guard(m) => write!(f, "GPU guard refused: {m}"),
            Error::VramBudget {
                requested,
                usage,
                budget,
                margin,
            } => write!(
                f,
                "allocating {} MiB would exceed the WDDM VRAM budget (usage {} MiB + request > budget {} MiB - margin {} MiB); \
                 refusing instead of spilling to shared memory",
                requested / MIB,
                usage / MIB,
                budget / MIB,
                margin / MIB
            ),
            Error::Invalid(m) => write!(f, "invalid argument: {m}"),
            Error::Timeout { millis } => write!(f, "GPU submission did not complete within {millis} ms"),
        }
    }
}

impl std::error::Error for Error {}

/// Attach the Vulkan entry-point name to a raw `vk::Result`.
pub(crate) trait VkContext<T> {
    fn vk(self, call: &'static str) -> Result<T>;
}

impl<T> VkContext<T> for std::result::Result<T, vk::Result> {
    fn vk(self, call: &'static str) -> Result<T> {
        self.map_err(|result| Error::Vk { call, result })
    }
}
