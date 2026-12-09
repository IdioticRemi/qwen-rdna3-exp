//! The ggml type table (ids, names, block sizes, block byte sizes), mirroring
//! `llama.cpp/ggml/include/ggml.h` + `ggml/src/ggml.c` `type_traits` of the fork.

/// A ggml tensor element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgmlType(u32);

/// `(id, name, block_size, type_size)`. Removed ids (4, 5, 31..=33, 36..=38) are absent.
const TABLE: &[(u32, &str, u64, u64)] = &[
    (0, "f32", 1, 4),
    (1, "f16", 1, 2),
    (2, "q4_0", 32, 18),
    (3, "q4_1", 32, 20),
    (6, "q5_0", 32, 22),
    (7, "q5_1", 32, 24),
    (8, "q8_0", 32, 34),
    (9, "q8_1", 32, 36),
    (10, "q2_K", 256, 84),
    (11, "q3_K", 256, 110),
    (12, "q4_K", 256, 144),
    (13, "q5_K", 256, 176),
    (14, "q6_K", 256, 210),
    (15, "q8_K", 256, 292),
    (16, "iq2_xxs", 256, 66),
    (17, "iq2_xs", 256, 74),
    (18, "iq3_xxs", 256, 98),
    (19, "iq1_s", 256, 50),
    (20, "iq4_nl", 32, 18),
    (21, "iq3_s", 256, 110),
    (22, "iq2_s", 256, 82),
    (23, "iq4_xs", 256, 136),
    (24, "i8", 1, 1),
    (25, "i16", 1, 2),
    (26, "i32", 1, 4),
    (27, "i64", 1, 8),
    (28, "f64", 1, 8),
    (29, "iq1_m", 256, 56),
    (30, "bf16", 1, 2),
    (34, "tq1_0", 256, 54),
    (35, "tq2_0", 256, 66),
    (39, "mxfp4", 32, 17),
    (40, "nvfp4", 64, 36),
    (41, "q1_0", 128, 18),
    (42, "q2_0", 64, 18),
    (43, "f8_e4m3", 1, 1),
];

impl GgmlType {
    pub const F32: Self = Self(0);
    pub const F16: Self = Self(1);
    pub const Q4_0: Self = Self(2);
    pub const Q8_0: Self = Self(8);
    pub const Q5_K: Self = Self(13);
    pub const Q6_K: Self = Self(14);
    pub const IQ4_XS: Self = Self(23);
    pub const I32: Self = Self(26);
    pub const BF16: Self = Self(30);

    fn entry(self) -> &'static (u32, &'static str, u64, u64) {
        TABLE
            .iter()
            .find(|e| e.0 == self.0)
            .expect("GgmlType only constructed from TABLE ids")
    }

    pub fn from_id(id: u32) -> Option<Self> {
        TABLE.iter().any(|e| e.0 == id).then_some(Self(id))
    }

    /// Accepts ggml's `ggml_type_name` spelling (e.g. `"q8_0"`, `"q6_K"`), case-insensitively.
    pub fn from_name(name: &str) -> Option<Self> {
        TABLE
            .iter()
            .find(|e| e.1.eq_ignore_ascii_case(name))
            .map(|e| Self(e.0))
    }

    pub fn id(self) -> u32 {
        self.0
    }

    /// `ggml_type_name` spelling.
    pub fn name(self) -> &'static str {
        self.entry().1
    }

    /// Elements per block.
    pub fn block_size(self) -> u64 {
        self.entry().2
    }

    /// Bytes per block.
    pub fn type_size(self) -> u64 {
        self.entry().3
    }

    pub fn is_quantized(self) -> bool {
        self.block_size() > 1
    }

    /// Bytes of a contiguous tensor with shape `ne`, or `None` if `ne[0]` is not a whole number of blocks.
    pub fn row_bytes(self, ne: &[u64]) -> Option<u64> {
        let first = *ne.first()?;
        if first % self.block_size() != 0 {
            return None;
        }
        let rows: u64 = ne[1..].iter().product();
        Some(first / self.block_size() * self.type_size() * rows)
    }
}
