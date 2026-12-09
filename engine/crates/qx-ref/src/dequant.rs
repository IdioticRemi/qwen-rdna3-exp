//! CPU reference for the fork's `dequantize_row_*` routines in `ggml-quants.c`.
//! Block fields follow the little-endian `ggml-common.h` layouts.

use core::fmt;
use half::f16;

/// Supported ggml element types and their on-disk block layouts.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QType {
    /// One little-endian IEEE binary32 value.
    F32 = 0,
    /// One little-endian IEEE binary16 value.
    F16 = 1,
    /// 32 values: `d` (f16), then 16 bytes of quants biased by 8.
    /// Low nibbles give the first 16 values, high nibbles give the next 16.
    Q4_0 = 2,
    /// 32 values: `d` (f16), then 32 signed i8 quants in element order.
    Q8_0 = 8,
    /// 256 values: `d` and `dmin` (f16 each), 12 bytes holding eight pairs of
    /// unsigned 6-bit scale/min codes, then 128 bytes of 4-bit quants. Each
    /// 32-byte run holds two groups of 32 values in its low/high nibbles.
    Q4K = 12,
    /// 256 values: the `Q4K` header, 32 bytes holding the fifth quant bit
    /// (one bit per group of 32 in each byte), then 128 bytes of low nibbles
    /// in `Q4K` order.
    Q5K = 13,
    /// 256 values: 128 low-nibble bytes, 64 upper-two-bit bytes, 16 signed i8
    /// scales (one per 16 values), then `d` (f16). Each half of the quant
    /// payload packs four groups of 32 values. The quants are biased by 32.
    Q6K = 14,
    /// 32 values: `d` (f16), then 16 bytes of indices into the IQ4 table.
    /// Low nibbles give the first 16 indices, high nibbles give the next 16.
    Iq4Nl = 20,
    /// 256 values: `d` (f16), the high two bits of eight group scales (u16),
    /// four bytes of low scale nibbles, then eight 16-byte groups of IQ4 table
    /// indices in `Iq4Nl` order. Each 6-bit scale is biased by 32.
    Iq4Xs = 23,
    /// One little-endian bfloat16 value.
    Bf16 = 30,
}

impl QType {
    /// Resolve a supported ggml type ID.
    pub const fn from_ggml_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::Iq4Nl,
            23 => Self::Iq4Xs,
            30 => Self::Bf16,
            _ => return None,
        })
    }

    pub const fn ggml_id(self) -> u32 {
        self as u32
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }
}

/// The source and destination lengths must describe the same number of whole blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DequantError {
    pub ty: QType,
    pub src_bytes: usize,
    pub dst_elems: usize,
}

impl fmt::Display for DequantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?}: {} source bytes and {} destination elements must cover the same number of blocks ({} bytes, {} elements per block)",
            self.ty,
            self.src_bytes,
            self.dst_elems,
            self.ty.block_bytes(),
            self.ty.block_elems(),
        )
    }
}

impl std::error::Error for DequantError {}

/// Decode one row into caller-provided `f32` storage.
///
/// Blocks are read in order without padding. A pair of empty slices is a valid
/// empty row. Arithmetic follows ggml in `f32` and preserves signed zeros.
/// NaN payloads after arithmetic on non-finite quant scales are platform-dependent.
///
/// # Errors
/// Returns [`DequantError`] before writing output if either length ends in a
/// partial block or the lengths describe different numbers of blocks.
pub fn dequantize_row(ty: QType, src: &[u8], dst: &mut [f32]) -> Result<(), DequantError> {
    let bytes = ty.block_bytes();
    let elems = ty.block_elems();
    if !src.len().is_multiple_of(bytes)
        || !dst.len().is_multiple_of(elems)
        || src.len() / bytes != dst.len() / elems
    {
        return Err(DequantError {
            ty,
            src_bytes: src.len(),
            dst_elems: dst.len(),
        });
    }

    for (block, out) in src.chunks_exact(bytes).zip(dst.chunks_exact_mut(elems)) {
        match ty {
            QType::F32 => out[0] = f32::from_le_bytes([block[0], block[1], block[2], block[3]]),
            QType::F16 => out[0] = read_f16(block),
            QType::Bf16 => out[0] = f32::from_bits(u32::from(read_u16(block)) << 16),
            QType::Q4_0 => dequant_q4_0(block, out),
            QType::Q8_0 => dequant_q8_0(block, out),
            QType::Q4K => dequant_k_affine(block, None, &block[16..], out),
            QType::Q5K => dequant_k_affine(block, Some(&block[16..48]), &block[48..], out),
            QType::Q6K => dequant_q6_k(block, out),
            QType::Iq4Nl => dequant_iq4_group(read_f16(block), &block[2..], out),
            QType::Iq4Xs => dequant_iq4_xs(block, out),
        }
    }
    Ok(())
}

fn read_u16(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn read_f16(bytes: &[u8]) -> f32 {
    // The software conversion quiets signaling NaNs and preserves their sign and payload,
    // as ggml's scalar IEEE conversion does.
    f16::from_bits(read_u16(bytes)).to_f32_const()
}

fn dequant_q4_0(block: &[u8], out: &mut [f32]) {
    let d = read_f16(block);
    for (lane, &packed) in block[2..].iter().enumerate() {
        let low = i16::from(packed & 0x0f) - 8;
        let high = i16::from(packed >> 4) - 8;
        out[lane] = f32::from(low) * d;
        out[lane + 16] = f32::from(high) * d;
    }
}

fn dequant_q8_0(block: &[u8], out: &mut [f32]) {
    let d = read_f16(block);
    for (value, &quant) in out.iter_mut().zip(&block[2..]) {
        *value = f32::from(i8::from_ne_bytes([quant])) * d;
    }
}

// Matches get_scale_min_k4: groups 0..4 get six low bits from separate bytes.
// For groups 4..8 the low nibbles share a byte and the high bits use the
// otherwise-unused top two bits of the bytes for groups 0..4.
fn scale_min_k4(group: usize, codes: &[u8]) -> (u8, u8) {
    if group < 4 {
        (codes[group] & 63, codes[group + 4] & 63)
    } else {
        let packed = codes[group + 4];
        let scale = (packed & 0x0f) | ((codes[group - 4] >> 6) << 4);
        let min = (packed >> 4) | ((codes[group] >> 6) << 4);
        (scale, min)
    }
}

fn dequant_k_affine(header: &[u8], high: Option<&[u8]>, low: &[u8], out: &mut [f32]) {
    let d = read_f16(header);
    let dmin = read_f16(&header[2..]);
    let (groups, _) = out.as_chunks_mut::<32>();
    for (group, values) in groups.iter_mut().enumerate() {
        let (scale, min) = scale_min_k4(group, &header[4..16]);
        let group_scale = d * f32::from(scale);
        let group_min = dmin * f32::from(min);
        let packed = &low[32 * (group / 2)..][..32];
        for (lane, (value, &byte)) in values.iter_mut().zip(packed).enumerate() {
            let nibble = (byte >> (4 * (group % 2))) & 0x0f;
            let fifth_bit = high.map_or(0, |bits| ((bits[lane] >> group) & 1) << 4);
            *value = group_scale * f32::from(nibble | fifth_bit) - group_min;
        }
    }
}

fn dequant_q6_k(block: &[u8], out: &mut [f32]) {
    let d = read_f16(&block[208..]);
    let low = &block[..128];
    let high = &block[128..192];
    let scales = &block[192..208];
    let (halves, _) = out.as_chunks_mut::<128>();
    for (half, values) in halves.iter_mut().enumerate() {
        let (groups, _) = values.as_chunks_mut::<32>();
        for (group, values) in groups.iter_mut().enumerate() {
            let low_offset = half * 64 + (group % 2) * 32;
            for (lane, value) in values.iter_mut().enumerate() {
                let nibble = (low[low_offset + lane] >> (4 * (group / 2))) & 0x0f;
                let upper = (high[half * 32 + lane] >> (2 * group)) & 3;
                let quant = i16::from(nibble | (upper << 4)) - 32;
                let scale = i8::from_ne_bytes([scales[half * 8 + group * 2 + lane / 16]]);
                *value = (d * f32::from(scale)) * f32::from(quant);
            }
        }
    }
}

// ggml's kvalues_iq4nl table, shared by IQ4_NL and IQ4_XS.
const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn dequant_iq4_group(d: f32, packed: &[u8], out: &mut [f32]) {
    for (lane, &byte) in packed.iter().enumerate() {
        out[lane] = d * f32::from(IQ4_VALUES[usize::from(byte & 0x0f)]);
        out[lane + 16] = d * f32::from(IQ4_VALUES[usize::from(byte >> 4)]);
    }
}

fn dequant_iq4_xs(block: &[u8], out: &mut [f32]) {
    let d = read_f16(block);
    let high = read_u16(&block[2..]);
    let low = &block[4..8];
    let (packed_groups, _) = block[8..].as_chunks::<16>();
    let (groups, _) = out.as_chunks_mut::<32>();
    for (group, (packed, values)) in packed_groups.iter().zip(groups).enumerate() {
        let nibble = (low[group / 2] >> (4 * (group % 2))) & 0x0f;
        let upper = (high >> (2 * group)) & 3;
        let scale = f32::from(u16::from(nibble) | (upper << 4)) - 32.0;
        dequant_iq4_group(d * scale, packed, values);
    }
}
