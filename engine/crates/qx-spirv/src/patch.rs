//! SPIR-V rewrites the llama.cpp fork applies at pipeline creation, reproduced at build time so
//! the shipped binary is exactly what the fork hands to the driver.
//!
//! `ggml_vk_create_pipeline_func` (ggml-vulkan.cpp) inserts FP16 float controls into **every**
//! module when the device reports `shaderRoundingModeRTEFloat16` /
//! `shaderDenormPreserveFloat16`. Both are true on gfx1100 (AMD Windows driver), so every engine
//! kernel gets them; `qx-vk` refuses devices that lack either property.

const OP_EXTENSION: u32 = 10;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_EXECUTION_MODE_ID: u32 = 331;
const CAP_DENORM_PRESERVE: u32 = 4464;
const CAP_ROUNDING_MODE_RTE: u32 = 4467;
const EXEC_DENORM_PRESERVE: u32 = 4459;
const EXEC_ROUNDING_MODE_RTE: u32 = 4462;
const FLOAT_CONTROLS_EXT: &str = "SPV_KHR_float_controls";

fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, u32, &[u32])> {
    let mut pos = 5;
    std::iter::from_fn(move || {
        let head = *words.get(pos)?;
        let len = (head >> 16) as usize;
        if len == 0 || pos + len > words.len() {
            return None;
        }
        let at = pos;
        pos += len;
        Some((at, head & 0xffff, &words[at + 1..at + len]))
    })
}

fn string_operand(operands: &[u32]) -> String {
    let bytes: Vec<u8> = operands.iter().flat_map(|w| w.to_le_bytes()).collect();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Insert `RoundingModeRTE 16` + `DenormPreserve 16` (capabilities, `SPV_KHR_float_controls`,
/// execution modes) exactly as `ggml_vk_create_pipeline_func` does. Items already present are
/// not duplicated. Returns `true` if the module changed.
pub fn add_fp16_float_controls(words: &mut Vec<u32>) -> Result<bool, String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("not a SPIR-V module".into());
    }
    // Same scan as ggml: insertion points after the last capability / extension / entry point /
    // execution mode, stopping at the first other instruction after the entry point.
    let (mut cap_at, mut ext_at, mut exec_at) = (5, 5, 5);
    let mut entry = 0u32;
    let mut has_cap = [false; 2]; // [RTE, DenormPreserve]
    let mut has_ext = false;
    let mut has_mode = [false; 2];
    for (at, op, args) in instructions(words) {
        let end = at + 1 + args.len();
        match op {
            OP_CAPABILITY => {
                cap_at = end;
                ext_at = end;
                has_cap[0] |= args.first() == Some(&CAP_ROUNDING_MODE_RTE);
                has_cap[1] |= args.first() == Some(&CAP_DENORM_PRESERVE);
            }
            OP_EXTENSION => {
                ext_at = end;
                has_ext |= string_operand(args) == FLOAT_CONTROLS_EXT;
            }
            OP_ENTRY_POINT => {
                if entry != 0 {
                    return Err("more than one entry point".into());
                }
                entry = *args.get(1).ok_or("truncated OpEntryPoint")?;
                exec_at = end;
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                exec_at = end;
                if args.first() == Some(&entry) && args.get(2) == Some(&16) {
                    has_mode[0] |= args.get(1) == Some(&EXEC_ROUNDING_MODE_RTE);
                    has_mode[1] |= args.get(1) == Some(&EXEC_DENORM_PRESERVE);
                }
            }
            _ if entry != 0 => break,
            _ => {}
        }
    }
    if entry == 0 {
        return Err("no OpEntryPoint".into());
    }
    let before = words.len();
    // Insert from the latest position first so earlier indices stay valid (ggml's order:
    // RTE mode, then DenormPreserve mode at the same point; extension; RTE cap, DP cap).
    if !has_mode[0] {
        words.splice(
            exec_at..exec_at,
            [(4 << 16) | OP_EXECUTION_MODE, entry, EXEC_ROUNDING_MODE_RTE, 16],
        );
    }
    if !has_mode[1] {
        words.splice(
            exec_at..exec_at,
            [(4 << 16) | OP_EXECUTION_MODE, entry, EXEC_DENORM_PRESERVE, 16],
        );
    }
    if !has_ext {
        let mut bytes = FLOAT_CONTROLS_EXT.as_bytes().to_vec();
        bytes.resize((bytes.len() + 4) / 4 * 4, 0);
        let text: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let len = u32::try_from(text.len() + 1).map_err(|_| "extension too long")?;
        words.splice(
            ext_at..ext_at,
            std::iter::once((len << 16) | OP_EXTENSION).chain(text),
        );
    }
    if !has_cap[0] {
        words.splice(cap_at..cap_at, [(2 << 16) | OP_CAPABILITY, CAP_ROUNDING_MODE_RTE]);
    }
    if !has_cap[1] {
        words.splice(cap_at..cap_at, [(2 << 16) | OP_CAPABILITY, CAP_DENORM_PRESERVE]);
    }
    Ok(words.len() != before)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Header, `OpCapability Shader`, `OpMemoryModel`, `OpEntryPoint GLCompute %4 "main"`,
    /// `OpExecutionMode %4 LocalSize 1 1 1`, `OpName`.
    #[rustfmt::skip]
    fn module() -> Vec<u32> {
        let main = u32::from_le_bytes(*b"main");
        vec![
            0x0723_0203, 0x0001_0600, 0, 10, 0,
            (2 << 16) | OP_CAPABILITY, 1,
            (3 << 16) | 14, 0, 1,
            (5 << 16) | OP_ENTRY_POINT, 5, 4, main, 0,
            (6 << 16) | OP_EXECUTION_MODE, 4, 17, 1, 1, 1,
            (3 << 16) | 5, 4, main,
        ]
    }

    #[test]
    fn inserts_in_ggml_order_and_is_idempotent() {
        let mut w = module();
        assert!(add_fp16_float_controls(&mut w).unwrap());
        let ops: Vec<(u32, Vec<u32>)> = instructions(&w).map(|(_, op, a)| (op, a.to_vec())).collect();
        assert_eq!(ops[0], (OP_CAPABILITY, vec![1]));
        assert_eq!(ops[1], (OP_CAPABILITY, vec![CAP_DENORM_PRESERVE]));
        assert_eq!(ops[2], (OP_CAPABILITY, vec![CAP_ROUNDING_MODE_RTE]));
        assert_eq!(ops[3].0, OP_EXTENSION);
        assert_eq!(string_operand(&ops[3].1), FLOAT_CONTROLS_EXT);
        assert_eq!(ops[4].0, 14);
        assert_eq!(ops[5].0, OP_ENTRY_POINT);
        assert_eq!(ops[6], (OP_EXECUTION_MODE, vec![4, 17, 1, 1, 1]));
        assert_eq!(ops[7], (OP_EXECUTION_MODE, vec![4, EXEC_DENORM_PRESERVE, 16]));
        assert_eq!(ops[8], (OP_EXECUTION_MODE, vec![4, EXEC_ROUNDING_MODE_RTE, 16]));
        assert_eq!(ops[9].0, 5);
        let once = w.clone();
        assert!(!add_fp16_float_controls(&mut w).unwrap());
        assert_eq!(w, once);
    }
}
