//! GGUF tensor quantization types (mirror `enum ggml_type`).
//!
//! Only types tezllm can currently *lay out* (block sizes) are listed with real
//! numbers; the rest parse fine but report [`GgufError::UnsupportedType`] when
//! their size is needed. Kernel support lives in `tezllm-hip`.

use crate::{GgufError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(non_camel_case_types)] // variant names mirror the ggml_type enum
pub enum GGUFType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
}

impl GGUFType {
    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            40 => Self::NVFP4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            43 => Self::F8_E4M3,
            other => return Err(GgufError::UnsupportedType(other)),
        })
    }

    pub fn name(self) -> &'static str {
        use GGUFType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q8_1 => "Q8_1",
            Q2_K => "Q2_K",
            Q3_K => "Q3_K",
            Q4_K => "Q4_K",
            Q5_K => "Q5_K",
            Q6_K => "Q6_K",
            Q8_K => "Q8_K",
            IQ2_XXS => "IQ2_XXS",
            IQ2_XS => "IQ2_XS",
            IQ3_XXS => "IQ3_XXS",
            IQ1_S => "IQ1_S",
            IQ4_NL => "IQ4_NL",
            IQ3_S => "IQ3_S",
            IQ2_S => "IQ2_S",
            IQ4_XS => "IQ4_XS",
            I8 => "I8",
            I16 => "I16",
            I32 => "I32",
            I64 => "I64",
            F64 => "F64",
            IQ1_M => "IQ1_M",
            BF16 => "BF16",
            TQ1_0 => "TQ1_0",
            TQ2_0 => "TQ2_0",
            MXFP4 => "MXFP4",
            NVFP4 => "NVFP4",
            Q1_0 => "Q1_0",
            Q2_0 => "Q2_0",
            F8_E4M3 => "F8_E4M3",
        }
    }

    /// Values per quantization block (1 for plain types).
    pub fn block_size(self) -> u64 {
        use GGUFType::*;
        match self {
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | I8 => 32,
            Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | Q8_K | IQ2_XXS | IQ2_XS | IQ3_XXS | IQ4_XS => 256,
            IQ1_S | IQ1_M => 256,
            // IQ4_NL is a 32-value non-linear 4-bit block (ggml QK4_NL=32):
            // fp16 `d` + 16 packed-nibble bytes = 18 B (4.5 bpw). Not 256 —
            // that undercounts every IQ4_NL tensor 8x (e.g. Qwen4's
            // per_layer_token_embd: 11.5 GiB, not 1.4 GiB).
            IQ4_NL => 32,
            IQ3_S | IQ2_S => 256,
            _ => 1,
        }
    }

    /// Bytes per quantization block, or per element for plain types.
    ///
    /// Returns `None` for types whose layout tezllm does not implement yet.
    pub fn block_bytes(self) -> Option<u64> {
        use GGUFType::*;
        Some(match self {
            F32 => 4,
            F64 => 8,
            F16 | BF16 | I16 => 2,
            I32 => 4,
            I64 => 8,
            I8 => 32,
            F8_E4M3 => 32,
            Q4_0 => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q8_1 => 40, // f32 d + f16 s + 32 qs, padded
            Q2_K => 84,
            Q3_K => 110,
            Q4_K => 144,
            Q5_K => 176,
            Q6_K => 210,
            Q8_K => 512,  // not really used as a storage type; placeholder
            IQ2_XXS => 66,
            IQ2_XS => 74,
            IQ3_XXS => 96,
            IQ1_S => 50,
            IQ4_NL => 18,
            IQ3_S => 96,
            IQ2_S => 74,
            IQ4_XS => 74,
            IQ1_M => 56,
            TQ1_0 | TQ2_0 | MXFP4 | NVFP4 | Q1_0 | Q2_0 => return None,
        })
    }

    /// Total bytes for `n_elements` values of this type.
    pub fn nbytes(self, n_elements: u64) -> Result<u64> {
        let bs = self.block_bytes().ok_or(GgufError::UnsupportedType(self as u32))?;
        if self.block_size() == 1 {
            Ok(n_elements * bs)
        } else {
            if n_elements % self.block_size() != 0 {
                return Err(GgufError::Invalid(
                    "quantized tensor length not a multiple of block size",
                ));
            }
            Ok(n_elements / self.block_size() * bs)
        }
    }

    pub fn is_quantized(self) -> bool {
        self.block_size() > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes_match_gguf_specs() {
        // 4.5 bpw, 8.5 bpw, 4.5/6.5 bpw K-quants — the numbers everyone argues about.
        assert_eq!(GGUFType::Q4_0.block_bytes(), Some(18));
        assert_eq!(GGUFType::Q8_0.block_bytes(), Some(34));
        assert_eq!(GGUFType::Q4_K.block_bytes(), Some(144));
        assert_eq!(GGUFType::Q4_K.nbytes(2560).unwrap(), 10 * 144);
        assert_eq!(GGUFType::F16.nbytes(100).unwrap(), 200);
        assert_eq!(GGUFType::from_u32(12).unwrap(), GGUFType::Q4_K);
        assert!(GGUFType::from_u32(999).is_err());
    }

    #[test]
    fn iq4_nl_is_32_value_block_not_256() {
        // IQ4_NL (ggml QK4_NL=32): 18 B per 32 values = 4.5 bpw. Regression
        // guard for the 8x undercount that broke Qwen4's IQ4_NL tensors.
        assert_eq!(GGUFType::IQ4_NL.block_size(), 32);
        assert_eq!(GGUFType::IQ4_NL.block_bytes(), Some(18));
        // Qwen4-35B token_embd: 248320x2048 IQ4_NL -> 286,064,640 B.
        assert_eq!(GGUFType::IQ4_NL.nbytes(248320 * 2048).unwrap(), 286_064_640);
        // Qwen4-35B per_layer_token_embd: 160003584x128 -> fills the 11.5 GiB
        // second GGUF part (11,520,258,048 B + header).
        assert_eq!(
            GGUFType::IQ4_NL.nbytes(160003584 * 128).unwrap(),
            11_520_258_048
        );
    }
}