//! GGUF v3 container reader for tezllm.
//!
//! Features:
//! - Parses header, metadata KV pairs and tensor infos (all value types, incl. arrays).
//! - `mmap`s tensor data lazily; tensors are zero-copy slices into the mapping.
//! - Multi-part (split) files: pass all parts in order; each part is parsed
//!   independently and tensors record which part + offset they live in.
//!
//! Not supported (yet): big-endian files, compressed tensor data, quant types
//! without a known block layout (see [`GGUFType::block_bytes`]).

mod quant;
mod value;

pub use quant::GGUFType;
pub use value::{strings, GgufValue};

use std::{collections::HashMap, fs::File, path::Path};

use memmap2::Mmap;

const MAGIC: u32 = 0x46554747; // "GGUF"
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad GGUF magic {0:#010x} in {1:?} (expected {MAGIC:#010x})")]
    BadMagic(u32, String),
    #[error("unsupported GGUF version {0} in {1:?}")]
    UnsupportedVersion(u32, String),
    #[error("unexpected end of file in {0:?}")]
    UnexpectedEof(String),
    #[error("tensor '{0}' not found")]
    UnknownTensor(String),
    #[error("metadata key '{0}' not found")]
    UnknownKey(String),
    #[error("unsupported quantization type {0}")]
    UnsupportedType(u32),
    #[error("invalid file: {0}")]
    Invalid(&'static str),
    #[error("tensor '{name}': data at {offset:#x}..{end:#x} exceeds part size {size:#x}")]
    TensorOutOfRange { name: String, offset: u64, end: u64, size: u64 },
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// One tensor's location and layout.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions exactly as stored in the file (GGUF order: fastest-varying first).
    pub dims: Vec<u64>,
    /// Logical shape, outermost dimension first (e.g. `[out_features, in_features]`).
    pub shape: Vec<u64>,
    pub dtype: GGUFType,
    /// Index of the split part this tensor lives in.
    pub part: usize,
    /// Byte offset from the start of that part's tensor-data section.
    pub offset: u64,
    pub n_elements: u64,
}

impl TensorInfo {
    /// Total bytes of tensor data.
    pub fn nbytes(&self) -> Result<u64> {
        self.dtype.nbytes(self.n_elements)
    }

    /// For 2-D matrices: `(rows, cols)` in logical order.
    pub fn rows_cols(&self) -> Result<(u64, u64)> {
        match self.shape.len() {
            2 => Ok((self.shape[0], self.shape[1])),
            1 => Ok((1, self.shape[0])),
            n => Err(GgufError::Invalid(match n {
                0 => "tensor has no dimensions",
                _ => "expected a 1-D or 2-D tensor",
            })),
        }
    }
}

/// An open GGUF model: one or more split parts, mmap'd.
pub struct GgufFile {
    parts: Vec<Mmap>,
    /// Start of the tensor-data section in each part.
    data_start: Vec<u64>,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    pub alignment: u64,
}

impl GgufFile {
    /// Open one or more GGUF parts (a single-file model is just a 1-element slice).
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let mut parts = Vec::with_capacity(paths.len());
        let mut data_start = Vec::with_capacity(paths.len());
        let mut metadata: HashMap<String, GgufValue> = HashMap::new();
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut alignment = DEFAULT_ALIGNMENT;

        for (pi, path) in paths.iter().enumerate() {
            let path = path.as_ref();
            let label = path.display().to_string();
            let file = File::open(path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let mut r = Reader::new(&mmap, &label);

            let magic = r.u32()?;
            if magic != MAGIC {
                return Err(GgufError::BadMagic(magic, label));
            }
            let version = r.u32()?;
            if !(2..=3).contains(&version) {
                return Err(GgufError::UnsupportedVersion(version, label));
            }
            let n_tensors = r.u64()?;
            let n_kv = r.u64()?;

            for _ in 0..n_kv {
                let key = r.string()?;
                let vt = r.u32()?;
                let val = read_value(&mut r, vt)?;
                if key == "general.alignment" {
                    if let Some(a) = val.as_u64() {
                        alignment = a;
                    }
                }
                // First part wins; later parts may repeat metadata.
                metadata.entry(key).or_insert(val);
            }

            for _ in 0..n_tensors {
                let name = r.string()?;
                let n_dims = r.u32()?;
                if n_dims > 8 {
                    return Err(GgufError::Invalid("tensor with implausible rank"));
                }
                let mut dims = Vec::with_capacity(n_dims as usize);
                for _ in 0..n_dims {
                    dims.push(r.u64()?);
                }
                let dtype = GGUFType::from_u32(r.u32()?)?;
                let offset = r.u64()?;
                let n_elements: u64 = dims.iter().product();
                // GGUF stores dims fastest-varying first; logical shape reverses that.
                let mut shape = dims.clone();
                shape.reverse();
                tensors.push(TensorInfo {
                    name,
                    dims,
                    shape,
                    dtype,
                    part: pi,
                    offset,
                    n_elements,
                });
            }

            // Tensor data begins at the next `alignment`-multiple after the infos.
            let ds = align_offset(r.pos() as u64, alignment);
            if ds > mmap.len() as u64 {
                return Err(GgufError::Invalid("data section beyond end of file"));
            }
            data_start.push(ds);
            parts.push(mmap);
        }

        let mut index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }

        Ok(Self {
            parts,
            data_start,
            metadata,
            tensors,
            index,
            alignment,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name).ok_or_else(|| GgufError::UnknownTensor(name.to_string()))
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    /// Zero-copy slice of a tensor's data.
    pub fn tensor_data(&self, t: &TensorInfo) -> Result<&[u8]> {
        let mmap = &self.parts[t.part];
        let start = self.data_start[t.part] + t.offset;
        let n = t.nbytes()?;
        let end = start.checked_add(n).ok_or(GgufError::Invalid("tensor size overflow"))?;
        if end > mmap.len() as u64 {
            return Err(GgufError::TensorOutOfRange {
                name: t.name.clone(),
                offset: start,
                end,
                size: mmap.len() as u64,
            });
        }
        Ok(&mmap[start as usize..end as usize])
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn meta_array(&self, key: &str) -> Option<&[GgufValue]> {
        self.metadata.get(key).and_then(|v| v.as_array())
    }

    /// `general.architecture`, e.g. "qwen3".
    pub fn architecture(&self) -> Option<&str> {
        self.meta_str("general.architecture")
    }

    pub fn n_parts(&self) -> usize {
        self.parts.len()
    }

    /// Total size of all tensor data (for logging / placement decisions).
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .filter_map(|t| t.nbytes().ok())
            .sum()
    }
}

fn align_offset(offset: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return offset;
    }
    offset + (alignment - (offset % alignment)) % alignment
}

/// Sequential little-endian reader over an mmap'd part.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    label: &'a str,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8], label: &'a str) -> Self {
        Self { buf, pos: 0, label }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(GgufError::UnexpectedEof(self.label.into()))?;
        if end > self.buf.len() {
            return Err(GgufError::UnexpectedEof(self.label.into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        // Guard against corrupt lengths before allocating.
        if n > self.buf.len() as u64 {
            return Err(GgufError::UnexpectedEof(self.label.into()));
        }
        let s = self.take(n as usize)?;
        String::from_utf8(s.to_vec())
            .map_err(|_| GgufError::Invalid("metadata string is not valid UTF-8"))
    }
}

fn read_value(r: &mut Reader, t: u32) -> Result<GgufValue> {
    Ok(match t {
        0 => GgufValue::U8(r.take(1)?[0]),
        1 => GgufValue::I8(r.take(1)?[0] as i8),
        2 => GgufValue::U16(u16::from_le_bytes(r.take(2)?.try_into().unwrap())),
        3 => GgufValue::I16(i16::from_le_bytes(r.take(2)?.try_into().unwrap())),
        4 => GgufValue::U32(r.u32()?),
        5 => GgufValue::I32(r.u32()? as i32),
        6 => GgufValue::F32(r.f32()?),
        7 => GgufValue::Bool(r.take(1)?[0] != 0),
        8 => GgufValue::Str(r.string()?),
        9 => {
            let et = r.u32()?;
            let n = r.u64()?;
            // Refuse absurd counts up front; real arrays are bounded by file size.
            if n > r.buf.len() as u64 {
                return Err(GgufError::UnexpectedEof(r.label.into()));
            }
            let mut v = Vec::with_capacity(n.min(1 << 24) as usize);
            for _ in 0..n {
                v.push(read_value(r, et)?);
            }
            GgufValue::Array(v)
        }
        10 => GgufValue::U64(r.u64()?),
        11 => GgufValue::I64(r.u64()? as i64),
        12 => GgufValue::F64(r.f64()?),
        other => return Err(GgufError::UnsupportedType(other)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_math() {
        assert_eq!(align_offset(0, 32), 0);
        assert_eq!(align_offset(1, 32), 32);
        assert_eq!(align_offset(32, 32), 32);
        assert_eq!(align_offset(33, 32), 64);
    }

    #[test]
    fn dims_are_stored_fastest_first() {
        // Hand-built minimal GGUF: one 2-D F16 tensor with dims [4, 8] in file
        // order. Logical shape must come out outermost-first: [8, 4].
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        // tensor info
        buf.extend_from_slice(&5u64.to_le_bytes());
        buf.extend_from_slice(b"tok.w");
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&4u64.to_le_bytes()); // dim (fastest-varying)
        buf.extend_from_slice(&8u64.to_le_bytes()); // dim
        buf.extend_from_slice(&1u32.to_le_bytes()); // F16
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset
        // pad to alignment 32
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&[0u8; 4 * 8 * 2]); // 32 elements of F16

        let dir = std::env::temp_dir().join("tezllm_gguf_test_dims.gguf");
        std::fs::write(&dir, &buf).unwrap();
        let f = GgufFile::open(std::slice::from_ref(&dir)).unwrap();
        let t = f.tensor("tok.w").unwrap();
        assert_eq!(t.dims, vec![4, 8]);
        assert_eq!(t.shape, vec![8, 4]);
        assert_eq!(t.nbytes().unwrap(), 64);
        std::fs::remove_file(&dir).ok();
    }
}