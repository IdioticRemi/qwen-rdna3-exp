//! `qx-gguf`: GGUF v3 reader for metadata, tensor tables and (split) models.
//!
//! Metadata, tensor tables and bounded reads use safe `std::fs`. Model-sized weights use
//! [`MappedModel`] (zero-copy mmap); `src/mmap.rs` is the only place this crate uses `unsafe`.
//!
//! Every [`GgufFile`] is validated on open: tensor payloads must be aligned, non-overlapping, sized
//! exactly by the ggml type table, and inside the file. A wrong type-table entry therefore fails
//! loudly on the real model instead of silently misreading weights.

mod mmap;
mod types;

pub use mmap::{MappedModel, MappedTensor};
pub use types::GgmlType;

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMS: u32 = 4;
const MAX_STRING: u64 = 1 << 30;
const MAX_ARRAY: u64 = 1 << 32;
const MAX_TENSORS: u64 = 1 << 20;

#[derive(Debug)]
pub enum Error {
    Io { path: PathBuf, source: io::Error },
    Format { path: PathBuf, msg: String },
    Missing(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Format { path, msg } => write!(f, "{}: malformed GGUF: {msg}", path.display()),
            Error::Missing(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// A GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// Any integer type widened to `u64` (negative values are rejected).
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v.into()),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Short human-readable rendering (arrays are summarised).
    pub fn summary(&self) -> String {
        match self {
            Value::String(s) if s.len() > 80 => {
                format!("{:?}… ({} bytes)", &s[..s.floor_char_boundary(80)], s.len())
            }
            Value::String(s) => format!("{s:?}"),
            Value::Array(a) if a.len() > 8 => format!("[{} items: {}, …]", a.len(), a[0].summary()),
            Value::Array(a) => format!(
                "[{}]",
                a.iter().map(Value::summary).collect::<Vec<_>>().join(", ")
            ),
            other => format!("{other:?}"),
        }
    }
}

/// One tensor entry from a GGUF tensor table.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// ggml `ne` (dimension 0 is the fastest-varying); 1..=4 entries.
    pub ne: Vec<u64>,
    pub ty: GgmlType,
    /// Offset relative to the start of the file's data section.
    pub offset: u64,
    /// Payload size computed from `ne` and the type table.
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.ne.iter().product()
    }
}

/// One parsed `.gguf` file.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute file offset of the data section.
    pub data_offset: u64,
    pub file_size: u64,
}

struct Reader<R> {
    inner: R,
    path: PathBuf,
    pos: u64,
}

impl<R: Read> Reader<R> {
    fn bad<T>(&self, msg: impl Into<String>) -> Result<T> {
        Err(Error::Format {
            path: self.path.clone(),
            msg: format!("{} (at byte {})", msg.into(), self.pos),
        })
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.inner.read_exact(&mut b).map_err(|source| Error::Io {
            path: self.path.clone(),
            source,
        })?;
        self.pos += N as u64;
        Ok(b)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return self.bad(format!("string length {len} too large"));
        }
        let Ok(len) = usize::try_from(len) else {
            return self.bad(format!("string length {len} exceeds address space"));
        };
        let mut buf = vec![0u8; len];
        self.inner.read_exact(&mut buf).map_err(|source| Error::Io {
            path: self.path.clone(),
            source,
        })?;
        self.pos += len as u64;
        match String::from_utf8(buf) {
            Ok(s) => Ok(s),
            Err(_) => self.bad("string is not valid UTF-8"),
        }
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()?.cast_signed()),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()?.cast_signed()),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()?.cast_signed()),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => match self.u8()? {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => return self.bad(format!("bool byte {b}")),
            },
            8 => Value::String(self.string()?),
            9 => {
                if depth > 0 {
                    return self.bad("nested arrays are not supported");
                }
                let elem = self.u32()?;
                let count = self.u64()?;
                if count > MAX_ARRAY {
                    return self.bad(format!("array length {count} too large"));
                }
                let mut v = Vec::with_capacity(count.min(1 << 20) as usize);
                for _ in 0..count {
                    v.push(self.value(elem, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()?.cast_signed()),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => return self.bad(format!("unknown metadata value type {other}")),
        })
    }
}

impl GgufFile {
    /// Parse and validate the header, metadata and tensor table of `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let io_err = |source| Error::Io {
            path: path.clone(),
            source,
        };
        let file = File::open(&path).map_err(io_err)?;
        let file_size = file.metadata().map_err(io_err)?.len();
        let mut r = Reader {
            inner: BufReader::with_capacity(1 << 20, file),
            path: path.clone(),
            pos: 0,
        };

        let magic = r.u32()?;
        if magic != GGUF_MAGIC {
            return r.bad(format!("bad magic {magic:#010x}"));
        }
        let version = r.u32()?;
        if version != 3 {
            return r.bad(format!("unsupported GGUF version {version} (need 3)"));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;
        if n_tensors > MAX_TENSORS {
            return r.bad(format!("{n_tensors} tensors is implausible"));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            let value = r.value(ty, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                return r.bad(format!("duplicate metadata key {key}"));
            }
        }

        // n_tensors <= MAX_TENSORS (checked above), so this capacity always fits.
        let mut tensors = Vec::with_capacity(usize::try_from(n_tensors).unwrap_or(0));
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return r.bad(format!("tensor {name}: {n_dims} dims"));
            }
            let mut ne = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                ne.push(r.u64()?);
            }
            let raw_ty = r.u32()?;
            let Some(ty) = GgmlType::from_id(raw_ty) else {
                return r.bad(format!("tensor {name}: unknown ggml type {raw_ty}"));
            };
            let offset = r.u64()?;
            let Some(nbytes) = ty.row_bytes(&ne) else {
                return r.bad(format!(
                    "tensor {name}: ne[0]={} not a multiple of {} block size {}",
                    ne[0],
                    ty.name(),
                    ty.block_size()
                ));
            };
            tensors.push(TensorInfo {
                name,
                ne,
                ty,
                offset,
                nbytes,
            });
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => match v.as_u64() {
                Some(a) if a.is_power_of_two() => a,
                _ => return r.bad(format!("bad general.alignment {v:?}")),
            },
        };
        let data_offset = r.pos.next_multiple_of(alignment);
        let gguf = Self {
            path,
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_size,
        };
        gguf.validate()?;
        Ok(gguf)
    }

    fn validate(&self) -> Result<()> {
        let bad = |msg: String| {
            Err(Error::Format {
                path: self.path.clone(),
                msg,
            })
        };
        let mut by_offset: Vec<&TensorInfo> = self.tensors.iter().collect();
        by_offset.sort_by_key(|t| t.offset);
        let mut names = std::collections::HashSet::new();
        for (i, t) in by_offset.iter().enumerate() {
            if !names.insert(t.name.as_str()) {
                return bad(format!("duplicate tensor name {}", t.name));
            }
            if t.offset % self.alignment != 0 {
                return bad(format!(
                    "tensor {} offset {} not {}-aligned",
                    t.name, t.offset, self.alignment
                ));
            }
            let end = t.offset + t.nbytes;
            let next = by_offset
                .get(i + 1)
                .map_or(self.file_size - self.data_offset, |n| n.offset);
            if end > next {
                return bad(format!(
                    "tensor {} ({} {:?}, {} bytes at {}) overlaps the next payload at {} \
                     — type-table size for {} is wrong or the file is truncated",
                    t.name,
                    t.ty.name(),
                    t.ne,
                    t.nbytes,
                    t.offset,
                    next,
                    t.ty.name()
                ));
            }
            if next - end >= self.alignment && i + 1 < by_offset.len() {
                return bad(format!(
                    "gap of {} bytes after tensor {} ({}) — type-table size for {} is likely wrong",
                    next - end,
                    t.name,
                    t.ty.name(),
                    t.ty.name()
                ));
            }
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Read a tensor's raw payload bytes (bounded by `max_bytes` to avoid accidental 2 GiB reads).
    pub fn read_tensor_bytes(&self, t: &TensorInfo, max_bytes: u64) -> Result<Vec<u8>> {
        if t.nbytes > max_bytes {
            return Err(Error::Missing(format!(
                "tensor {} is {} bytes (> limit {max_bytes}); use the mmap path",
                t.name, t.nbytes
            )));
        }
        let io_err = |source| Error::Io {
            path: self.path.clone(),
            source,
        };
        let mut f = File::open(&self.path).map_err(io_err)?;
        f.seek(SeekFrom::Start(self.data_offset + t.offset))
            .map_err(io_err)?;
        let len = usize::try_from(t.nbytes)
            .map_err(|_| Error::Missing(format!("tensor {} too large for this platform", t.name)))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(io_err)?;
        Ok(buf)
    }
}

/// A model made of one or more GGUF shards (`*-00001-of-0000N.gguf`).
#[derive(Debug, Clone)]
pub struct Model {
    pub shards: Vec<GgufFile>,
}

impl Model {
    /// Open `path`; if it is shard 1 of N (`split.count`), open the sibling shards too.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let first = GgufFile::open(path.as_ref())?;
        let count = first.get("split.count").and_then(Value::as_u64).unwrap_or(1);
        let mut shards = vec![first];
        if count > 1 {
            let name = path
                .as_ref()
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            let marker = format!("-00001-of-{count:05}");
            let Some(at) = name.find(&marker) else {
                return Err(Error::Missing(format!(
                    "{name}: split.count={count} but name lacks `{marker}`"
                )));
            };
            for i in 2..=count {
                let sibling = format!(
                    "{}-{i:05}-of-{count:05}{}",
                    &name[..at],
                    &name[at + marker.len()..]
                );
                shards.push(GgufFile::open(path.as_ref().with_file_name(sibling))?);
            }
        }
        Ok(Self { shards })
    }

    /// Metadata is read from shard 1.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.shards[0].get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(Value::as_str)
    }

    /// `<arch>.<key>` as an integer, e.g. `arch_u64("block_count")`.
    pub fn arch_u64(&self, key: &str) -> Option<u64> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.{key}")).and_then(Value::as_u64)
    }

    /// Find a tensor in any shard.
    pub fn tensor(&self, name: &str) -> Option<(&GgufFile, &TensorInfo)> {
        self.shards.iter().find_map(|s| s.tensor(name).map(|t| (s, t)))
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&GgufFile, &TensorInfo)> {
        self.shards
            .iter()
            .flat_map(|s| s.tensors.iter().map(move |t| (s, t)))
    }
}

#[cfg(test)]
mod tests;
