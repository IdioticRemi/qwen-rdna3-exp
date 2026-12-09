//! Memory-mapped, zero-copy tensor access for model-sized weights.
//!
//! This module holds the **only** `unsafe` code in `qx-gguf`: one `memmap2::Mmap::map` call.
//!
//! Soundness argument: a mapping is only UB-free if the file cannot change while mapped. Each shard
//! is opened read-only with `share_mode(FILE_SHARE_READ)`, and that `File` handle is kept alive
//! next to its mapping. While the handle exists, Windows refuses any other open of the file for
//! writing or deleting (sharing violation), so the mapped bytes are immutable for the lifetime of
//! [`MappedModel`].
#![allow(unsafe_code)]

use crate::{Error, GgufFile, Model, Result, TensorInfo};
use memmap2::Mmap;
use std::fs::{File, OpenOptions};
use std::os::windows::fs::OpenOptionsExt;

/// `FILE_SHARE_READ`: other processes may read, but not write or delete, while we hold the handle.
const FILE_SHARE_READ: u32 = 0x0000_0001;

struct Shard {
    map: Mmap,
    /// Held only to keep the write-denying share lock (see module docs).
    _file: File,
}

/// A (split) model with every shard mapped read-only.
pub struct MappedModel {
    model: Model,
    shards: Vec<Shard>,
}

impl std::fmt::Debug for MappedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedModel")
            .field("shards", &self.shards.len())
            .finish_non_exhaustive()
    }
}

/// Borrowed view of one tensor's payload inside the mapping.
#[derive(Debug, Clone, Copy)]
pub struct MappedTensor<'a> {
    pub info: &'a TensorInfo,
    pub bytes: &'a [u8],
}

fn map_shard(g: &GgufFile) -> Result<Shard> {
    let io_err = |source| Error::Io {
        path: g.path.clone(),
        source,
    };
    let file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(&g.path)
        .map_err(io_err)?;
    let len = file.metadata().map_err(io_err)?.len();
    if len != g.file_size {
        return Err(Error::Format {
            path: g.path.clone(),
            msg: format!(
                "file changed size since the header was parsed ({} -> {len})",
                g.file_size
            ),
        });
    }
    // SAFETY: `file` was opened read-only with share mode FILE_SHARE_READ and is stored next to
    // the mapping for its whole lifetime, so no process can write, truncate or delete the file
    // while it is mapped (Windows returns a sharing violation). The mapping is read-only and
    // only ever exposed as `&[u8]`.
    let map = unsafe { Mmap::map(&file) }.map_err(io_err)?;
    Ok(Shard { map, _file: file })
}

impl MappedModel {
    /// Parse every shard (validating the tensor table) and map it read-only.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let model = Model::open(path)?;
        let shards = model.shards.iter().map(map_shard).collect::<Result<Vec<_>>>()?;
        Ok(Self { model, shards })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Zero-copy payload of `name`, from whichever shard holds it.
    pub fn tensor(&self, name: &str) -> Option<MappedTensor<'_>> {
        self.model.shards.iter().zip(&self.shards).find_map(|(g, s)| {
            let info = g.tensor(name)?;
            let start = usize::try_from(g.data_offset + info.offset).ok()?;
            let end = start.checked_add(usize::try_from(info.nbytes).ok()?)?;
            Some(MappedTensor {
                info,
                bytes: s.map.get(start..end)?,
            })
        })
    }

    /// Like [`Self::tensor`] but with a readable error.
    pub fn require(&self, name: &str) -> Result<MappedTensor<'_>> {
        self.tensor(name)
            .ok_or_else(|| Error::Missing(format!("tensor {name} not found in model")))
    }
}

impl<'a> MappedTensor<'a> {
    /// Bytes of one `ne[0]` row.
    pub fn row_bytes(&self) -> usize {
        // Validated at open: ne[0] is a whole number of blocks and nbytes = row_bytes * rows.
        usize::try_from(self.info.ty.row_bytes(&self.info.ne[..1]).unwrap_or(0)).unwrap_or(0)
    }

    /// Number of `ne[0]` rows (product of `ne[1..]`).
    pub fn n_rows(&self) -> usize {
        self.bytes.len().checked_div(self.row_bytes()).unwrap_or(0)
    }

    /// Raw bytes of row `i` (rows are counted across all higher dimensions).
    pub fn row(&self, i: usize) -> Option<&'a [u8]> {
        let rb = self.row_bytes();
        self.bytes.get(i.checked_mul(rb)?..(i + 1).checked_mul(rb)?)
    }

    /// The 2-D slice `[ne0, ne1]` at index `i2` of a 3-D tensor (e.g. one expert of `ffn_*_exps`).
    pub fn matrix(&self, i2: usize) -> Option<&'a [u8]> {
        let per = self
            .row_bytes()
            .checked_mul(usize::try_from(*self.info.ne.get(1)?).ok()?)?;
        self.bytes.get(i2.checked_mul(per)?..(i2 + 1).checked_mul(per)?)
    }
}
