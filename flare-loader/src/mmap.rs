//! Read-only memory maps of model files (native targets only).
//!
//! Mapping a GGUF lets packed weights be used in place: the OS pages them in
//! from the file on first use and can drop them again under memory pressure,
//! because clean file-backed pages are never written to swap. On iOS this
//! memory also does not count toward an app's dirty-memory (jetsam) limit.
//! The browser build has no file system and keeps the copying loader.
use std::{fs::File, io, path::Path, sync::Arc};

use flare_core::model::ByteSource;

use crate::gguf::{GgufError, GgufFile};

/// A whole file mapped read-only into memory.
pub struct MappedFile {
    map: memmap2::Mmap,
}

impl MappedFile {
    /// Map `path` read-only.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the map is read-only and private to this process. Mapping is
        // `unsafe` because another process could truncate or rewrite the file
        // underneath us; model files are treated as immutable for the life of
        // the engine (apps keep them in their own container), which is the
        // same contract llama.cpp and other mmap-based runtimes rely on.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { map })
    }

    /// Length of the mapped file in bytes.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// True for an empty file.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

impl AsRef<[u8]> for MappedFile {
    fn as_ref(&self) -> &[u8] {
        &self.map
    }
}

/// Map a GGUF file and parse its header. Pass the returned source to
/// [`crate::weights::load_model_weights_zero_copy`].
pub fn open_gguf(path: impl AsRef<Path>) -> Result<(GgufFile, ByteSource), GgufError> {
    let source: ByteSource = Arc::new(MappedFile::open(path)?);
    let gguf = GgufFile::parse_header(&mut io::Cursor::new((*source).as_ref()))?;
    Ok((gguf, source))
}
