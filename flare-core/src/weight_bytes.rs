//! Immutable byte storage for packed (quantized) weights.
//!
//! [`WeightBytes`] is either an owned buffer or a range borrowed from a shared
//! byte source, such as a memory-mapped GGUF file. Borrowing lets native hosts
//! serve quantized weights straight from the page cache instead of copying
//! them into heap allocations, which roughly halves resident memory.
//!
//! Every kernel reads packed weights with byte-granular loads (scales are
//! decoded with `from_le_bytes`), so a borrowed range has no alignment
//! requirement.
use std::{fmt, ops::Deref, sync::Arc};

/// A shared, read-only source of weight bytes (for example a memory map).
pub type ByteSource = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// Packed weight bytes: owned, or a cheap view into a shared [`ByteSource`].
///
/// Clones share storage. Dereferences to `[u8]`.
#[derive(Clone)]
pub struct WeightBytes {
    storage: Storage,
    start: usize,
    len: usize,
}

#[derive(Clone)]
enum Storage {
    Owned(Arc<Vec<u8>>),
    Borrowed(ByteSource),
}

impl Storage {
    #[inline]
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Borrowed(source) => (**source).as_ref(),
        }
    }
}

impl WeightBytes {
    /// Borrow `source[start..start + len]`, or `None` if the range is out of
    /// bounds. The source stays alive as long as any view does.
    pub fn shared(source: ByteSource, start: usize, len: usize) -> Option<Self> {
        let end = start.checked_add(len)?;
        if end > (*source).as_ref().len() {
            return None;
        }
        Some(Self {
            storage: Storage::Borrowed(source),
            start,
            len,
        })
    }

    /// True if these bytes are a view into a borrowed source (for example a
    /// memory map) rather than a heap buffer.
    pub fn is_borrowed(&self) -> bool {
        matches!(self.storage, Storage::Borrowed(_))
    }

    /// Mutable access. Borrowed or shared bytes are first copied into a
    /// private buffer (copy-on-write); the source is never written.
    pub fn make_mut(&mut self) -> &mut [u8] {
        let unique = match &mut self.storage {
            Storage::Owned(bytes) => Arc::get_mut(bytes).is_some(),
            Storage::Borrowed(_) => false,
        };
        if !unique {
            *self = self.to_vec().into();
        }
        match &mut self.storage {
            Storage::Owned(bytes) => {
                let bytes = Arc::get_mut(bytes).expect("weight buffer is uniquely owned");
                &mut bytes[self.start..self.start + self.len]
            }
            Storage::Borrowed(_) => unreachable!("copy-on-write produced an owned buffer"),
        }
    }
}

impl Deref for WeightBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.storage.bytes()[self.start..self.start + self.len]
    }
}

impl AsRef<[u8]> for WeightBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl From<Vec<u8>> for WeightBytes {
    fn from(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        Self {
            storage: Storage::Owned(Arc::new(bytes)),
            start: 0,
            len,
        }
    }
}

impl Default for WeightBytes {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl fmt::Debug for WeightBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightBytes")
            .field("len", &self.len)
            .field("borrowed", &self.is_borrowed())
            .finish()
    }
}

impl PartialEq for WeightBytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl PartialEq<[u8]> for WeightBytes {
    fn eq(&self, other: &[u8]) -> bool {
        **self == *other
    }
}

impl PartialEq<Vec<u8>> for WeightBytes {
    fn eq(&self, other: &Vec<u8>) -> bool {
        **self == **other
    }
}

impl FromIterator<u8> for WeightBytes {
    fn from_iter<I: IntoIterator<Item = u8>>(iter: I) -> Self {
        iter.into_iter().collect::<Vec<u8>>().into()
    }
}
