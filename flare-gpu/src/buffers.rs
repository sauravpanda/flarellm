// On non-WASM targets the pool uses `Mutex<HashMap<...>>` to store idle buffers.
// On WASM the pool is a no-op: `wgpu::Buffer` contains an internal `RefCell` in
// the WebGPU backend which makes it `!Send`, so we cannot store it across "yields"
// in a `Mutex`.  WASM is single-threaded, so the allocation overhead is also much
// lower than on native, and the no-op path keeps the code safe.
#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;

use wgpu::util::DeviceExt;

/// Maximum number of idle buffers kept per (usage, size) slot.
/// Limits peak GPU memory from accumulating freed buffers.
#[cfg(not(target_arch = "wasm32"))]
const MAX_POOL_DEPTH: usize = 4;

// ---------------------------------------------------------------------------
// Buffer pool — avoids allocating new GPU buffers on every matvec call
// ---------------------------------------------------------------------------

/// A pool of reusable wgpu buffers keyed by their byte size.
///
/// During LLM decode, the same buffer sizes are requested on every token step.
/// Without pooling, each `matvec` call allocates 5 new GPU buffers and
/// destroys them after readback — each allocation takes ~1–2 ms of wgpu
/// overhead.  With pooling the first decode step pays that cost; every
/// subsequent step reuses the pre-allocated buffers from cache.
///
/// **Native targets**: buffers are cached per-size using `Mutex<HashMap>`.
///
/// **WASM target**: the pool is a no-op — `wgpu::Buffer` is `!Send` on the
/// WebGPU backend (it contains an internal `RefCell`), so it cannot be held
/// in a `Mutex` across an async yield point.  WASM is single-threaded so the
/// allocation overhead is lower, making no-op pooling an acceptable trade-off.
///
/// Safety: `Mutex` gives interior mutability so `BufferPool` can be owned
/// by `WebGpuBackend` and used through `&self` (matching the `ComputeBackend`
/// trait signature, which requires `Send + Sync`).  All GPU work is
/// synchronously polled before buffers are returned to the pool, so there
/// are no logical races — each buffer is fully idle before re-entry.
pub struct BufferPool {
    #[cfg(not(target_arch = "wasm32"))]
    storage: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
    #[cfg(not(target_arch = "wasm32"))]
    output: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
    #[cfg(not(target_arch = "wasm32"))]
    staging: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
    #[cfg(not(target_arch = "wasm32"))]
    uniform: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
}

impl BufferPool {
    pub fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            storage: Mutex::new(HashMap::new()),
            #[cfg(not(target_arch = "wasm32"))]
            output: Mutex::new(HashMap::new()),
            #[cfg(not(target_arch = "wasm32"))]
            staging: Mutex::new(HashMap::new()),
            #[cfg(not(target_arch = "wasm32"))]
            uniform: Mutex::new(HashMap::new()),
        }
    }

    // --- Storage buffers (STORAGE | COPY_DST) ---

    /// Get a storage buffer of `data.len()` bytes, uploading `data` to it.
    /// Returns a pooled buffer if one of the right size is available, otherwise
    /// allocates a new one.
    pub fn get_storage(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
    ) -> wgpu::Buffer {
        let size = data.len() as u64;
        let buf = self.pop_storage(device, size);
        queue.write_buffer(&buf, 0, data);
        buf
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn pop_storage(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        self.storage
            .lock()
            .expect("buffer pool mutex poisoned")
            .entry(size)
            .or_default()
            .pop()
            .unwrap_or_else(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pool:storage"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
    }

    #[cfg(target_arch = "wasm32")]
    fn pop_storage(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool:storage"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Return a storage buffer to the pool for reuse.
    pub fn return_storage(&self, buf: wgpu::Buffer) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let size = buf.size();
            let mut pool = self.storage.lock().expect("buffer pool mutex poisoned");
            let slot = pool.entry(size).or_default();
            if slot.len() < MAX_POOL_DEPTH {
                slot.push(buf);
                return;
            }
        }
        drop(buf);
    }

    // --- Output buffers (STORAGE | COPY_SRC) ---

    /// Get an output-only storage buffer of `size` bytes.
    /// No data upload — the GPU shader will write to it.
    pub fn get_output(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        #[cfg(not(target_arch = "wasm32"))]
        {
            return self
                .output
                .lock()
                .expect("buffer pool mutex poisoned")
                .entry(size)
                .or_default()
                .pop()
                .unwrap_or_else(|| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("pool:output"),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    })
                });
        }
        #[cfg(target_arch = "wasm32")]
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool:output"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Return an output buffer to the pool.
    pub fn return_output(&self, buf: wgpu::Buffer) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let size = buf.size();
            let mut pool = self.output.lock().expect("buffer pool mutex poisoned");
            let slot = pool.entry(size).or_default();
            if slot.len() < MAX_POOL_DEPTH {
                slot.push(buf);
                return;
            }
        }
        drop(buf);
    }

    // --- Staging buffers (MAP_READ | COPY_DST) ---

    /// Get a CPU-readable staging buffer of `size` bytes.
    pub fn get_staging(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        #[cfg(not(target_arch = "wasm32"))]
        {
            return self
                .staging
                .lock()
                .expect("buffer pool mutex poisoned")
                .entry(size)
                .or_default()
                .pop()
                .unwrap_or_else(|| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("pool:staging"),
                        size,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                });
        }
        #[cfg(target_arch = "wasm32")]
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool:staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Return a staging buffer to the pool.
    pub fn return_staging(&self, buf: wgpu::Buffer) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let size = buf.size();
            let mut pool = self.staging.lock().expect("buffer pool mutex poisoned");
            let slot = pool.entry(size).or_default();
            if slot.len() < MAX_POOL_DEPTH {
                slot.push(buf);
                return;
            }
        }
        drop(buf);
    }

    // --- Uniform buffers (UNIFORM | COPY_DST) ---

    /// Get a uniform buffer, uploading `data` to it.
    pub fn get_uniform(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
    ) -> wgpu::Buffer {
        let size = data.len() as u64;
        let buf = self.pop_uniform(device, size);
        queue.write_buffer(&buf, 0, data);
        buf
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn pop_uniform(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        self.uniform
            .lock()
            .expect("buffer pool mutex poisoned")
            .entry(size)
            .or_default()
            .pop()
            .unwrap_or_else(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pool:uniform"),
                    size,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
    }

    #[cfg(target_arch = "wasm32")]
    fn pop_uniform(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool:uniform"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Return a uniform buffer to the pool.
    pub fn return_uniform(&self, buf: wgpu::Buffer) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let size = buf.size();
            let mut pool = self.uniform.lock().expect("buffer pool mutex poisoned");
            let slot = pool.entry(size).or_default();
            if slot.len() < MAX_POOL_DEPTH {
                slot.push(buf);
                return;
            }
        }
        drop(buf);
    }
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Legacy one-shot helpers (used in tests and benchmarks)
// ---------------------------------------------------------------------------

/// Create a GPU storage buffer from CPU data.
pub fn create_storage_buffer(device: &wgpu::Device, label: &str, data: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

/// Create an empty GPU storage buffer for output.
pub fn create_output_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Create a uniform buffer for shader parameters.
pub fn create_uniform_buffer(device: &wgpu::Device, label: &str, data: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

/// Create a staging buffer for reading back GPU results to CPU.
pub fn create_staging_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

// ---------------------------------------------------------------------------
// Per-submit uniform arena
// ---------------------------------------------------------------------------

/// Bytes per arena chunk: 256 slots at the default 256-byte offset alignment.
const ARENA_CHUNK_BYTES: u64 = 64 * 1024;

/// A uniform slot handed out by [`UniformArena::push`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformSlot {
    chunk: usize,
    offset: u64,
    size: u64,
}

/// Distinct uniform storage for every dispatch recorded into one submit.
///
/// `queue.write_buffer` is applied before *all* commands of the next submit,
/// so a buffer that is rewritten while recording a single encoder holds only
/// its last value for every dispatch bound to it. Pooled uniforms must
/// therefore never be recycled until the encoder is submitted. The arena
/// gives each dispatch its own aligned slot in a few persistent chunk
/// buffers and uploads them with one write per chunk right before submit.
///
/// Reusing the chunks on the next token is safe: writes queued after a
/// submit are ordered after that submit's commands.
///
/// The arena also makes the bind groups, because every one of them ends in a
/// slot. Decoding records the same dispatches for each token, so with
/// [`UniformArena::keep_bind_groups`] the n-th bind group of a submit is taken
/// from the submit before, if it binds exactly the same buffers.
pub struct UniformArena {
    align: u64,
    chunks: Vec<wgpu::Buffer>,
    /// CPU copy of each chunk's slots for the current submit.
    data: Vec<Vec<u8>>,
    used: usize,
    kept: Vec<KeptBindGroup>,
    /// Position in `kept` of the next bind group; `None` when not keeping them.
    next_kept: Option<usize>,
}

/// A bind group and what it was made of. This keeps the buffers alive.
struct KeptBindGroup {
    layout: wgpu::BindGroupLayout,
    buffers: Vec<(wgpu::Buffer, u64, Option<wgpu::BufferSize>)>,
    bind_group: wgpu::BindGroup,
}

impl KeptBindGroup {
    fn matches(
        &self,
        layout: &wgpu::BindGroupLayout,
        bindings: &[wgpu::BufferBinding<'_>],
    ) -> bool {
        self.layout == *layout
            && self.buffers.len() == bindings.len()
            && self
                .buffers
                .iter()
                .zip(bindings)
                .all(|((buffer, offset, size), binding)| {
                    buffer == binding.buffer && *offset == binding.offset && *size == binding.size
                })
    }
}

impl UniformArena {
    /// `align` must be the device's `min_uniform_buffer_offset_alignment`.
    pub fn new(align: u32) -> Self {
        Self {
            align: u64::from(align.max(1)),
            chunks: Vec::new(),
            data: Vec::new(),
            used: 0,
            kept: Vec::new(),
            next_kept: None,
        }
    }

    /// Start recording a new submit; slots from the previous one are reused.
    pub fn reset(&mut self) {
        for d in &mut self.data[..self.used] {
            d.clear();
        }
        self.used = 0;
        self.next_kept = None;
    }

    /// Reuse and keep the bind groups of the submit that [`Self::reset`] just
    /// started. Only for submits whose buffers outlive them.
    pub fn keep_bind_groups(&mut self) {
        self.next_kept = Some(0);
    }

    /// Drop the kept bind groups, and with them their hold on the buffers.
    pub fn forget_bind_groups(&mut self) {
        self.kept.clear();
        self.next_kept = None;
    }

    /// Bind group with `resources` at bindings 0.. and `slot` after them.
    pub fn bind_group(
        &mut self,
        device: &wgpu::Device,
        label: &'static str,
        layout: &wgpu::BindGroupLayout,
        resources: &[wgpu::BufferBinding<'_>],
        slot: UniformSlot,
    ) -> wgpu::BindGroup {
        let uniform = wgpu::BufferBinding {
            buffer: &self.chunks[slot.chunk],
            offset: slot.offset,
            size: wgpu::BufferSize::new(slot.size),
        };
        let bindings: Vec<_> = resources.iter().cloned().chain([uniform]).collect();
        if let Some(kept) = self.next_kept.and_then(|at| self.kept.get(at)) {
            if kept.matches(layout, &bindings) {
                self.next_kept = self.next_kept.map(|at| at + 1);
                return kept.bind_group.clone();
            }
        }
        let entries: Vec<_> = (0..)
            .zip(&bindings)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(buffer.clone()),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        });
        if let Some(at) = self.next_kept {
            // From here on the submit differs from the one before.
            self.kept.truncate(at);
            self.kept.push(KeptBindGroup {
                layout: layout.clone(),
                buffers: bindings
                    .iter()
                    .map(|b| (b.buffer.clone(), b.offset, b.size))
                    .collect(),
                bind_group: bind_group.clone(),
            });
            self.next_kept = Some(at + 1);
        }
        bind_group
    }

    /// Reserve a slot holding `bytes` (at most one chunk).
    pub fn push(&mut self, device: &wgpu::Device, bytes: &[u8]) -> UniformSlot {
        let size = bytes.len() as u64;
        debug_assert!(size > 0 && size <= ARENA_CHUNK_BYTES);
        if self.used > 0 {
            let chunk = self.used - 1;
            let offset = (self.data[chunk].len() as u64).div_ceil(self.align) * self.align;
            if offset + size <= ARENA_CHUNK_BYTES {
                return self.write(chunk, offset, bytes);
            }
        }
        if self.used == self.chunks.len() {
            self.chunks
                .push(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("uniform_arena"),
                    size: ARENA_CHUNK_BYTES,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.data.push(Vec::new());
        }
        self.used += 1;
        self.write(self.used - 1, 0, bytes)
    }

    fn write(&mut self, chunk: usize, offset: u64, bytes: &[u8]) -> UniformSlot {
        let data = &mut self.data[chunk];
        data.resize(offset as usize, 0);
        data.extend_from_slice(bytes);
        UniformSlot {
            chunk,
            offset,
            size: bytes.len() as u64,
        }
    }

    /// Bind-group resource for `slot`.
    pub fn binding(&self, slot: UniformSlot) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.chunks[slot.chunk],
            offset: slot.offset,
            size: wgpu::BufferSize::new(slot.size),
        })
    }

    /// Queue the uploads for every slot. Call once, right before submit.
    pub fn upload(&self, queue: &wgpu::Queue) {
        for (buf, data) in self.chunks.iter().zip(&self.data[..self.used]) {
            // write_buffer requires a multiple of 4 bytes; params are u32/f32.
            queue.write_buffer(buf, 0, data);
        }
    }
}
