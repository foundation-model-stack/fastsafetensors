Overview
=========

# Features

Fastsafetensors introduces three major features to optimize model loading performance:
1. Batched, lazy tensor instantiation.
2. GPU offloading for sharding, type conversions, and device pointer alignment.
3. GPU Direct Storage enablement for file loading from storage to GPU memory.

A major design difference from the original safetensors file loader is that fastsafetensors does *NOT* use `mmap`.
The original loader loads tensors on demand from memory-mapped files,
but unfortunately, it cannot fully utilize high-throughput I/O such as NVMe SSDs.
Therefore, we asynchronously transfer files in parallel to saturate storage throughput.
The loader then lazily instantiates tensors in GPU device memory with DLPack.

Another design change is to offload sharding and other tensor manipulations to GPUs.
The original loader provides slicing for sharding in user programs before copying to device memory. However, it incurs high CPU usage for host memory accesses.
Therefore, we introduce special APIs to run sharding with `torch.distributed` collective operations such as `broadcast` and `scatter`.
The offloading is also applied to other tensor manipulations such as type conversions.

The above two designs can be naturally extended to utilize device-to-device data transfers with GPU Direct Storage.
The technology helps minimize copy overheads from NVMe SSDs to GPU memory by bypassing host CPU and memory.

# Basic API usage

`SafeTensorsFileLoader` is a low-level entrypoint. To use it, pass either `SingleGroup()` for simple inference or `ProcessGroup()` (from `torch.distributed`) for tensor-parallel inference. The loader supports both CPU and CUDA devices, with optional GPU Direct Storage (GDS) support. You can specify the device and GDS settings using the `device` and `nogds` arguments, respectively. If GDS turns out to be unavailable at runtime (e.g., file handle registration fails), the loader logs a warning and falls back to the bounce-buffer (`nogds`) path instead of failing; you can also set `nogds=True` explicitly to skip GDS initialization. For more information on enabling GDS, please refer to the NVIDIA documentation.

The nogds reader keeps a fixed set of workers for the loader's lifetime. Each
worker alternates two bounce buffers and GPU streams to overlap `pread` with
host-to-device copies. `bbuf_size_kb` is the total host buffer budget, rounded
to whole KiB per slot and divided across `max_threads` workers and their two
buffers. For example, 8 workers and `bbuf_size_kb=256*1024` provide sixteen
16 MiB slots. Closing the loader drains outstanding copies and releases its
workers, streams and host buffers.

The nogds and unified-memory copiers prefer `O_DIRECT` on platforms that expose
the flag, except on known network filesystems, where buffered I/O preserves
kernel readahead and client caching. The nogds copier also reads RAM-backed
filesystems (tmpfs, ramfs) buffered, since its bounce buffers gain nothing from
bypassing a page cache that is the storage itself. It also reads ZFS buffered:
OpenZFS 2.3 and later serve a direct read one whole record at a time without
data prefetch, so a read smaller than the recordsize or not aligned to it
fetches every record it touches in full and demand-reads the partial edge
records through the ARC as well. With `recordsize=1M` the nogds copier's
default 512 KiB pieces read 3 to 4x the payload from disk and load 2 to 3x
slower than buffered; at the 128K default they still read 1.3x and load 25%
slower. On OpenZFS before 2.3, or a dataset with `direct=disabled`, the two
paths are equivalent. The unified-memory copier keeps direct reads on ZFS: its
16 MiB pieces loaded twice as fast as its mmap fallback there. The GDS copier
chooses `O_DIRECT` from the CUDA version; FGDS always uses it. Set
`FASTSAFETENSORS_ODIRECT=0` to opt into buffered reads, or
`FASTSAFETENSORS_ODIRECT=1` to prefer direct I/O regardless of filesystem type
(the `EINVAL` fallback below still applies); the one switch covers the nogds
and unified-memory copiers. Filesystem selection follows symlinks to the
checkpoint's actual location. The selection does not probe whether the file
accepts `O_DIRECT`. When a filesystem rejects it with `EINVAL`, the nogds
copier warns once and continues buffered: a rejected open is retried without
the flag, and a rejected read clears the flag on the descriptor and retries,
so a filesystem outside the lists does not fail a load that buffered I/O
would have completed. Other read failures on an `O_DIRECT` descriptor name
the flag and the `FASTSAFETENSORS_ODIRECT=0` switch in their error message.

When the nogds copier reads a checkpoint on a network filesystem with
`O_DIRECT` (so only with `FASTSAFETENSORS_ODIRECT=1`, since network
filesystems read buffered by default), it changes two defaults, chosen from
the first file it opens. Each worker reads through its own descriptor: the
Linux NFS client takes and drops a reference on a lock context, kept per open
file and process, for every page of a direct read, so 16 workers sharing the
copier's descriptor contend on one refcount. A worker reopens the file through
`/proc/self/fd` the first time it reads a request (`dup()` would share the
open file description); the descriptor closes with the request, and a failed
reopen falls back to the shared one. The bounce buffer also grows from 16 MiB
to 256 MiB of pinned host memory, so with 16 workers each read is 8 MiB
instead of 512 KiB and fewer round trips are needed. On NFS over RDMA
(200 Gb/s HDR, kernel 5.15), one process loading a 141 GB checkpoint through
`ParallelLoader` with its default arguments went from 9.6-10.2 GB/s to
19.5-21.4 GB/s and used about a quarter of the CPU; eight processes went from
21.8 to 23.7 GB/s. Each change alone stops short: per-worker descriptors with
512 KiB reads reached about 16 GB/s, and 8-16 MiB reads through a shared
descriptor 10-12 GB/s. An explicit `bbuf_size_kb` is kept, and
`FASTSAFETENSORS_FD_PER_THREAD=1` or `=0` forces the descriptors on or off for
any filesystem. Local filesystems keep no per-page lock context and keep the
previous defaults. The descriptors apply when the nogds copier does not use
mmap and are not available on Windows.

## DMA-BUF copier (io_uring)

The DMA-BUF copier reads a checkpoint from NVMe straight into GPU memory
without a host bounce buffer and without cuFile. It allocates the device
memory for a shard, exports it as a DMA-BUF (the Linux handle for sharing a
device buffer between drivers), registers that DMA-BUF with io_uring as a
fixed buffer bound to the checkpoint's file descriptor, and issues
`IORING_OP_READ_FIXED` for the 4 KiB-aligned superset of the tensor data. The
NVMe controller then writes into GPU memory directly, and tensors are views
into that memory as with the `gds` copier. Compared with `nogds`, which reads
into pinned host memory and then copies to the GPU, no payload byte crosses
host memory.

Select it with `copier_type="dmabuf"` on `SafeTensorsFileLoader`,
`ParallelLoader` or `fastsafe_open`, or with `copier_type: dmabuf` in the
loader config.

It needs:

- a kernel with io_uring DMA-BUF registered buffers,
  [merged in Linux 7.4](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=ed02f4f7ad9b5dabae2118e642cbbafe7dc9bb62).
  Linux 7.4 supports raw block devices on PCIe NVMe. Reading
  XFS files also needs the
  [XFS RFC](https://lore.kernel.org/all/20261016091919.971295-1-anuj1072538@gmail.com/).
  ext4 support is only in the
  [2026-11-06-dmabuf-io-async-release](https://git.kernel.org/pub/scm/linux/kernel/git/mcgrof/linux.git/log/?h=2026-11-06-dmabuf-io-async-release)
  test branch, which has the series, the XFS RFC, ext4 support and other
  DMA-BUF patches. The file must accept `O_DIRECT`;
- a GPU whose driver can export device memory as a DMA-BUF:
  `hsa_amd_portable_export_dmabuf` on ROCm, or `cuMemGetHandleForAddressRange`
  on an NVIDIA GPU that reports `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED`.

**GeForce GPUs and GPUs older than Turing cannot use this copier.**
On GeForce GPUs the driver reports
`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED = 0`, even with the open kernel
modules and resizable BAR enabled, and `cuMemGetHandleForAddressRange`
returns `CUDA_ERROR_NOT_SUPPORTED` (801). This was seen on an RTX 4090 and an
RTX 3050 Laptop GPU. The copier reads the attribute when the loader is
built, so on such a GPU the loader selects `nogds` at once and the warning
gives that reason. GPUs older than Turing have no open kernel module
support, and a Tesla V100S on the 580 driver also reports 0. An A100 with
the open kernel modules reports the attribute and loads through this copier.

**An unsupported file system is refused at registration, not at read
time.** The kernel sets up DMA-BUF I/O for the file when the buffer is
registered with io_uring. A checkpoint on a file system or block device
without DMA-BUF I/O support, NFS for example, is refused there with
`EOPNOTSUPP`. The copier then reads that file with `nogds` before it issues
any read, so one loader can mix supported and unsupported files. A read can
still fail later: the ext4 support in the test branch returns `EOPNOTSUPP`
for a read of a hole in a sparse file, and the load then fails with a
message that names the error.

The kernel limits the size of each registered DMA-BUF, and the ROCm exporter
exports the whole driver allocation that contains a pointer, so a shard is
loaded into pieces, each its own runtime allocation of at most the
registration size. The default, 4 GiB - 2 MiB, loads a typical shard as one
piece. `FASTSAFETENSORS_DMABUF_REGISTER_BYTES` sets another size; early
revisions of the kernel series need 1 GiB. A tensor larger than the
registration size is read through staging allocations and copied device to
device, the only device-side copy this path makes.

When the platform, the GPU, io_uring or the kernel's DMA-BUF registration
cannot be used, the loader selects `nogds` when it is built and warns with the
reason. When the export, the registration or the file setup is refused for one
file, the copier reads that file with `nogds` and warns once.
`FASTSAFETENSORS_DMABUF_STRICT=1` turns both into errors. On a CPU device the
same copier registers host memory, which keeps it testable without a GPU.
`FASTSAFETENSORS_DMABUF_IO_BYTES` (default 64 MiB) sizes each read and
`FASTSAFETENSORS_DMABUF_QUEUE_DEPTH` (default 128) bounds the reads in flight.

Engines that build the loader with only a `nogds` choice, such as vLLM's
`--load-format fastsafetensors`, can select this copier with
`FASTSAFETENSORS_USE_DMABUF=1`. It applies to a GPU loader whose caller
passes neither
`copier_type` nor `use_fgds`, and replaces the caller's `nogds` choice.
Where the dmabuf copier cannot run, the caller's own choice stands.

### Speed and CPU time

On one PCIe Gen4 NVMe drive both copiers are limited by the drive. On a
Radeon Pro W7900 with XFS, loading a 15.2 GB checkpoint the way vLLM loads
it took 2.10-2.19 s with `nogds` and 2.11-2.14 s with this copier, and a
27.1 GB checkpoint took 3.72-3.76 s and 3.75-3.76 s. The difference is in
CPU time: for the 27.1 GB load, `nogds` used 2.92-3.35 s of CPU and this
copier 0.23 s, because no byte is copied through host memory. On an NVIDIA
A100 with a PCIe 3.0 drive whose commands are limited to 128 KiB, the
15.2 GB checkpoint took 4.56 s with `nogds` and 4.98 s with this copier,
with 2.59 s and 0.51 s of CPU.

When you compare the two, check the IOMMU. In translating mode, nvme-pci
limits an ordinary read command to the IOMMU's optimal mapping size, often
128 KiB, while a DMA-BUF read uses the mapping made at registration and
gets the drive's full command size. With that 128 KiB limit in place, on
the same host, drive and kernel as above, this copier loaded the 15.2 GB
checkpoint 7-8% faster than `nogds`; with the limit lifted on the same boot,
the two took the same time, so the whole difference came from the command
size. To compare the copiers themselves, boot with `iommu.passthrough=1`,
or lift the limit with the `nvme.lift_dma_opt_clamp=1` module parameter of
the test branch above.

With several drives, this copier also removes the host copy that `nogds`
needs for every byte. With two shards of the 15.2 GB checkpoint on each of
two drives and two shards per batch, one from each drive, this copier loaded
it in 1.26 s with 0.08 s of CPU, against 2.67 s and 3.75 s for `nogds`
with a reader that reads one file after another.

`ParallelLoader` queues the next shard's reads while the current shard is
consumed, and this copier returns a batch's views while its reads are in
flight, so with one shard per batch, as vLLM loads, both drives are read at
once: 1.28 s with 0.07 s of CPU, against 2.24-2.26 s when each batch is
returned only after all of its reads finish, and 2.63 s for `nogds` with a
reader that reads one file after another. Reads of the files on one device are
issued in order, at most `FASTSAFETENSORS_DMABUF_DEVICE_BYTES` (default 512
MiB) at a time, so a drive reads one file after another instead of
interleaving two.

### Where the loaded tensors start

O_DIRECT and NVMe DMA need the file offset and the destination address of
each read to agree modulo 4 KiB, so the copier places file byte `x` at a
device address congruent to `x` modulo 4096. Each tensor therefore sits at
the same position within a page as in the file. The safetensors library
pads the header to a multiple of 8 bytes, so the data is 8-byte aligned, as
it is when the file is mapped with mmap, but for many checkpoints it starts
at, for example, byte 280 of a page, which is not 16-byte aligned. The
`nogds` copier instead copies the data section to the start of its own
allocation, and the `gds` copier moves it to 16 bytes.

The dmabuf copier moves nothing by default, because the right alignment
depends on what the caller does with the tensors:

| Caller | Setting | Why |
|---|---|---|
| An engine that copies each tensor into its own parameters: vLLM's `--load-format fastsafetensors`, and other engines that load through `load_weights` | default (no move) | The engine's parameters are fresh, aligned allocations; the source alignment does not matter, and a move only adds a device copy |
| A loader that computes on the loaded tensors in place, such as a mixture-of-experts (MoE) server that swaps expert weights without a second copy | data section packed at 4096 bytes; otherwise `align=4096` | Fused kernels can run much slower on data that is not page-aligned |
| A caller that needs the `gds` contract | `FASTSAFETENSORS_DMABUF_ALIGN=16` | Same placement as the `gds` copier |

Measured on a Radeon Pro W7900 with a 25.3 GiB BF16 checkpoint (11 shards,
four with data at 8 modulo 16), loaded the way vLLM loads it
(`ParallelLoader`, copy into preallocated parameters, cold page cache,
medians of three loads in each of two runs):

| Alignment | dmabuf load time | Cost of the move |
|---|---|---|
| 1, the default | 3.942 / 3.966 s | none |
| 16 | 3.995 / 4.049 s | +53 / +83 ms |
| 4096 | 4.171 / 4.134 s | +229 / +168 ms |

And a fused MoE Triton kernel at 1,024 tokens on a 384 MiB expert layer
used in place after the load:

| Data section starts at | Alignment | Bytes moved | Kernel time |
|---|---|---|---|
| byte 280 of a page | 1 | 0 | 4.81 ms |
| byte 280 of a page | 16 | 384 MiB | 3.11 ms |
| byte 280 of a page | 4096 | 384 MiB | 2.26 ms |
| byte 0 of a page (packed) | any | 0 | 2.25-2.26 ms |
| (a fresh copy of the same weights) | | | 2.26-2.27 ms |

So 16 bytes recovers only part of the kernel slowdown, while a page-aligned
data section matches a fresh allocation. The cheapest page-aligned layout
is a file written with its header padded so that the data section starts at
a multiple of 4096, as `save_sharded(..., header_align=4096)` writes it: then
nothing moves at any setting. A caller that uses
tensors in place should still ask for 4096, so that a file that is not
padded is moved (6.2-8.4 ms per GB, from the 4096 row above) rather than
silently used slowly.

A loader's copiers take the alignment from `FASTSAFETENSORS_DMABUF_ALIGN`
(a power of two from 1 to 4096). Code that builds a `DmabufFileCopier`
itself can pass `align` or call `set_align(4096)` before `wait_io`.
`wait_io(noalign=True)` skips the move whatever the setting.

On Linux with libnuma and known GPU NUMA topology, `set_numa=True` places
nogds workers on the GPU's CPU node and prefers that node for their memory.
Pinned host buffers are allocated on a separate thread with the same policy,
leaving the caller's CPU affinity and memory policy unchanged. Other memory
nodes remain available if the preferred node is full. Set `set_numa=False`
to retain inherited placement; CPU readers and unavailable NUMA support also
retain inherited placement.

After creating a `SafeTensorsFileLoader` instance, map files to ranks with `.add_filenames()`, then call `.copy_files_to_device()` to load them and return a `FilesBufferOnDevice`. Retrieve whole tensors with `.get_tensor()` or distributed slices with `.get_sharded()`.

## Lifetime contract

By default, low-level tensor retrieval takes shared ownership of the backing allocation. Tensors and derived views stay valid after the buffer's `.close()`, which drops its own references. The allocation is released when its last owner disappears. A small view can retain an entire file or chunk allocation; `tensor.numel() * tensor.element_size()` does not describe all the memory it retains.

`ParallelLoader` preserves its existing delivery behavior: single-process outputs are cloned into independent storage. Distributed outputs own their receive or broadcast-run storage. Retaining an output does not keep its loader chunk alive, and the existing resident and yield-clone budget accounting is preserved.

For explicit borrowed access, use `copy_files_to_device(borrowed_tensors=True)` in a single-process low-level loader. Tensors and derived views do not hold an allocation owner. Complete every read, including asynchronous device work, before closing the buffer; aliases left in Python do not postpone release. Owning and borrowed storage are selected at materialization, not by `detach()` or slicing an owning tensor.

`ParallelLoader(..., borrowed_tensors=True, accumulate_resident=False)` likewise skips yield clones and returns non-owning views. Complete their use before requesting the next tensor or closing the iterator. Copy into independent storage if data must survive. This mode requires a single-process loader group (`pg=None` or `all_local=True`). Close the iterator on early exit before closing the loader.

The loader's own `close()` releases registrations and copier resources. Close
the low-level buffer, or exhaust/close the `ParallelLoader`/`AutoLoader` iterator,
before closing the loader. `loader.close()` does not close an active iterator.

`live_allocation_count()` / `live_allocation_bytes()` report the load allocations
fastsafetensors still owns, including allocations retained by exported owning
storage. They exclude independent clones, other framework tensors, pinned host
pools and allocator caches. `get_framework_op("pytorch").get_mem_used()` likewise
tracks load-buffer bytes, rather than total GPU memory. In owning mode, closing
every buffer is not enough to return these counters to zero: release all owning
tensors and their derived storage too.

`fastsafe_open` is an easier entrypoint. You can force GDS off and run in fallback mode if `nogds=True`.

```python
with fastsafe_open(filenames=[filename], nogds=True, device="cpu", debug_log=True) as f:
    for key in f.keys():
        t = f.get_tensor(key)  # stays valid after the block; no clone needed
```

# AutoLoader configuration

`AutoLoader` supports file-based configuration for loader type, pipeline mode, copy settings, and more.
See [Configuration Guide](./configuration.md) for defaults, examples, and all available options.

# Saving checkpoints

`ParallelSaver` saves a mapping of native framework tensors as size-balanced
safetensors shards. The destination is a filename prefix; returned paths can be passed
to `ParallelLoader`. Settings can be reused across saves, while metadata is
supplied for each checkpoint. Saves finish and release their file resources
before returning; no explicit close is needed.

```python
from fastsafetensors import ParallelSaver

saver = ParallelSaver(num_shards=8, num_threads=8, framework="pytorch")
paths = saver.save(tensors, "/cache/model", metadata={"version": "1"})
# /cache/model-00001-of-00008.safetensors, ...
```

Use `save_entries` for `WriteEntry` descriptions containing the on-disk dtype,
shape, byte size, and an opaque `source`. Pass a `fill` callback to `ParallelSaver`
to encode entries directly into the supplied `(buffer, entry)` pairs. Determine
encoded byte sizes before shard planning; variable-size encoders must prepare
their payloads first. Application-specific formats, layout metadata, and
compatibility checks belong to the caller.

`num_threads` controls default framework tensor writes; custom callbacks
control their own parallelism. A fill callback must complete all writes before
returning and release references to the supplied buffers.
`shard_metadata` optionally computes string metadata from each shard's entries;
fastsafetensors stores these values without interpreting them.

`metadata` is repeated in every shard; `shard0_metadata` is stored only in the
first shard. The lower-level `plan_shards`, `write_shards`, and `save_sharded`
functions remain available for custom planning and fill callbacks. Completed
shards are published by individual file renames; the set is not published
atomically.

`save` accepts native PyTorch tensors by default; use `framework="paddle"`
for native Paddle tensors. Applications can pass the tensor objects they
already hold. The saver adapts them internally without copying their storage
and without importing a tensor framework until native tensor access is needed.
Existing `TensorBase` wrappers from `get_tensor_wrapped` are also accepted.
Custom fill and shard metadata callbacks receive the original `source` objects,
including native tensors, without wrapping. `save_entries` with a custom fill
callback accepts arbitrary sources and does not load a framework adapter.
Device tensors are copied to host memory before files are persisted;
GPU Direct Storage writing is not implemented.

# ROCm

On ROCm, direct storage-to-GPU loading is supported through hipFile (ROCm >= 7.2): when `libhipfile.so` is available, the GDS code path uses it transparently. On older ROCm without hipFile, the loader falls back to the bounce-buffer (`nogds`) path.
A performance gain example with the `nogds` path can be found at [amd-perf.md](./amd-perf.md).

# Windows

From [PR#72](https://github.com/foundation-model-stack/fastsafetensors/pull/72):

On Linux, GDS uses cuFile to DMA data directly from NVMe into GPU memory. Windows has no cuFile — instead, it offers [DirectStorage](https://devblogs.microsoft.com/directx/directstorage-api-available-on-pc/), a DirectX 12 API designed for the same purpose.

Since DirectStorage writes into D3D12 resources (not CUDA buffers), we bridge the two APIs through CUDA external memory interop:

```
NVMe -> [DirectStorage] -> D3D12 shared buffer -> [cudaImportExternalMemory] -> CUDA device pointer
```

The key steps are:

1. Create a D3D12 committed resource with D3D12_HEAP_FLAG_SHARED so it can be exported
2. DirectStorage reads from NVMe into this D3D12 buffer via IDStorageQueue
3. Export the D3D12 resource as an NT handle via CreateSharedHandle
4. Import into CUDA via cudaImportExternalMemory + cudaExternalMemoryGetMappedBuffer to get a regular CUDA device pointer
5. Synchronize using a D3D12 fence imported as a cudaExternalSemaphore

All DirectStorage, D3D12, and DXGI libraries are loaded at runtime via LoadLibrary/GetProcAddress — no link-time SDK dependency on DirectStorage is required.

If the DirectStorage DLLs are not installed, the Windows loader falls back to
the bounce-buffer (`nogds`) path. Set `FASTSAFETENSORS_DSTORAGE_DLL_DIR` to an
absolute directory containing `dstoragecore.dll` and `dstorage.dll` to enable
DirectStorage; an invalid explicit directory remains an error.

The fallback resolves a framework-bundled CUDA runtime first (for example,
PyTorch's `torch\lib` directory), then checks system CUDA Toolkit locations.
`FASTSAFETENSORS_CUDART_LIB` can specify an absolute runtime DLL explicitly and
takes precedence over automatic discovery.
