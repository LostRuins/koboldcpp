# Weight residency internals

`src/weights/` holds weight residency: every copy of every registered weight,
loading and staging it for compute, the device and RAM budgets, and reclaim. It
does not depend on runner, graph or execution code; from `src/core/` it uses
only backend helpers, utilities and the per-backend VRAM budget configuration
(`core/max_vram.h`). It receives weights as tensor lists, sessions as owner IDs
and memory needs as `DeviceMemoryRequest`s. `ModelManager`
(`src/model_manager*.cpp`) keeps the model resources: their files, registered
weights and LoRA configuration. It owns one `weights::Residency`, which every
runner of the manager shares through `DeviceResidencyManager::residency()`. For
user-facing behavior, see
[weight residency](../guides/backend.md#weight-residency).

## Responsibilities

| Responsibility | Owner |
| --- | --- |
| Component placement: compute devices and params backend | `dgl/run_plan` (auto-fit) |
| Model resources: files, registration, LoRA configuration, adapter weights | `ModelManager` |
| Weight copies: loading, staging, leases, budgets, executing reclaim | `weights/residency` |
| What residency reads from a resource: model files, LoRA version, sharing | `weights/resource` |
| Reclaim decisions | `weights/reclaim_planner` (pure) |
| Reading weights from model files and mapping them | `weights/weight_reader` |
| Merging LoRA adapters: target matching, INT8 scales, merge graphs | `model/adapter/lora_merge` |
| Asynchronous uploads: queues, events, synchronization | `weights/weight_transfer` |
| Capacity of devices from a snapshot | `weights/accounting` (pure) |
| Source rules: which file data a weight reads, which weights share a copy | `weights/sources` (pure) |
| Copying weights into another buffer type | `weights/weight_copy` |
| A graph-cut plan's weights per segment, and their preparation and prefetch around execution | `core/segment_weight_pipeline` |
| What a runner holds: its execution policy, the shared residency and engine | `weights/device_residency_manager.h` |
| Free RAM, and the weight and compute budget of each physical GPU | `weights/memory_budget` |
| Prefetch: segment jobs, their planning and publication, in-flight reservations | `weights/prefetcher`, `weights/prefetch_job`, `weights/prefetch_reservations`, `residency_prefetch_policy.cpp` |
| Device memory arbitration: capacity, reclaim order, buffer pool trimming | `weights/residency` (`residency_capacity.cpp`) |
| Workspaces of idle sessions, counted and released on request | `core/execution_engine` (`weights::RuntimeMemory`) |

`weights::Residency` knows where every weight copy is and changes copies
safely. Its `weights::WeightStore` (`weights/store`) owns the weight index,
shared aliases and copy bindings, together with the `TensorState` and block
types. Each weight state points at the `weights::Resource` that registered it:
the model files, the LoRA targets and version, and the shared-weights key.
`ModelManager` derives its resources from that type and keeps the rest of their
configuration. The store itself never reads a resource; it asks its owner
through one policy callback whether a weight's merge lives in a separate
compute copy. Every
change to a binding, block membership, lease, merged version or file source goes
through the store; `TensorState` makes its residency transitions private to it.
Outside `src/weights/`, weight state is read-only: `Residency::store()` is
const, and `ModelManager` changes weights only through `Residency` operations
such as `add_weights()`, `relocate()`, `unregister()`, `reset_merges()` and
`drop_merged_caches()`.
A new block joins residency when it is handed to the store. Snapshot generation
and the execution of reclaim actions live in `residency_reclaim.cpp` and
change copies only through the store. Capacity queries collect a snapshot of each
device and evaluate it with `weights::evaluate_capacity()`, so a query reads no
live state after the snapshot and uses the same reclaimable bytes as execution. The reader, the merger
and the transfer receive destination tensors and never change bindings. The
reader takes read targets (loader, file, sources, destination) and knows
nothing about residency; staging from the model file reads straight into the
compute copy. Residency selects the merge units and passes them to a
`weights::LoraMerge` that `ModelManager`'s factory creates for each preparation; it
merges each resource's adapters into the copies and hands the copies written to
a commit callback, through which residency records the resource's current LoRA
version. A group commits before the next one merges, so a reclaim the next merge
makes already sees it. Adapter weights stay registered with `ModelManager`.

`Residency::prepare()` (`residency_prepare.cpp`) runs three phases. Allocation,
reading, leases, merges and rollback share one lifecycle, so the flow and its
intermediate state stay inside `Residency`: `ensure_copies()` loads and stages the
weights, the supplied merge groups the units by resource and the LoRA layer
pairs INT8 weights with their scales and merges, and residency records the
version on the copies of finished groups (`model_manager_lora.cpp`). `ensure_copies()` succeeds only when every
weight passes `ready_for_compute()`; a view is ready when the weight it views is.
Loading and staging report why they failed: `AllocFailed` when host memory ran
out, including an allocation that fails after the host precheck passed,
`DeviceAllocFailed` when device memory ran out, and `Failed` for anything else,
such as a read or metadata error.
`lora_merge_target()` is the one place that decides which weights a resource's
LoRA version merges into; `pending_merges()` groups the targets still missing
the current version into units of a weight and its INT8 scale. The normal merge,
the batched merge and the final check all use these units, and
`merge_candidates()` only checks that each unit's copies are ready. The merge runs with every weight of the
request leased, so its own reclaim keeps them. Each adapter merges its targets
in batches of at most 4 GiB of F32 updates per graph; a batch that runs out of
device memory, which happens before the graph writes anything, is halved and
tried again. A batch writes its targets only after its graph succeeds, and later
batches resume after the targets already written, so no adapter is merged twice.
Capacity failures the merge recovers from are logged as information, not errors.

When the request does not fit, `prepare()` falls back in a fixed order. For the
copies (`ensure_copies_releasing_read_ahead()`): the current segment's host
read-ahead is released after the first pass, which retries once if host memory
ran out; a device shortage then revokes device prefetch and a host shortage
reclaims queued host read-ahead, retrying after each step while one frees
something. A `Failed` pass is not retried. For the merge (`merge_loras()`): let
unmodified originals yield, then merge in batches from the originals.

If a single target does not fit next to the leased request, the merge first lets
unmodified params copies yield and resumes from its existing progress. If that
still does not fit, `merge_in_batches()` starts the unfinished work again from
the originals with only one batch of targets and their INT8 scales leased at a time.
The rest of the request stays unleased, so the merge can reclaim it. Completed
compute copies that need to leave the device spill to RAM if there is room, and
stage from that copy with their merged version intact. These RAM copies are
protected until the request is ready. Disk-resident weights may use this temporary
space too and drop it before the graph runs. A batch is split in half when its
copies or its merge graph do not fit, down to a single target.
This path needs host room for the merged copies that have to leave the device.
It checks that no copy lost its merge. Weights merged in place are batched too.
A request whose copies do not stage at all fails before entering this path,
since its merged copies are as large and would not fit at the end either.
The leases pass to the caller only when preparation
succeeds. On a failure or an exception, a scope guard releases them and drops
the copies the merge may have written: compute copies are discarded, and
weights merged in place reload from the model file.

`Residency::reserve_compute_backend_capacity()` makes device room in a fixed
order: trim idle buffer pools, revoke device read-ahead, execute the actions of
`plan_reclaim()` one at a time, checking the real capacity after each, then
release idle workspaces of other sessions through `weights::RuntimeMemory`. Each
action keeps its kind (`ReclaimAction::Drop`, `Move` or `Release`) through
execution. A move releases the copy when no lower location has room.

`fits_compute_backend_capacity(..., DeviceMemoryCheck::Reclaimable)` counts what
the reservation can free: the weights' reclaimable bytes, the device prefetch
it can revoke on the compute device, and the idle workspaces of other sessions.
The prefetcher reports revocable prefetch without changing it
(`WeightPrefetcher::revocable_device()`), by the same eligibility as revocation:
every job except the segment its session runs now. A request weight whose every
reserved device copy would be revoked loses its credit, so its allocation size
is subtracted from the revocable bytes. The segmentation decision uses this
sum, so it counts the same memory that reservation can free. The weight planner
does not see workspaces or prefetch and stays testable on its own.

## Weight state

Each `TensorState` records its copies instead of residency flags. The storage
copy points at the `ParamsStorageBlock` holding the original, or a merge
applied to it in place. The compute copy points at the `ComputeStagingBlock`
the graph reads. Each copy carries the LoRA epoch merged into it.
`loaded()`, `staged()` and `applied_epoch()` derive from these bindings. Views
bind to a shared marker because their data lives in the base weight's
allocation.

The residency fields are private: copy bindings, epochs, file source,
location, leases and the RAM cache of merged weights. They change only through
transitions on `TensorState`:

| Transition | When |
| --- | --- |
| `bind_storage`, `unbind_storage` | Load, shared reuse, release |
| `bind_compute`, `unbind_compute` | Staging or prefetch activation, release |
| `mark_merged`, `reset_merges` | LoRA merge into the bound copy, LoRA change |
| `read_from_file` | The next compute copy reads the model file |
| `move_to` | The storage copy moves, or the next load target changes |
| `lease`, `release_lease`, `clear_leases` | Graph use |
| `cache_merged`, `drop_merged_cache` | RAM cache of merged weights |

Debug builds check after loads and `Residency::prepare()` that every binding
matches block membership.

## Snapshot

`Residency::residency_snapshot()` describes one tier (a device or RAM) as
`weights::Allocation`s. Each allocation is a real buffer and lists the weight
`Copy`s it holds, so a buffer shared by several components counts once.

| Kind | Meaning |
| --- | --- |
| `Compute` | Compute copy staged from a lower location or the model file |
| `Storage` | Params storage: an original, or a merge applied in place |
| `MergedCache` | RAM copy of merged LoRA weights |

A copy records whether it is in use (`leased`), reserved by a prefetch, movable
(file-backed, not split, view or custom-operator), `superseded` by another copy
that serves the weight now, and whether a lower residency location exists. The
model file is the implicit lowest location of every file-backed weight.

An original is superseded when its merged LoRA copy is separate, or, in RAM,
when a compute copy already holds it. Pins and protection of the weight do not
keep a superseded copy. Originals that need a separate merged copy are
allocated in storage blocks of their own, so a block of superseded originals
never also holds weights the graph reads in place. On the device, the adapter
weights in LoRA `merge` mode count as superseded while no merge uses them.
They only feed merges, which load them again.

## Planner

`weights::plan_reclaim(snapshot, request)` returns ordered actions:

| Action | Effect |
| --- | --- |
| `Drop` | Free a copy that has another copy or the model file below it |
| `Move` | Copy to the next residency location, then free |
| `Release` | Free the only copy above the model file |

Each action reports its bytes and the bytes of the request's own weights that
must load again afterwards. Which allocations an action may touch does not
depend on the order, so capacity checks (`weights::reclaimable_bytes()`) sum the
net bytes of the same actions without ordering them, and only execution
(`Residency::plan_reclaim()`) sorts them and resolves their weights. Both
use the same `weights::Request` to build the snapshot, so the segmentation
decision and the executed reclaim follow one rule set. Reload bytes use the device allocation size,
including padding and alignment.

Device order:

1. Superseded device originals of merged weights.
2. Weights needed later by the current plan.
3. Actions that reload none of the request's weights.
4. Drops and releases before moves.
5. Staged blocks whose weights all have another resident copy or a reusable
   merged LoRA cache. A single missing weight can force a file read on reuse.
6. For an upload that can take over a staging buffer, an exact match in
   buffer type and size.
7. The caller's preferred eviction order, then least recently used.

On a single discrete Vulkan device, the reported heap usage can lag a
release. The allocator also checks the decrease in tracked residency
against the free space measured before reclaim. It subtracts growth of
the idle buffer pool and still enforces the configured VRAM budget.

New allocations normally leave 512 MiB free. For CUDA and Vulkan on
Windows and AMD Vulkan on Linux, discrete GPUs reporting at least 8 GiB
of total memory leave room for a full 1 GiB staging block. The threshold
uses device capacity, independent of the configured
VRAM limit. A split allocation uses the larger margin only if every
participating device qualifies. Fully reused buffers need no extra space.
On a single qualifying AMD Vulkan device, prefetch requests for blocks
larger than 512 MiB also cap residency at device capacity minus two
blocks (up to 2 GiB of headroom). This covers concurrent uploads even
when the requested allocation can be reused.

RAM order: merged caches oldest first, then weights needed later, then shared
compute copies, then least recently used.

CUDA and HIP register CPU allocations on demand. Each storage block or merged
cache owns one registration across all its aliases. A prefetched file batch
transfers its registration to the store on adoption. The execution thread
registers CUDA buffers before queuing the read. On HIP it waits until the
upload has a device destination, then registers the source before publishing
the upload to the reader. This keeps distant read-ahead batches pageable.
On Linux with the bundled HIP backend, registered weights are copied by a
kernel on the upload stream. This avoids stale SDMA reads observed when
registered pages migrated during a transfer. Aligned prefetch copies start
with one 128-thread workgroup. Each thread reads two 16-byte vectors
before storing them to limit interference with concurrent attention. Each
device times three pairs of transfers of at least 16 MiB, alternating
one and two workgroups. It switches to two if throughput improves by more
than 20% in at least two pairs. The queue checks completed timings on later
submissions without synchronizing the stream. Synchronous copies and
unaligned byte copies use the larger grid. If the mapping is unavailable,
the uploader copies through a bounded temporary buffer. Native HIP host
buffers still use the normal asynchronous copy.
An out-of-memory result runs the RAM planner over registrations in the same
backend. The current component, components needed as soon or sooner, leased
weights and outstanding prefetch sources stay registered. Unregistration
preserves addresses, contents and RAM accounting. After reclaim the runner
retries once. A failed block stays pageable for the rest of the phase to avoid
repeating registration on each sampling step.

An evicted merged compute copy is saved to a RAM cache when it fits.
Segment prefetch uploads a current cache
asynchronously, like an offloaded original, and the uploaded copy keeps the
cache's LoRA version. An INT8 weight is prefetched from its cache only together
with its scale; otherwise it stages synchronously. An upload of an original
records the original's merged version when it is queued, and activation drops
the upload when a merge in place changed the original since.

The segment scheduler supplies the weights used by each segment.
`core/segment_weight_pipeline` extracts them from the graph-cut plan and drives
the prefetch lifecycle through `weights::SegmentPrefetch` (`Residency::prefetch()`):
entering and leaving a segment, scheduling ahead, submitting uploads and ending
the session. The weight prefetcher owns the jobs, reader and upload queues and
keys jobs by session and segment. Within a session, only the next segment with
parameters can reserve device memory and upload weights. It can reclaim
resident weights. A segment whose weights are already resident still counts
as the next segment. Later segments can queue file reads into RAM only.
Reclaim chooses the farthest eligible job in segment order. Each job can
retain file bytes in RAM when its upload is revoked.

The prefetch policy builds the plan, admits host and device memory requests, and
checks whether a source is still current at publication. A file read publishes
as a compute copy, host storage or device storage, or serves only as read-ahead
(`PrefetchPublication`). The job uses the same
upload groups for resident tensors and file data, then publishes completed
buffers to `WeightStore`.

Each job holds reservations for its device buffers, host buffers and pending
read scratch. Committing a buffer transfers its accounting to the weight
store. Missing-weight estimates credit in-flight destinations on the compute
device. Actual buffer allocations charge the full size even when a different
session holds a reservation for the same weight. When this allocation needs
room, the prefetcher can revoke that session's destination.

Foreground preparation and read-ahead use the same `ReadBatch` operations.
Placement, mmap and shared-storage reuse happen before building a foreground
batch. Entering a segment makes that job's ready host data available to the
batch. When preparation finishes it releases the remaining bytes. Nested
segments can only see their own segment read-ahead data.

`RunPlan` also selects the next registered model used outside the current
phase. For offloaded weights already in RAM, the first staging pass
can start file reads before uploading those weights to a device.
Otherwise planning starts after submitting GPU compute, or before
starting synchronous CPU compute.
Two slots keep model jobs across graph sessions. The current slot feeds
the running graph while the next slot holds reads for the upcoming model.
On a phase change the next slot becomes current if its phase matches.
Skipped or replaced targets release their jobs.
The first prefetch window for a target sets a budget of half the available
host memory. Completed buffers, queued and running buffers, and outstanding
conversion scratch share that budget. The 512 MiB batch target applies to
weight data. A larger tensor can occupy one batch. Model reads never
reserve device memory or evict weights.

For BF16 weights loaded into FP16 host storage, the reader uses the
destination as its input buffer. Both formats occupy two bytes per element.
The reader converts each chunk through a 4 KiB FP32 buffer before overwriting
that chunk. Prefetch planning uses the same eligibility check and scratch
size, so the conversion budget stays bounded even for large weights.

The execution thread authorizes paths and snapshots file metadata.
It marks a target as planned only after queuing the first batch, so a later
attempt can retry if no batch fit. Batches share detached loaders within a plan.
Only the execution thread changes phase records and job lists. Planning
charges the managed weight budget for buffers and conversion scratch.
The model reader checks system memory and converts that charge into
a reservation for pending pages under the same lock used for foreground
capacity checks. It then allocates the batch and reads into it. A failed
allocation or read releases its reservations. Completing the ticket publishes
the result to the execution thread. A model batch destined for non-AMD
Vulkan host storage can be read directly into that buffer.
This avoids copying the same weights into temporary host staging slots
on every denoising step. Allocation can fall back to pageable RAM.

Queued reads can continue across graph teardown. When the first segment
of the target phase starts, it cancels batches still waiting in the queue.
Before preparing weights, the first segment logs the phase's queued
payload and how much is complete and still available. The snapshot
does not wait for active reads. Incomplete bytes include pending, failed,
cancelled and reclaimed batches. Segment transfer totals are separate.

Preparation activates only batches intersecting the requested weights.
It can adopt compatible RAM storage or use the file bytes in a `ReadBatch`.

Under memory pressure, reclaim first cancels queued model reads or drops
completed model batches, then releases completed segment buffers to avoid
stalling on unrelated I/O. Only required allocations can wait for a
running model read. Phase advancement discards unused batches after their
target phase and run teardown clears all remaining model jobs.

Each reader takes queued segment batches before model batches
and preserves FIFO order within each priority. It uses snapshots
of source metadata. Each read batch can use up to 1 GiB including reader
scratch and up to four configured loader threads. Read-ahead can overlap
compute on a backend that requires synchronous uploads. The host budget
limits how many batches can be in flight.

The segment can adopt the host block for CPU params. Early file uploads
require asynchronous transfers, events, a usable pinned host buffer type
and a non-host default device buffer type. The segment can adopt an upload
as parameter storage when the parameter and compute backends match and the
weight uses that default buffer type. If the upload is unavailable, the
reader can still fetch the file data for normal weight preparation.

Each segment has one file job. On discrete GPUs with ordered submissions,
distant reads that support early upload wait for the full 1 GiB read budget.
This keeps small tensors from taking the only file job while the larger weights
still need space. When the next segment stores its parameters in RAM, it can
request space for a full batch within the configured RAM limit. Reclaim first
tries to free host copies whose weights are already on the device. It can
leave room for another read, but only the current batch has to fit.
Integrated GPUs and backends without ordered submissions can still upload
ahead and wait on the host for file transfers to finish.

Model read-ahead and segment read-ahead can each hold part of a segment.
On CUDA, when a CPU parameter batch overlaps a pending read for the same segment,
the scheduler promotes the completed host reads before planning the upload.
This allows the segment to reuse a single device block.
For Vulkan device parameter storage, normal preparation can combine both sets of
weights into one allocation. This preserves the block sizes that later uploads
can reuse after eviction. If the component's raw weights alone exceed the
combined explicit RAM and VRAM limits, early file uploads take priority.
This check only guides scheduling. Actual allocations still go through the
normal memory budget checks.

On discrete GPUs with ordered submissions, fully uploadable segment batches
without LoRA can alternate detached reads between two queues regardless of
the configured memory limits. Reads that share a model loader stay on one
queue. With an explicit RAM budget, speculative next-model reads yield
when the remaining space is at most 2 GiB or the current
component exceeds its storage budget. CPU-offloaded originals count
against RAM alone. Multithreaded segment reads use a separate file stream
per worker so the OS can track read-ahead independently. Single-threaded
segment reads can use a temporary read-only mapping.
On Linux these mappings ignore `SD_MMAP_FLAGS` so that
reading one segment does not preload or evict
the entire file. A failed mapping falls back to ordinary file reads.

After a successful streaming upload, the segment can adopt the host or
device buffer as parameter storage. The retention policy leaves room for
two file batches, up to half the RAM budget. When another original would
consume that space, the segment keeps only the compute copy. Reloaded
device weights also stay in reusable compute blocks so eviction can hand
their allocations directly to later uploads.
Unused host buffers return to a pool with their registrations. The pool
holds at most two full batches' worth of idle buffers. Idle buffers
still count against the RAM limit and can be reclaimed before active
prefetches. The pool is cleared at phase changes and teardown.

On AMD Vulkan, if the host pool has buffers from the previous pass,
the first segment schedules the next segment as usual and queues up to
two more streaming reads. The next segment resumes normal read-ahead
so the CPU can allocate more buffers while the GPU computes.

An upload can also reuse an evicted device block after its last reader finishes.
On discrete Vulkan devices with a buffer pool, the scheduler can reclaim an
evicted storage allocation of the requested size through the pool before
checking capacity again. Staging allocations use a direct handoff.
If the next segment already has a streaming upload and the following
batch is ready, the scheduler can reserve a second upload. This lets
a slow copy span two compute windows without canceling the first upload.
On HIP the two file readers share the resident weights' upload queue so
concurrent copy kernels do not compete for PCIe bandwidth. The second
upload can also use weights already in RAM if a suitable device buffer
is available.
Quantized file uploads use fresh device blocks because binding a tensor
can initialize its padding before the upload starts. On AMD Vulkan, CPU
parameters normally stay pageable to limit GTT use. Streaming uploads
from those buffers use the transfer queue's bounded host staging slots.

When a device weight can move to RAM, idle buffers and cancelable model
reads can give up their reservations to make room. For unmodified device
parameters eligible for streaming, the move leaves room for both file
readers and one upload source. Its size estimate uses the block being
moved, capped at one read batch. The total reserve stays within half
the configured RAM budget.

The opening segments of a repeated graph have little preceding compute
to hide an upload.
During speculative buffer handoff, CUDA and Vulkan leave the first four
segments as fallback eviction candidates. HIP and AMD Vulkan use the
first eight to cover setup segments that later passes can skip.
Required allocations can still reclaim these blocks.

When a batch reaches the next segment, the execution thread can allocate
its device destination if the upload path supports the host buffer and capacity permits.
If the read has finished, the execution thread queues the upload. On Vulkan
it submits a ready file batch with the current segment's compute work.
Uploads from resident weights follow the compute submission so the current
segment need not wait for the next segment's transfer. If a file read is still pending, the
reader queues the upload when the read completes, then starts the next read.
Reclaim can release a speculative device allocation while keeping its host
batch available for the segment.
When the destination needs a separate allocation, the normal weight
preparation path copies from the prefetched host tensors. ZIP
entries use the synchronous reader because a shared entry can decompress to
more bytes than the requested tensor.

The execution thread waits for the segment's own file batch before activation.
Destroying a read ticket cancels a queued read or waits for an active one.
The batch waits for outstanding uploads before releasing its buffers. Parameters
bound to a file mapping read from that mapping. The prefetched tensors
are ordinary compute copies with the original weight epoch. LoRA preparation
applies the current adapter version as needed.

Request options cover the other callers:

| Option | Used by |
| --- | --- |
| `required` | Segment weights that may leave and load again |
| `protected_weights` | Weights that must stay, such as the next prefetch |
| `allow_moves = false` | Making room for a move; victims are released |
| `keep_resources`, `keep_next_use` | First loads. Originals of their own component and of components needed sooner stay, against both moves and releases |
| `priority_limit` | RAM room for a demotion; victims must have a lower priority |

Session cleanup and `assign_compute_backend()` select actions from the same
candidates. Auto-fit's RAM estimate (`available_ram_for_fit()`) sums the RAM
plan.

## Call direction

```
runner --DeviceResidencyManager--> policy (ResourceHandle) + residency() + execution_engine()
ExecutionEngine / SegmentWeightPipeline --prepare / reserve / fits--> Residency
SegmentWeightPipeline --enter / schedule / submit / leave / finish--> weights::SegmentPrefetch
Residency --idle_workspace_bytes / release_idle_workspaces--> weights::RuntimeMemory (ExecutionEngine)
Residency::prepare --LoraMerge--> ModelManager --merge_candidates--> lora_merge
ModelManager --add_weights / relocate / unregister / reset_merges--> Residency
```

A runner holds a `DeviceResidencyManager`: its own policy (segmented compute,
prefetch, context VRAM limit), the shared `Residency` and the shared engine.
The runtime calls the residency directly. Residency decides how to make device
room; the only runtime memory it does not own is the workspaces of idle
sessions, which it reaches through `weights::RuntimeMemory`. The model manager
registers its engine there when it creates it, and residency holds it weakly,
so neither keeps the other alive.

## Execution

`Residency::prepare()` loads, stages, and merges weights. A reclaim made for the
request can release the request's own weights when the plan counts their reload
bytes, so loading and staging repeat until a pass leaves every weight in place.
During a merge, only compute copies and in-place targets are pinned.

On a single device, the graph-cut plan remembers the measured workspace
size when the full graph exceeds the budget. On later steps with the same
layout, the engine can go straight to segmented execution if that estimate
still exceeds the current budget. Before running the full graph, the engine
checks its workspace against the current tensor bindings.

During tiled VAE decoding, HIP can reuse packed FP16 and BF16 weights
across tiles on the same stream. The first tile identifies resident
parameters used by fused projections with bias. The tile runner checks
the additional buffer against the device budget without reclaiming other
allocations. If it fits, the runner accounts for it alongside the tile
canvas and frees it after the decode. Otherwise each projection packs
its weights in graph scratch.
The cache is skipped for temporal tiling and active weight adapters.

Streaming VAE decoders start with an empty history. For a multi-chunk GPU
decode without a weight adapter, a shape-only pass stages the first
chunk's history and measures the next chunk. On one device, a larger
single-buffer workspace can be reserved before the first chunk if it
fits the current budget. Segmented execution keeps its own sizing.
When a Vulkan workspace spans multiple buffers, their individual sizes
can change between chunks. The runner releases the smaller workspace
after readback and allows up to 100 ms for the driver to report the
freed memory before allocating its replacement.

For a single scheduler split that writes all outputs directly into the
graph-cut cache, the CPU can submit the next segment before the GPU
finishes the current one. The backend must explicitly support ordered
execution and nonblocking event queries. Queue order protects reuse of
the compute arena and cut buffers. The measurement scheduler can size
the next graph without synchronizing the backend. Replacing live storage,
writing host inputs into the arena or returning cuts to the general pool
requires waiting for earlier work. Evaluation callbacks and output capture
keep the synchronous path.

A completion event keeps each submission's graph context and extension plan
alive. Compute copies and unshared weights read directly from storage on
the same device queue can record their last reader and release their leases
immediately. This includes read-only weights with the current LoRA version.
During a merge or on a version mismatch the runner keeps the leases until
the segment finishes. Replacing or freeing storage waits for the last reader.
On devices with separate host and device buffer types, an evicted compute
copy can hand its buffer and any last-reader event to a pending upload of
the same size and buffer type. When a CUDA upload needs almost the entire
segment, the planner reserves the full segment size if the extra space is
at most 1/64 of the upload. If an existing staging block matches the
full segment size and type, up to a quarter of that block can be padding.
This lets partially resident layers reuse full-sized blocks. The device budget and
the Windows host commit check include the padding. Only missing weights
are transferred.

Device-side event waits are a separate capability. The upload queue waits
for the last reader before overwriting a buffer. For uploads from persistent
host storage or a merged LoRA cache, the compute queue waits for the upload
event. The same event protects the host allocation and its registration until
the copy completes, even if the cache is evicted immediately after upload
submission.
Without device-side waits, the host waits for the corresponding event.
Vulkan and Windows CUDA submit the current segment before waiting on the
host for the last reader of a reused buffer. This keeps Vulkan upload
events on the transfer queue for both direct and staged uploads and
avoids serializing CUDA copies under WDDM. The compute queue can still
wait on the upload event. When one Vulkan segment needs both a file
upload and an upload from resident storage, the host waits for both before
publishing them. A device wait would also queue a transfer-side wait,
which can put the current compute behind the following segment's upload.
If Vulkan prefetch cannot use a buffer after
reclaim hands it off, the job keeps its memory charged until it releases
the buffer after submission or during cancellation.

CUDA, ROCm, MUSA and Metal provide both capabilities when events are
available. Vulkan enables them for asynchronous execution without forced
serialization, performance logging or result checking. The Vulkan backend
retains event resources until the command buffers using them can be recycled.
Backends that do not opt in, including SYCL, synchronize between segments.
