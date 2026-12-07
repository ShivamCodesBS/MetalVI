# RT-STATE: the title's own ray tracing on Metal (branch `arm/rt`, worktree `wt/rt`)

State at head 768d3a5e (2026-11-28, arm-rt2). Written for a new agent. Since 079a8ab6: 6bc406b (eviction by piece, runs as one piece, pinned destinations/pools, no reopening), merge of local/fexcore 1332178 (2d01036f), 768d3a5e (16384 slots, halving fallback, pin fault pieces inside open ranges, release of dead pinned pieces at remap). NONE of these has been run yet. Brief rules hold:
`analysis/host/agents/BRIEF.md` (last section), cargo only via `cargo_locked.sh`, many-core tools via `locked.sh`,
**arm64 only** now (`build -p xhost --target aarch64-apple-darwin`), commits on `arm/rt` with the trailer, never push.
Background: `analysis/host/agents/gdk-raytracing/REPORT-1127.md` (structure format, route (a)).

## Goal
Run the title's own inline ray tracers (sun shadows on hair and in penumbrae) translated, over the host's
no-copy views of title memory, with the title's own builder (`xboxbvhbuilder.dll`, bundled) building the
structures on the GPU. Everything sits behind `XH_GPU_EMPTY_BVH=real`; default (`1`, empty directory: every
ray misses) and `0` (by-address programs refused) are unchanged.

## How a translated program reaches title memory (translator side, `victory-shader`)
- `emit/lower.rs` `Lower::memory(lo, hi, guard, store)` (about line 3640): page = 40-bit address >> 16,
  minus the host word `USER_MEMORY_PAGE0` (0x108), clamped to `MEMORY_PAGES - 1` (never filled = outside).
  Reads the directory entry `[copy | MEMORY_READ_ONLY, byte offset]` from root SRV `SLOT_MEMORY` (254), then a
  raw view at heap slot `USER_MEMORY_BASE` (0x100) + copy. copy 0 = null view (zeros, stores dropped);
  its page goes to the fault buffer (root UAV `SLOT_FAULTS` 253) at place `page % (MEMORY_FAULTS-2) + 1`.
  A store to a read-only page: page written to fault dword 0 (branch-free select with a sink at the last
  dword); `rawBufferStore` to the null view.
- `emit/shader.rs`: `MEMORY_PAGES = 1<<22` (256 GiB span, 32 MiB directory), `MEMORY_FAULTS = 4096`,
  `USER_MEMORY_PAGE0`, docs of the layout. Exported from `emit/mod.rs`.
- Descriptor-as-address (`XB_GetBasePointer`): `view_address` / `heap_view_address` (lower.rs ~3543-3610):
  host words `USER_VIEW_ADDRESS`(+1) or `VIEW_ADDRESSES` in `SLOT_STRIDES`. Already worked before this work.
- Builder stages are spilled programs: their root views are read by address (`root_memory`,
  `USER_ROOT_ADDRESS`) through the same directory, so ALL their loads/stores go through it.
- `emit/tracer_tests.rs`: translates the 11 tracers and 35 builder stages from
  `analysis/shaders/captured-world/shaders` (skips if absent). Run:
  `cargo_locked.sh wt/rt/host test -p victory-shader --lib --target aarch64-apple-darwin tracer_tests`.
- Census: `xsm-census <dir with shaders/>` (release, through `locked.sh`); the 46-program set is in the
  session scratchpad `rt/all/shaders` (symlinks); last result 46/46.
- Every translator change changes the shader cache key (10-17 min re-warm). Translator commits so far:
  f3ce6ce (test), bc30d8d (marker, BROKEN: forward reference outside a phi), 2b0ede0e (branch-free marker),
  10dd4a2d (page0, 2^22).

## Metal side (`victory-gpu/src/metal/`)
- `directory.rs` (new, all of it mine):
  - `enabled()` (`XH_GPU_EMPTY_BVH=real`), `get(host)` the global `Mutex<Directory>`.
  - `Directory`: `entries` (32 MiB shared buffer), `faults` (16 KiB), `pieces` (no-copy MTLBuffers over title
    memory, 2 MiB aligned else 64 KiB; piece n is tail slot n), `by_start`, `refused`, `page0`,
    `residency` (an MTLResidencySet added to the queue: pieces resident for every command buffer),
    `retired` (dropped pieces kept RETIRE=8 frames), `opened_ranges`, `pools`, counters.
  - `learn(host, frame)` once a frame: retire old pieces, remap every `XH_GPU_BVH_REMAP` (600) frames,
    read fault places 1..4094, map those pages (`map` -> `map_any(page, any=false)`).
  - `map_any`: pages < 32 ignored; outside span -> `outside()` (counted, 16 warnings); fault pages only if
    inside a known title buffer (`textures::buffer_end`), else refused + `NOT_BUFFERS`; full (pieces_max,
    `XH_GPU_BVH_PIECES` default 1024) -> `forget()` EVERYTHING (an "eviction").
  - `open_for_writes(at, end)` (capped at `XH_GPU_BVH_DEST_MB`, default 256): maps pages (any=true) and
    clears `MEMORY_READ_ONLY`; once per range per remap. `open_pools`: buffers made in the
    acceleration-structure state (`structure_buffer`, from `resource.rs`) and buffers a dropped store fell in,
    opened whole (<= 1 GiB) once per eviction.
  - `look_for_dropped` (each bind): fault dword 0; warning with `in_title_buffer` and the last 12 builder
    stages with their ranges (`note_ranges`).
  - `fill_tail(mirror, null)`: incremental write of piece views into each view heap's tail.
  - `resident()`: commits the residency set when changed.
  - `FAMILIES`, `family_of`, `builder_allowed` (`XH_GPU_BVH_BUILD`), `heap_tracers()`
    (`XH_GPU_BVH_HEAP_TRACERS`), `bind_builder_root_views()` (`XH_GPU_BVH_ROOT_VIEWS`), `log_on()`
    (`XH_GPU_BVH_LOG`), `say()` (once a second), `progress()` (progress-line field).
- `heaps.rs`: `Mirror.tail` / `tail_generation`; mirror allocated count + tail (tail = pieces_max + 1 when on);
  `buffer_of`: SRV of dimension 11 (raytracing AS, address in desc dwords 4-5) -> 4 KiB buffer (only =real).
- `draw.rs` `bind_now`: user-data `USER_MEMORY_BASE` = mirror count (tail start), `USER_MEMORY_PAGE0` =
  directory page0, `USER_VIEW_ADDRESS` records the tracer's structure for the log; root SRV/UAV
  `SLOT_MEMORY`/`SLOT_FAULTS` arm: learn, look_for_dropped, builder ranges (root UAVs to buffer end or
  DEST_MB; dword pairs in root constants that lie in title buffers), open_pools, fill_tail, residency;
  builder stages' ordinary root views bound to the null buffer (unused by them).
- `pipeline.rs`: builder stages allowed by family; by-address programs allowed under =real; ray programs
  that also pick from the whole heap (6d7fe774, caf96a32) refused (each submission synced the whole heap).
- `shader.rs`: `catch_unwind` around translation (a panic -> refused pipeline with its message).
- `ambient.rs`: `empty_bvh_enabled()` false for `real`. `stats.rs`: `bvh_directory=` field.
- `textures.rs`: `buffer_range`, `lowest_buffer`. `resource.rs`: AS-state buffers -> `structure_buffer`.
- `mod.rs`: `mod directory`.

## Switches
`XH_GPU_EMPTY_BVH=real` | `XH_GPU_BVH_BUILD=rehydrate,instances,build,refit,all` | `XH_GPU_BVH_LOG=1` |
`XH_GPU_BVH_PIECES` (16384) | `XH_GPU_BVH_REMAP` (600 frames) | `XH_GPU_BVH_DEST_MB` (4, first extent of an unknown destination; doubles on drops to 256) |
`XH_GPU_BVH_FROM=<hex>` (directory start) | `XH_GPU_BVH_HEAP_TRACERS=1` | `XH_GPU_BVH_ROOT_VIEWS=1`.
`XH_GPU_SHADOW_NO_RAYS` (lead's patch clearing ray tiles) must be unset for tracers to have work.

## Log
- Startup: "title memory directory (XH_GPU_EMPTY_BVH=real) ... directory_mb from span_gb pieces".
- `XH_GPU_BVH_LOG` line once a second: structure (from the tracer's descriptor), read, word0,
  offset_to_nodes, size_64b, num_elements, root_node_ptr, 16 header words, faults_noted, pieces,
  pages_opened_for_writes, mapped_mb, evictions, stores_dropped, last_dropped_at, tracer_binds,
  tracer_binds_without_structure, builder_binds by family. "a builder stage dispatched" for 12 frames.
- Warnings: "a store by address dropped ..." (64), "outside its span" (16), "directory full".
- Progress: `bvh_directory=<ms>ms/<tail entries>/<pieces mapped>/<pages opened>/<evictions>/<stores dropped>/<refused fault pages>/<peak MB>MB/outside <n>` (totals).

## The title's structures and programs
- Header (64 B, report layout): word0 reads 0 in this builder's top levels; size_64b @4, numElements @12,
  offsetToNodes @40, rootNodePtr @48 (e.g. 465 x 64 B, 199 elements, root 0xe8c on Rosetta run sp1).
- Tracers (11): 559d9f01 CS_TraceShadowRays_Checkerboard, 0873f80d CS_RaytraceShadows_Mixed, a1b20bc4 /
  17829ac7 / e8c96235 / afeea48b CS_RTDistantShadowTrace*, f22a76fc CS_ScreenProbes_TraceRays, 6d7fe774
  CS_RaytraceVBuffer (heap-picking, refused), f607780a CS_IrradianceCache_ShadowTrace_WithFar, 32ed072b
  CS_LaserLightShadowRaytracing, caf96a32 CS_CollisionRaytraced (heap-picking, refused).
- Builder families (`FAMILIES` in directory.rs): rehydrate (DecompressHeader 4ddd6f97, Box16 caa78b8c,
  Box32 28918b71, Leaf 5e687674); instances (LoadInstances 190fbf0e, SplitInstances 35e51bb2, RearrangeBVHs
  7bb5b1b9); build (LoadTriangles, RearrangeTriangles, counters, Morton 32/64, bitonic sorts incl. 64-bit
  a63e2dfc/894c9165, radix, PrefixSum64/256/512 (5e19e7c7), BuildBVHSplits(64), FindTreelets, ConstructBVH4,
  GetBVHCompactedSize, CopyAndCompactBVH b0fc38d3, InitHeaders 3cea4534); refit (RefitBVH4 5279ae36,
  ReloadTriangles 5062bc7a, CopyForBVHUpdate c42a3195). A family runs whole or not at all (Windows run 98
  died on a partial builder; sh1's +inf pointer came from a build lacking 4 stages).
- Picture path: 559d9f writes packed visibility -> CS_DenoiseShadowMaskLDSPacked 0ea6fac3 ->
  CS_GenerateShadowMasks_Checkerboard_NoHair 5cf00dc3 / _HairOnly 0a5ecfee -> shadow mask textures. Dump:
  `XH_GPU_DUMP=<k> XH_GPU_SCREENSHOT=<dir> XH_GPU_DUMP_READS=5cf00dc39042edaf,0a5ecfee6b79e13b`, compare
  with `XH_GPU_SHADOW_NO_RAYS=1`.
- `CS_RaytracingResolve*` (276 pipelines) refused by `XH_GPU_RT_RESOLVE` default off: hit shading for
  reflections/GI, not shadows.

## Runs (env =real unless said; logs in analysis/host/draw_run/)
- ru1 (before this work, EMPTY_BVH=0): tracers refused by the backend, translator was fine.
- sf2: builders ran (no instances stage seen in 12 frames), structure=0x0 always, directory full at 512, 0.5 fps.
- sh1: +inf pointer title fault, white-outs: partial build family (64-bit sorts, InitHeaders, CopyAndCompact off).
- sl1/sl2: translator panic "forward reference outside a phi" from the branching marker (bc30d8d).
- sp1/sp2: structure found (AS SRV dimension fix), header plausible; drops; heap sync/binding x4-7 (AS SRV views 64 MiB).
- sr1/sr2: normal speed after load; panic "page 0 is not mapped"; drops; memory guard at world entry.
- sx1/sx2: load crawl = whole-heap syncs from 6d7fe774/caf96a32 (now refused); drops at 27 MiB into a root UAV
  of an unregistered (placed) buffer; memory guard.
- tb1-tb3 (first arm64): directory did nothing: span 0..128 GiB, title at 448 GiB+ (fixed by page0).
- tn1-tn3 (arm64, 079a8ab6): directory maps but thrashes: 160k-620k pieces mapped, 300-675 whole evictions,
  10-19 s in the directory, then the title's 30 s frame watchdog (write to 0x0 at exe+0x23cf683). One drop
  with a root view length underflowed (DecompressHeader 0x8220920100+0xffffff7ddf6dfeff).

## Open problems, in order
1. Thrash on arm64: 1024 pieces too few for pools spread over 0x70..-0x84..; eviction drops everything;
   pages re-opened after every eviction; fix: size for whole pools (census of AS-state buffers), evict per
   piece (LRU by frame of mapping/opening), never re-open open pages.
2. Underflowed destination length: `buffer_end(at)` returned an end below `at` (or `usize::MAX - at` path):
   clamp `end > at` and cap.
3. Placed buffers are not in `textures` BUFFERS: destinations and pools in them are unknown (fallback
   DEST_MB from the root UAV address).
4. stores still dropped (few); check `in_title_buffer` of each.
5. No picture yet: need structures with non-zero headers, then the dump comparison above.
6. Refit untested; tracer loop not bounded beyond the translated loop (no tracer in any GPU-hang suspect list).

## Hand-back 1 (arm-rt2): run to make
Env: lit.env + `XH_GPU_EMPTY_BVH=real XH_GPU_BVH_BUILD=rehydrate,instances,build XH_GPU_BVH_LOG=1`, `XH_GPU_SHADOW_NO_RAYS` unset.
Read: progress `bvh_directory=` (evictions should stay low, pieces_mapped not 100k+), warning "directory full",
"store by address dropped", the BVH_LOG lines (structure, header words, pinned, mapped_mb), frame times past world entry.
Translator differs from local/fexcore (page0 commit 44c89378): a shader cache warm-up is due on this branch.

## Runs wa1/wa2 (bead4cd6) and the redesign after them (arm-rt2)
- wa1/wa2: no thrash (0 evictions), TOP-LEVEL STRUCTURE REAL (wa1 f2140 0x705c9bee00 size_64b 4435, 1543 elements).
  Died of wiring: 7.5-9.9k pinned pieces, 2.0-2.7 GB (memory guard; crawl 4.2 s/frame, 3.3 M tail entries, 12 s
  in the directory). Unknown-buffer destinations (0x70.. builder sub-allocations, DecompressHeader 0x80../0x81..)
  got 256 MiB each; structure pools opened whole (up to 1 GiB). 3 drops: 2 just past the end of the scratch title
  buffer 0x83ed34..-0x83efb4 (the scratch spans adjacent title buffers), 1 in 0x83f0b8..+12 MiB.
- wa2's end: FATAL "translation raises #BP" at exe+0x4da6316, bytes `31 c0 c3` (xor eax,eax; ret): not an int3
  in the title's bytes there; inferred to be on the translation side (FEX) under memory pressure, NOT shown.
- Now (`Ledger` in directory.rs, unit-tested: `test -p victory-gpu --lib --target aarch64-apple-darwin directory`):
  `XH_GPU_BVH_WIRED_MB` (512) hard bound on all pieces, LRU eviction of unpinned pieces, refusal at the bound
  (`budget_refused` in progress and BVH_LOG; warning once a second); destinations pinned for 16 frames after
  their last bind, then ordinary pieces; unknown destinations 4 MiB, doubled on a drop past them; pools only
  for buffers a drop fell in (<= 64 MiB); structure pools no longer opened; tail written incrementally from a
  change log; evicting a piece forgets the open ranges in it (reopened at next bind).
- Not done: exact extents from the builder's own sizes (root constants / GetBVHCompactedSize) -- extent is
  learnt by drops instead (a drop loses that build's store); structures in the builder's sub-allocations are
  visible to tracers only while their destination piece lives (faults outside known buffers are refused).

## Run wa3 (32d6355) and the change after it (arm-rt2)
- wa3: 512 MB filled with pieces held by 16-frame pins inside the world-load burst (782 pieces / 330 MB in the first
  world frame, ~3,500 builder binds); 1,320-1,730 refusals; then title access violation at exe+0x35a497e.
- exe+0x35a497e (fn 0x35a3b80+0xdfe), disassembled: walks a CPU object graph (array at +0x68 -> u16 count at +8 ->
  object, u16 count at +0x36, array at +8 -> child, `mov 0x40(%rax),%rax` faults reading 0x6cb454cb4a570). The code
  tests for null, so zeros from a refused piece would have been skipped: this is CPU memory OVERWRITTEN with garbage,
  not a read-back of zeros. Inferred cause (not proven): builder stages that read refused/zero inputs computed
  garbage offsets and stored them inside writable ranges, whose unknown-buffer extents (4 MiB from 0x70.. addresses)
  may cover CPU data next to the structure. Hence: no refusal ever for builder pieces, builder inputs mapped
  before the dispatch, and exact extents from a structure's header when one is there.
- Now (head after this commit):
  - holds follow the GPU: a builder's pieces are held until `exec::in_flight::done_through()` passes the next
    commit's number after the bind, and their keys go into the encoder's in-flight set (covers a command buffer
    committed late). No frame-count pins.
  - builder pieces are never refused: made over the bound (`over_budget`, warning with held MB); only tracer fault
    pieces are refused at the bound.
  - builder root SRVs mapped read-only before the dispatch (`map_for_reads`), not learnt from faults.
  - unknown-buffer destination extent = header size_64b x 64 of the structure already there (rebuild/refit), else
    learnt, else 4 MiB; `structure_kb` in the BVH_LOG line sums the sizes seen (the measured need).
  - eviction down to 7/8 of the bound when it is met; default `XH_GPU_BVH_WIRED_MB=1024`.
  - unit tests (7): `test -p victory-gpu --lib --target aarch64-apple-darwin directory`, incl.
    `world_load_burst_holds_within_the_bound` (wa3's burst, 120 frames, 0 refusals, 0 over).
- The real size is NOT known yet: wa3's 330 MB/frame is our extents, not the title's need. The run's `structure_kb`
  and `held_mb` give it.

## Run wa4 (88df34f6) and the change after it (arm-rt2)
- wa4: refusals gone, 800 frames further; stall at frame 2834 (over_budget 9 -> 403,865, held 918 -> 1,486 MB);
  death at frame 2859: SIGBUS, host pc 0x8554e24a08 (translated code), fault 0x85157b7dde = guest rdi+8
  (rdi=0x85157b7dd6), caller chain exe+0x4f1301c / +0x4f12c2d (CPU object walk).
- The directory changes no CPU mapping or protection: its only system calls on title memory are Metal's
  newBufferWithBytesNoCopy (refuses ranges with a no-access page; never changes protection; buffers.rs measured
  that a replaced mapping under one leaves the CPU's new pages alone) and the buffer's release. mprotect /
  MAP_FIXED / mach_vm_remap on title memory are all in services/memory (vm.rs host_protect/wipe, phys.rs).
  0x...dde is only 2-byte aligned and macOS arm64 raises SIGBUS for alignment faults the translator's
  `unaligned` repair did not take (crash.rs) as well as for protection failures: an unaligned atomic or
  store-ordered access in translated code is the first suspect, NOT shown. A fault now prints the directory's last
  64 piece operations, '*' on any covering the address (`directory::fault_note`, hooked as `dbg::FAULT_NOTE`
  from crash.rs's arm64 fatal path: atomics, stack buffer, write(2)).
- The stall: piece() searched for room before asking Metal; halving of refused ranges went down to 64 KiB pages,
  each a full search and an over-budget count. Now Metal first, halving stops at 2 MiB, a search that found
  nothing to evict is not repeated until a completion or a piece changes (`searches_saved`), over counted only
  for pieces made.
- 1.5 GB held: every address in a stage's root constants inside a known title buffer was opened to that buffer's
  end (up to 256 MiB each). Now every destination/input starts at its learnt extent (header size if a valid
  structure is there, else 4 MiB), the buffer end only caps it; a drop past a recent destination in the same
  buffer doubles it, else opens the buffer as a pool.
- At the bound a builder piece waits up to 50 ms for committed command buffers to complete (`waited_ms`).
- structure_kb: only headers with version 6, size <= 256 MiB, elements <= nodes, nodes inside; one entry per
  address, removed when its piece goes (`structures` = count alive).
- Not done: true destination sizes from the builder's primitive counts (its root-constant layout is not decoded).
- Tests (10): `test -p victory-gpu --lib --target aarch64-apple-darwin directory`.

## Run wa5 (6356aca) and the change after it (arm-rt2): builder writes only where the title said
- wa5: bound held, 0 refusals; 2,074 valid structures alive = 392 MB at 118 s; died of a title access violation at
  exe+0xb7b9b (third different CPU object walk in three RT runs; main line without builders runs 300 s clean).
- Paths by which a builder store could land on non-destination memory before this change (all removed):
  (a) learnt extents: 4 MiB per unrecorded address, doubled on drops up to 256 MiB; (b) any address in a title
  buffer opened to the buffer's end (capped by (a)); (c) every 64-bit pair in root constants inside a title buffer
  opened for WRITES (inputs too); (d) "pools": a whole title buffer a dropped store fell in (up to 64 MiB) made
  writable, upload/CPU-shared buffers included; (e) writability never closed: a page stayed writable for the
  piece's life, after the build ended and the title reused the memory; (f) open ranges merged across neighbours.
  Left: (g) 64 KiB page granularity (a recorded range's first and last pages are writable whole; byte-exact needs
  the translator's guard to compare against ranges: a victory-shader change, a shader cache warm-up).
- Now: `host/src/bvh_hook.rs` hooks XboxBvhBuilder.dll's Build / RehydrateBatched(2)X / RehydrateX / Copy exports at
  import binding (module::resolve), records dest (size = the builder's own GetRaytracingAccelerationStructurePrebuildInfo
  on the build's Inputs, stream desc null), scratch (scratch or update-scratch size), source (updates), post-build
  info (16 B), copy dest (= source header size); then calls the export. BuildBatched2X not decoded: said once, not
  recorded. Only with XH_GPU_EMPTY_BVH=real (main.rs).
- directory: `Builds` (recorded ranges, newer replaces overlapping), `Directory::given` opens exactly the recorded
  range an address lies in (writable unless a source), held to the next commit; unrecorded addresses not opened,
  said once (64), counted (`unrecorded`); `Writes`: a write range is read-only again once its command buffer
  completed; no pools, no growth. Metal refusals remembered until remap.
- Tests (11), incl. `stray_builder_stores_change_nothing_outside_recorded_ranges`,
  `recorded_builds_replace_overlapping_older_ones`, `write_ranges_merge_and_close_when_their_command_buffer_completes`.
- Default bound stays 1024 MB: 392 MB of structures alive at 118 s plus builds in flight (wa5 held up to ~1 GB).

## Run wa6 (5f76b17f) and the change after it (arm-rt2)
- wa6: furthest run (diner, frame 2962, 173 s), wired 61-232 MB, no refusals; top level never built
  (num_elements 0: its builds go through BuildRaytracingAccelerationStructureBatched2X, unrecorded 624k);
  death: CPU read of 0x7c007c00fc00fc08 (half-float +-inf: builder empty bounds) at exe+0x4e8b4be.
- Batched2X decoded (GDK d3d12_xs.h, and the dll's own reads: stride 5*16, post-build count +0x30, descs +0x38):
  80-byte desc = build desc @0, NumPostbuildInfoDescs @0x30, pPostbuildInfoDescs @0x38, XDXR stream desc @0x40
  (SizeInBytes, pointer). Recorded like Build; the stream desc goes to the prebuild call (TAPU elements change
  the size). bvh_hook.rs.
- The +-inf death is TIME, not page edges: with XH_GPU_ASYNC=1 (lit.env) `finish_behind` (metal/exec.rs) made the
  run's bottom-of-pipe memory writes at submit time, before the GPU ran it (fences were already after completion,
  by the settler). The title reads those values as "GPU done" and reused scratch while builder stages still wrote.
  Page edges cannot do it: a correct builder writes only inside its ranges. Now a run that encoded a builder stage
  (`Run::by_address_writes`, set in draw.rs) leaves its bottom writes to the settler, after flush's wait for
  completion. Test: `exec::by_address_order`. Left: flush's patience (6 s, then 1 s) still gives up on a command
  buffer that does not finish and lets the title go on (no give-ups in wa6).
- Pace 2738->2784 (46 frames, ~55 s): lists +46.5 s of which binding +21.6 s and heap sync +18.3 s (scan 5.7, kept
  9.3), GPU waits +5.8 s, residency commits +2.5 s, the directory +0.4 s: host-side replay, not GPU, not directory.

## Run wa7 (54ec4594) and the change after it (arm-rt2)
- wa7: TOP LEVEL BUILT under the hook (2,418 elements, 7,199 x 64 B; 1,364 structures, 142 MB; wired 430-550 MB),
  frame 3286, 159 s; died reading 0x7fc0000080b40278 (float NaN over a pointer's top half) at exe+0x4faf538: the
  pointer is `[rsi+8] + i*0x170` loaded by fn 0x4faf4b0, i.e. a CPU array base overwritten.
- Recorded ranges reviewed: prebuild sizes larger than the title's allocation, a copy's size from a source header
  read before the GPU built it, 16 B post-build records (GetBVHCompactedSize writes an 8-byte size), 64 KiB edge
  pages: each only makes extra memory WRITABLE; a correct stage still writes only inside the title's own
  allocation. None writes by itself.
- What does write through: a piece names the physical pages that were there when it was made. The title's
  physical pages are remapped (phys.rs/vm.rs aliasing, decommit/commit); the directory kept pieces until remap
  (600 frames) and never heard of replaced mappings, so a later build at the same address wrote through the stale
  piece into pages the title had since given to other (CPU) memory. Now `buffers::replaced` (the memory service's
  listener) also queues the range for the directory, which evicts overlapping pieces at the next learn/bind
  (`remap_evictions` in BVH_LOG). NOT proven by a run: the fault note below is to name the writer if it recurs.
- Fault note: an unhandled title access violation whose pointer is float data prints, for each guest register
  holding an address, the recorded builder ranges (live and the last 4,096 records) around it, and the words
  near it sharing the bad value's top half with the range covering them (dispatch.rs -> dbg::FLOAT_POINTER_NOTE ->
  directory::float_pointer_note).
- ONE_RUN overlap (once, frame 1983, thread xh-gpu-held): two submissions encoding at once can interleave their
  command buffers, so a build reusing an earlier build's scratch in queue order could run against it: that can
  corrupt a structure (builder memory), not CPU memory. Not fixed.
- Tests: 14 directory + 1 exec ordering.

## After wa8/wa9 (merged as local/fexcore a10bc4e): collectors for the shadow picture (arm-rt2)
- wa8/wa9 ran 300 s clean; the stale-piece eviction was the cause (remap_evictions 2,469). The title's own picture
  still shows 16-px hair blocks: the mask is not yet a traced one.
- Collectors (one dumped frame, XH_GPU_DUMP / XH_GPU_DUMP_SECONDS):
  - `XH_GPU_DUMP_WRITES=<hashes>`: textures a compute program writes, copied after it (BMP + a log line), like
    `XH_GPU_DUMP_READS`. Every dumped target line now has `min_max` per channel; integer images get
    "bits set in an integer image" (`bits_set_pct`: the share of visibility bits set in a packed mask).
  - "XH_GPU_DUMP: a ray tracer's structure": each tracer bind of the dumped frame, its structure address, header
    (valid, size_64b, num_elements) and the recorded build that made it (or none).
  - Tile classes: the dumped frame's ordered dispatch lines (`XH_GPU_DUMP: draws of the frame in order`) carry the
    indirect records of the tracer/denoise dispatches the classifier wrote (group counts per class).
  - `unrecorded_by` in the BVH_LOG line: unrecorded addresses by stage / root UAV|SRV|constants / slot.
- Cost (wa9 vs wf5, per frame in the cell): +343 dispatches (builder ~110 binds, tracers ~11), heap syncs 12 -> 13,
  binding +145 ms, heap sync +129 ms (of which heap_kept +84), GPU ran +68 ms, directory 3.7 ms, residency +4.6 ms.
  Inference to check: the 16,384-slot tail on every view-heap mirror may be what makes each sync dearer
  (`XH_GPU_BVH_PIECES=2048` covers wa7-wa9's peak of 1,438 pieces).

## Run wa10 (5ee69a9a) read, and the change after it (arm-rt2)
- XH_GPU_BVH_PIECES=2048 removed the sync cost (heap_sync 255 -> 64 ms): default now 4096 (peak use 1,438).
  shortcut: the tail is still fixed per mirror, not grown with the pieces in use.
- (1) The shadow chain RUNS in the cell, in this order in the dumped frame 3348: 0c028454, CS_ShadowTileClassify
  9991e29f [10,8,1], CS_CalcRasterClassificationListCounts eae3498e, ..., GenerateShadowMasks _HairOnly 0a5ecfee and
  _NoHair 5cf00dc3 [160,90,1], then CS_TraceShadowRays_Checkerboard 559d9f01 and the denoise 0ea6fac3 as
  INDIRECT dispatches whose records are [0 1 1]: zero groups. XH_GPU_SHADOW_NO_RAYS was empty (wa10.env), so the
  title's own lists gave no tile to the checkerboard tracer. Other tracers do get work in the same frame
  (a1b20bc4 distant shadows 0x2bc groups, 17829ac7 0x1c, f607780a 1, 0873f80d 0). Why the classifier put no
  tile on the ray list is not known yet: the dumped frame now logs the class words as the classifier left them
  ("the shadow tiles' classes ...": ray_tiles, by_bit, the lists, b26 flags) without editing them.
  No "writes of" lines in wa10: the dump of written textures was not hit (its targets are buffers, or the
  indirect dispatch had nothing to run).
- (2) Structures: all 24 tracer headers were "valid=false" only because word 0 is 0 in this builder's top levels
  (version 6 was assumed): the test now takes 0 or 6; sizes/counts were plausible.
  Triangle inputs: LoadTriangles' root SRVs (slots 5-7) were not mapped before the stage ran: the directory
  learnt their pages from faults, i.e. AFTER the build's only dispatch: bottom levels were built from zeros.
  Now the hook records every build's inputs (instance descs, geometry transform/index/vertex ranges, AABBs) as
  read ranges, and an unrecorded root SRV in a known title buffer is mapped before the dispatch
  (`unrecorded_inputs_mapped`). Unrecorded constants pairs are no longer counted.
- Tests: 15 directory.

## Run wa11 (1b81fdc0, merged to the main line) read, and the change after it (arm-rt2)
- Real triangle inputs: bounce light in the cell. Hair blocks unchanged: the classifier marks 440 ray tiles
  (lists 18:58, 19:384) but 559d9f01 and 0ea6fac3 run as indirect dispatches of records [0 1 1].
- The writer of those records is CS_CopyShadowTileCounts 1b665832 (disassembled): one thread a list; count =
  sum of the per-chunk tile counts of that list; result = ceil(count * factor) stored at args + 32 * list (u43),
  where factor = b26 words 4/5/6 for lists 22/23/24 when bit 6 of b26 word 0 is set, else b26 word 7 for lists
  18/20 and word 8 for lists 19/21, 1.0 for the rest. In the dumped frame it runs before the tracer (order:
  classify, ResetMaterialTilesIndirectArgs 28153514, ShadowTileBalanceRTCost 7b2c3c1d, eae3498e list counts,
  CopyShadowTileCounts, ..., tracer); the dump's records are read on the CPU after a wait, so [0 1 1] was in
  memory then. wa11's b26 word 0 (flags) is 0x3f277f87: bit 6 clear, so lists 18-21 are scaled by words 7/8.
  Suspect, not shown: words 7/8 (a ray budget the CPU sets, or BalanceRTCost's result) are 0, or the tracer reads
  a list (22+) that is empty.
- Collector added: in a dumped frame "CS_CopyShadowTileCounts given" (its b26 words and the factors, the args
  buffer address) and, at each of 559d9f01 / 0ea6fac3, "a shadow ray dispatch's arguments against the records
  CS_CopyShadowTileCounts wrote" (every list's record, which list the dispatch reads).
- BVH_LOG: `valid` field: the header fields count only when valid (a header read mid-build gave 192 M elements).
- Tail still a fixed 4096 slots per mirror (not grown with use).

## Run wa13 (a753ee1d) read, and the change after it (arm-rt2)
- Factors are not zero (b26 words 4-8: 4.0 2.0 1.0 0.5 2.0). The records wa13 printed were from the WRONG buffer:
  CS_CopyShadowTileCounts reads its record buffer from the table at user data 4 + 0x7a0 (u30), stores list x at
  x*32 (x only; y and z are left as the title set them); u43 (what wa13 printed: 3:[0 20 0], 6:[0 0 117]) is the
  per-chunk counts it sums and clears, u39 the prefix sums. So "its_list=None" proved nothing.
- No buffer copy writes 0x745e4fff.. in the dumped frame (the only copies near are into 0x747d1ffe30), so the
  tracers' records are written by a program, most likely this one's u30.
- Ray list = 18 + bit 6 + 2 x bit 13 (eae3498e, hairshadow::lists_of). wa13's tiles have bit 2 (435) and bit 6
  (377) but never bit 13: lists 18/19 hold the tiles, 20/21 are empty. If the checkerboard tracer and its denoise
  read lists 20/21, they get zero by the title's own classification: then the question becomes why no tile gets
  bit 13 (to be read from the classifier 9991e29f), not the host.
- Now the dumped lines read u30, for 559d9f01, 0ea6fac3 and 0873f80d (RaytraceShadows_Mixed), with its_list.

## Run wa14 (dc583600) read, and the collector after it (arm-rt2)
- u30 (CopyShadowTileCounts' records, 0x747d1ff8b0+800) is right: 18:[29 1 1] 19:[690 1 1], 20-24 [0 1 1].
  The three tracers read elsewhere: 0873f80d 0x747572ffe0, 559d9f01 0x745e4fffc0, 0ea6fac3 0x745e4fffa0.
- By reading: no program between the copy and the tracers writes those pages (CS_WriteRasterClassificationResults
  b8f3f797 writes the tile lists, u43); the dump's copy lines skipped copies of 16 bytes or less (exec.rs
  `copy_memory`: `len > 16`), which is exactly the size of one 12-byte record. So the likely writer is a small
  CopyBufferRegion from a u30 record into the title's per-dispatch arguments, unseen; or a bottom-of-pipe write.
  The host's copy itself is ordered on the GPU when both ranges wrap in place, else on the CPU after a flush.
- Collector that cannot miss: in a dumped frame every copy (any size) and every bottom-of-pipe write is
  remembered by destination; at each shadow ray dispatch "who wrote a shadow ray dispatch's arguments" says the
  record there now, the title buffer it lies in, and the copy that wrote it (source, which u30 list, or "a
  bottom-of-pipe write ... made by the CPU", or "no copy of the dumped frames").

## Run wa15 (188952aa) read, and the collector after it (arm-rt2)
- The tracers' arguments are 32-byte title buffers written by NO copy: by CS_SetShadowMaskIndirectArgs 495c6013,
  which the ordered lines show right before each shadow ray dispatch (frame 3272: before 559d9f01, before
  0ea6fac3, and after the tiled raster kernels, before the 2nd round's CS_RaytraceShadows_Mixed). Disassembled:
  args.x (u50) = element 4 of the typed counter buffer u31, divided by (2 - bit 1 of b5 dword 0x88) when bit 0 is
  set; element 5 to u51 when its root constant is non-zero. So the checkerboard tracer's 0 is u31[4] == 0 (or the
  division), not a lost write; Mixed's first round reads a reset [0 1 1], its second the count written between.
- The mask programs 0a5ecfee / 5cf00dc3 write their packed mask (R32Uint 7680x90) as all 0xffffffff (min = max):
  "fully lit" everywhere; they run BEFORE the tracer in the frame, so they read the previous frame's (empty)
  trace. With no rays, the blocks come from the raster kernels' tiles, as hairshadow.rs describes.
- Collector: in a dumped frame "CS_SetShadowMaskIndirectArgs given": u31's address and words 0-7, b5 0x88, its
  root constant, u50/u51 addresses. Next: which program writes u31[4] (expected: a ray-tile counter of the
  classification), and why 0.

## The u31 counter (read while wa16 runs; arm-rt2)
- u31[4] and u31[5] are bumped by the mask programs themselves: CS_GenerateShadowMasks_Checkerboard_NoHair
  5cf00dc3 (and _HairOnly 0a5ecfee, 4 atomics each) do `buffer_atomic_add` of a wave's popcount at element 4
  (0x7a80) and 5 (0x7bd8) of u31 (table +0xe0), plus a umax at 0x7a20 and an add at 0x79b4: a plain typed
  uint buffer, no hidden UAV counter (no append/consume, no counter resource). They run right before
  495c6013, which reads element 4 with a typed load. CS_ClearShadowMask e22a5d3d clears it (same u31 slot).
- Lowering (victory-shader lower.rs ~12510): buffer atomics are raw accesses on the same view, byte =
  element x used-resource stride (4) + offsets: element 4 -> byte 16, the same dword the typed load of element 4
  reads. So the counter is in place; the hypothesis "a private counter" does not hold by reading. To be
  checked in wa16: that the mask programs' u31 and 495c6013's u31 are the same address.
- So the count is 0 because the mask programs find no pixel that needs a ray: their packed mask output is all
  0xffffffff. Next: which of their inputs decides "needs a ray" (the 80x45 R32Uint tile image they read,
  target 9, and the raster shadow images).

## The mask programs' ray decision (read from wa15 and the disassembly; arm-rt2)
- The 80x45 R32Uint image both mask programs read (target 9/10 in wa15) is NOT the class words: 5.86% zero
  texels and 5.48% bits set, where the classifier's words are 60% zero (2,150 of 3,600 on no list) with ~3% of
  bits set. So the buffer/texture aliasing hypothesis is not supported by the statistics (addresses not compared:
  the dump prints texture ids, not memory addresses).
- 5cf00dc3's decision (0x7888-0x7920): u31 element 3 is read as a float threshold (typed load, 0x78a8); over the
  wave, the mean and mean of squares of a per-pixel value v34 give a variance (0x78d4-0x78dc); a wave asks for
  rays (the atomic adds at elements 4/5, 0x79b4-0x7bd8) only if variance > u31[3] AND its word v35 != -1
  (0x78c4, 0x7914-0x7920: `v_cmp_ge_f32 threshold, variance` or `v35 == -1` branches past them). The packed
  mask is all 0xffffffff, i.e. every word is -1: so the per-pixel input that makes the word says "fully lit,
  no penumbra" everywhere, and no wave asks for rays. Next: which input v34/v35 come from (expected: the raster
  shadow kernels' per-pixel shadow, which the title leaves empty in interiors: then its ray request must come
  from another bit of that input), and what sets u31[3] (CS_ClearShadowMask e22a5d3d).

## Collectors for "which tiles are the boxes" (arm-rt2)
- Dumped frame, with XH_GPU_SCREENSHOT: `classes-<frame>.bin/.flags` and `lists-<frame>-title.bmp` also with
  XH_GPU_SHADOW_NO_RAYS unset; `tools/tile_overlay.py <dir> <frame> <present.bmp> [<shadow.bmp>...]` tints the
  presented picture's 16-px tiles by list and prints per-list mean/min/max of shadow images.
- Every draw into the sun shadow atlas (a depth target 4x as tall as wide) is an ordered dump line
  "atlas WxH cascade k | outcome | ps | geometry, scissor, viewport | call + records as executed".
- The atlas picture: XH_GPU_DUMP_READS of CS_ShadowRenderTiledCascades 191ecaed (it samples it); Mixed's output:
  XH_GPU_DUMP_WRITES of 0873f80d; the tiled kernels' per-pixel shadow: writes of 191ecaed.

## Run wa17 (44766dd3) read (arm-rt2)
- Atlas draws: 3,572 "atlas ... cascade k" lines, all ran, indirect records non-zero (c0 734, c1 1,532, c2 1,176,
  c3 130). The atlas (reads of 191ecaed, R16Uint 1280x5120) has mean 31,189, 2% zeros; its BMP saturates
  (x/(1+x)): cascades 0 and 1 are uniformly non-zero, 2 and 3 have zeros and structure. Raw per-cascade values
  are now logged ("a shadow atlas cascade's raw 16-bit values").
- Overlay (shared/wa17-cell-tile-lists-over-title-picture-003392.png): the shirt ("INMATE") and the hair are on
  RAY list 18 (red); the window's outside on ray list 19 (magenta); the rim of the shirt and the wall on raster
  list 2 (green); the head's inside on no list. The stair steps are the tile edges between list 18 and list 2 /
  none.
- CS_ShadowRenderTiledCascades' per-pixel shadow (R8, writes of 191ecaed): list 2 tiles 0 everywhere; ray tiles
  list 18 mean 0.019 (max 0.706), 19 mean 0.022: the raster kernels leave ray tiles alone (as they should).
- CS_RaytraceShadows_Mixed writes no texture (no "writes of" line): its result goes to a buffer. Which program
  composites ray tiles' result into the shadow the lighting reads is the open link. Collector added: at each
  shadow tracer dispatch "a shadow tracer's outputs and buffer inputs" (every UAV with its range, buffer SRVs).

## Run wa18 (12f8cac4) read (arm-rt2)
- Atlas near cascades hold varied depth (c0 10,399..35,007 mean 26,077; c1 to 65,535): near-cascade theory closed.
- Mixed writes u40, a 0x2a3000-byte buffer (1280 x 720 x 3), a different one on each of its two dispatches
  (0x8606480000, 0x8604ba0000). It is an ordinary table UAV, not a by-address store: the directory's guard does
  not see it. CS_ApplyCombinedDeferred's tables (dumped) bind neither address. Who reads it is not known yet.
- Collectors: `XH_GPU_DUMP_TABLES=all` dumps every program's bindings in the dumped frame (placed textures with
  their addresses, buffers); at CS_ApplyCombinedDeferred "a shadow tracer's output buffer after it ran":
  the last tracer output's bytes (zero / 0xff shares, mean, first 48).

## Run wa19 (f9e1bf7a) read: THE DEFECT, and the fix (arm-rt2)
- Mixed's output u40 (R32_UINT typed buffer, 691,200 elements) is all zero after it ran. From its disassembly
  (0x1d74-0x1e24) it stores only for a ray that hit (v14 != 0), and then always a word with bit 15 set: zero
  bytes = no ray hit anything. Its structures are valid (0x745cc38e00 14,442 x 64 B, 7,062 elements; recorded
  Dest). So the rays read structure memory as zeros.
- Why: the tracers learn structure pages from faults, and `Directory::map` mapped a fault page only if it lay
  in a title buffer the backend knows. The structures live in the builder's own sub-allocations (recorded by the
  hook, but no title buffer): wa19 progress `bvh_directory=.../7844/...`: 7,844 fault pages refused, faults noted
  1.5-2.5k every interval, never satisfied. Every BLAS/TLAS read outside the pieces a builder bind happened to
  hold read zeros: every ray missed.
- Fix: a fault page inside a recorded build range is mapped with that range (`fault_range`), read-only and
  evictable. BVH_LOG: `fault_pages_in_recorded_builds`, `fault_pages_refused`. Test
  `a_fault_in_a_recorded_structure_is_mapped_not_refused` (16 directory tests).
- Not shown by reading: whether the picture's blocks then go (Mixed's result has no reader in the dumped frame's
  bindings: if the hair stays blocky with hits stored, the consumer of u40 is the next thing).

## Run wa20 (24baf694) and the change after it (arm-rt2)
- 1,705 fault pages mapped through recorded builds, 6,772 still refused; no ray hits. builds_recorded 545,856 vs
  build_ranges 145 live: a structure's record was taken away by any later overlapping writer record (scratch,
  post-build, a copy) and by the 65,536-record cap.
- Now `Builds.structures`: every build destination, no count limit, removed only by a later overlapping
  destination or the memory service's replaced mapping (drain_replaced). A tracer's fault page in a live
  structure is mapped with that structure.
- Remap no longer evicts structure pieces: they were "dead" (no title buffer) and aged out (not refreshed by
  tracer reads) at every remap (`ages_out`). BVH_LOG: `refaults_within_600_frames`, `live_structures`.
- Not shown: the refused pages' addresses against the structures (not logged); `fault_pages_refused` flat and
  `refaults_within_600_frames` low are the run's check. Tests: 18.

## Run wa21 (c68ff177) hang, and the fix (arm-rt2)
- First world frame never ended (frames stay at 2014, title watchdog). Cause by reading: every record searched
  its overlaps with `map.range(..end).filter(end > at)`, a scan from the map's start: O(n) a record. Harmless
  while live records were ~145 (wa20); quadratic once `structures` had no count limit (hundreds of thousands of
  destinations a world load). `released` the same.
- Fix: `overlapping()`: the one entry beginning before `at` plus those beginning inside: O(log n + found) (the
  maps hold non-overlapping ranges). Test `records_cost_constant_work_however_many_structures_live`: 600,000
  records with 200,000 live structures, under 3 entries visited a record.
- The whole-structure-mapping suspect does not apply: a fault maps the 2 MiB window around the page, clamped to
  the structure (as for title buffers), not the structure whole.

## Runs wa21-wa23 stall: a self-deadlock (arm-rt2)
- `Directory::say` (the XH_GPU_BVH_LOG line, first written at the first builder stage) had
  `build_ranges = BUILDS.lock()...len()` and `live_structures = BUILDS.lock()...structures()` among one
  `tracing::info!`'s arguments: the first guard lives to the end of the statement, the second lock waits on it
  for ever (wa23's thread dump: Directory::say -> Mutex::lock, process idle). Added in c68ff177.
- Fix: `builds_counts()` takes the lock once before the line. Also the remap's `builds` guard is dropped before
  evictions. Test `the_log_lines_counts_take_the_build_lock_once` (one thread, 10 s timeout).
- Audit of every BUILDS lock in directory.rs: note_tracer (one temporary, own statement); builds_counts; record_build;
  float_pointer_note (try_lock); learn's remap (guard, dropped before evict); map (block scope); drain_replaced
  (block scope); given (one temporary). REPLACED: mapping_replaced and drain_replaced, each one short scope.
- Lesson: wa21's log already said "process idle" and "one stage, then nothing": a wait, not work.

## After wa25: method change (arm-rt2)
- Default back to the main line's (1b81fdc) structure handling: fault mapping through recorded builds / live
  structures and the "structure pieces never age out" rule are behind XH_GPU_BVH_STRUCTURE_FAULTS=1 (off).
- Validator (metal/validate.rs, XH_GPU_BVH_VALIDATE=1): walks the top level a tracer is given (header, box nodes,
  instances -> bottom levels at instance dword 15 << 8, triangle leaves finite) at encoding and after its command
  buffer completed; one line a second: top_valid, bottom_levels_valid n of m, pages_mapped k of total,
  first_failure. Tests: a_sound_world_walks_whole, failures_are_named_where_they_are.
- Snapshot (XH_GPU_BVH_SNAPSHOT=<dir>): the pages that walk read, once, with a manifest; `validate::load` /
  `reader` replay the walk offline (test a_snapshot_replays_the_walk).
- NOT built: the real-Metal harness that dispatches the translated tracer over a snapshot; the snapshot holds
  structure memory only (not the tracer's constants, argument buffers or ray inputs).
