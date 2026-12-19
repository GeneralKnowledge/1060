# Engine-driven nvdriver fork for GP106: milestone 1

This fork has one goal: Bonsai on our GTX 1060 Max-Q (GP106, 10de:1c20, subsystem 1028:0886)
through nvdriver, at the stock-driver reference of about 61 tok/s for 9B decode or better. Each
change must make our engine run, run faster, run more reliably, or be safer to operate. Anything
else stays upstream.

The fork lives here as a patch set against pinned upstream commits; that was the decision of
2026-12-15. The acceptance test is the exact `../nvp.h` sequence, not CUDA tests.

**Out of scope:** other GPU generations; graphics or display; general CUDA compatibility beyond
our path; profiling that doesn't improve our measurements; broad refactors; other hardware
configurations; upstreaming for completeness.

**Measurements for every hardware step**, with the stock 550 engine as the control:

- memory bandwidth
- memory and core clocks under sustained load
- launch reliability
- 9B decode tok/s
- prefill speed and time to first token
- VRAM use
- repeated-initialisation stability

## Status of the six priorities (all cloud only; nothing has run on hardware)

| # | Priority | Status |
|---|---|---|
| 1 | GP106 RM compatibility | **Done in the model.** The whole `nvp_init` sequence passes on a GP106 node at upstream master ac1dd0b and at PR #1483 head 914ab2bc, the branch where GP106 CUDA has actually run. Ten back-to-back sessions (new process, full init, exit) each pass and leave no clients or resources behind. |
| 2 | 580 ABI in nvp.h | **Done** (PR 50). `NVP_ABI=580`, or chosen automatically on a 580-or-newer module. The 550 bytes are unchanged. Our UVM structs already match nvdriver's routes (INIT 16, MM_INIT 8, REGISTER_GPU 40, REGISTER_GPU_VASPACE 32, REGISTER_CHANNEL 56, CREATE_EXTERNAL_RANGE 24, MAP_EXTERNAL_ALLOCATION 9264 bytes). |
| 3 | GPFIFO scheduling | **Isolated, not fixed.** The cause is the missing GP10x graphics runtime on master (details below). |
| 4 | Memory clock and power | **Blocker located.** There is no GP106 memory-clock code anywhere, and the existing method needs a stock-driver trace of our board (details below). |
| 5 | QMD and compute launch | Not started. It needs priority 3, then hardware. |
| 6 | Cold-boot reliability | Not started. It needs hardware. A GTX 1060 3GB already shows intermittent cold-start cuInit failures on #1483 (issue #1593). |

## 3. Why GPFIFO_SCHEDULE fails on GP106 master

- The symptom (issue #1593, P106-090 on master d801036) is `RM_CONTROL 0xa06c0101` returning
  0x65 = `NV_ERR_TIMEOUT`.
- The RM side of that control is `src/nvidia/src/rmapi/channel.rs:4105` (`schedule`). It binds and
  enables each channel, then calls `submit_runlist_internal`. In the model this passes for our
  sequence, so RM bookkeeping is not the problem.
- The timeout comes from the hardware side in `src/nvidia/kernel/rmapi_engine.rs`. `runlist_submit`
  (line 10612) writes `RUNLIST_BASE`/`RUNLIST_SUBMIT`, then `runlist_wait` (line 10482) polls the
  runlist's pending bit (bit 20) for 50 ms (`runlist_wait_loop`, line 9510). On Pascal a timeout
  records `0x2284 + 8*runlist` as bring-up notes `0x4c4700de` and `0x4c4700df`. Those notes, from
  one hardware run, would confirm it.
- The root cause: master has no GP10x consumer graphics runtime at all. There is no
  `gp107_gr.rs`, `gp107_firmware.rs` or `gp107_pmu.rs` in `src/nvidia/kernel/`, so signed
  FECS/GPCCS never boot on GP106 and PFIFO never finishes the runlist. Every commit that makes
  GP106 work is only in the PR #1483 stack, 105 commits on base 5e519089, which is 634 commits
  behind master. The key ones are:
  - 2e91b8ba, which brings up signed GP107 graphics for CUDA
  - 190dd94e and 58794dd0, which extend that runtime to GP104 and GP106
  - 161cb870, which re-enables GR FIFO access (`0x400500`) after the FECS boot interrupt. The
    #1593 reporter says this write alone fixes PR #545.
  - 969a58ea, which admits GP106 to the BAR1 USERD runtime (the path our `map_obj` uses)
  - c3867073, which requires a valid scheduler mask before runlist updates
  - 6e5c5d1c, which waits for PRI_FIFO_EMPTY after the TLB invalidate
- The fork's base should therefore be #1483 (914ab2bc), not master. The RM model gives the same
  result for our sequence on both. Rebasing 105 commits (38.6K lines) onto master is upstream's
  job and out of our scope.

## 4. The memory-clock blocker

- Every Pascal memory-clock switch in #1483 is board-specific and generated from an mmiotrace of
  the stock driver switching P8 to P0 on that exact board, with an owner-approved capture:
  - GP102 (10de:1b06, `gp10x_mclk_p0`)
  - GP104 (10de:1b82 and 10de:1b80, `src/nvidia/src/gpu/gp104_mclk.rs`)
- Board IDs gate the scope in `src/nvidia/kernel/gp107_firmware.rs` (`prepare_runtime_clock`,
  `board_ids`) and in `src/nvidia/kernel/rmapi_node.rs` (`gp10x_clock_board`). GP106 is in
  neither list, so it stays at P8 (405 MHz). That matches the 11.8 to 13.1 GB/s memset in #1593.
  The one P0 attempt on GP106 hung CUDA.
- The closest template is the GTX 1070 Ti module, because it is GDDR5 like ours (`gp104_mclk.rs`:
  FBPA_04XX register sets, per-FBP `0x900050` speed bits, training-status poll, PMU SEQ script).
  Ours differs in three ways: 3 FBPs and a 192-bit bus instead of 4; a laptop board; and memory at
  about 3800 to 4000 MHz on the 130 W charger.
- What it would take: one owner-approved mmiotrace of the stock driver on our laptop, taking
  memory from P8 to P0, plus one of its first load after power-on for the cold path. It must be
  under stock 580 (the userspace nvdriver speaks), with the same tooling as `gen_gp104_mclk.py`.
  This needs root and a stock driver reload, so it waits for your explicit go. Until a GP106 trace
  exists, nvdriver cannot reach our bandwidth, so the ~61 tok/s target is unreachable.
- Power: the GP104 path also programs signed-PMU boost (`gp104_runtime_boost`, Boost 3.0
  governor). The laptop's 70 W cap and EC fan control are untested anywhere.

## Source map: each nvp.h call to its nvdriver path (master ac1dd0b)

| nvp.h call | nvdriver path |
|---|---|
| ioctl escape gate (size and node checks) | `src/nvidia/src/rmapi/escape.rs:76` `RULES` (NVOS46 must be 0x40), `:209` `route`; `rmapi/node.rs:912` `prepare` (copies the class's 580 parameter size, `abi::parameter_size`) |
| CHECK_VERSION_STR | `rmapi/client.rs:389` `perform_version_check`; the real module also enforces `driver_version_major_supported` (`client.rs:535`: 580/615/620/621 only) |
| REGISTER_FD | `rmapi/node.rs:143` `register_fd` |
| CARD_INFO | `rmapi/system.rs` (`ESC_CARD_INFO` 0xc8) |
| 0x205 GET_ID_INFO_V2 | `rmapi/control_table.rs:187` (32 bytes) → `rmapi/client.rs` `CMD_ID_INFO_V2` |
| NV01_DEVICE_0, NV20_SUBDEVICE_0 | `rmapi/gpu.rs` (device and subdevice classes) |
| NV01_MEMORY_VIRTUAL, LOCAL_USER, SYSTEM | `rmapi/memory.rs` (`alloc_video_scrubbed` :4038 for VRAM) |
| FERMI_VASPACE_A | `rmapi/vaspace.rs` |
| 0x2080014a GET_GID_INFO | `rmapi/control_table.rs:599` (268 bytes) → `rmapi/gpu.rs:4636` |
| KEPLER_CHANNEL_GROUP_A | `rmapi/channel.rs:2414` `group_alloc` |
| PASCAL_CHANNEL_GPFIFO_A | `rmapi/channel.rs:2690` `channel_alloc` (needs ≥368 bytes); the implicit SYNC/ASYNC shares that let us skip FERMI_CONTEXT_SHARE_A are made at `channel.rs:2838` (`kchangrpapiSetLegacyMode`) |
| 0x20801701 MC_GET_ARCH_INFO | `rmapi/control_table.rs:1067` (16 bytes) |
| PASCAL_COMPUTE_B | `rmapi/channel.rs:3400` `object_alloc` → engine `gr_object_alloc` |
| 0xa06c0101 GPFIFO_SCHEDULE | `rmapi/control_table.rs:104` (3 bytes) → `rmapi/channel.rs:4105` → `kernel/rmapi_engine.rs:10612` `runlist_submit` / `:10482` `runlist_wait` |
| RM_MAP_MEMORY (BAR1 ring, USERD via channel handle) | `rmapi/node.rs:1408` `map_memory`; Pascal USERD case at `node.rs:1438-1447` (`pascal_bar1_userd`) |
| RM_MAP_MEMORY_DMA | `rmapi/node.rs:1875` `map_memory_dma` |
| UVM ioctls (7) | `src/nvidia/src/uvm/ioctl.rs:157` `ROUTES` (sizes as listed under priority 2); `route_for_file` :404 |

## Next steps, in order

1. **Cloud.** Done 14:5xZ: `run_model.sh` runs #1483 (914ab2bc) first and master second; same result.
   The test already passes on both.
2. **Your decision.** Install the stock 580 userspace on the laptop. nvdriver needs it, and it is
   the last Pascal branch. Our engine already supports it via `NVP_ABI=580`. This needs a stock
   baseline rerun (61 tok/s check) before anything else.
3. **Your decision, root.** Capture the stock-driver memory-clock trace on the laptop (P8 to P0,
   warm and cold), then generate a GP106 module from it, modelled on `gp104_mclk.rs`, in the cloud.
4. **Your decision, the first nvdriver load.** Load nvdriver (the #1483 base plus our GP106 clock
   module) on the laptop with someone present. Run the `nvp.h` probe first, then the bandwidth
   test, then 9B decode against the stock control.


Next milestone (GP106 memory clock): see `MILESTONE2.md`.
