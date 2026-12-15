# Our engine against nvdriver's RM model (cloud only)

[nvdriver](https://github.com/nvdriver/nvdriver) is an MIT-licensed Rust replacement for NVIDIA's
kernel module. It speaks the R580 RM ABI. This directory checks, with no GPU and no kernel module,
whether its RM layer would accept the raw ioctl sequence that `../nvp.h` sends. That sequence is
`nvp_init`, plus `gpu_alloc` for the GPFIFO ring and the error notifier, plus `map_obj` for USERD.

- `ours_engine_test.rs` transcribes that sequence byte for byte, with nvp.h's struct layouts and
  values. It replays them through nvdriver's control node (`ControlNode::prepare` and the ioctl
  execute path, the same path its own libcuda replay tests use). The GPU is GP106 with the laptop's
  identity: PMC_BOOT_0 0x136000a1, 10de:1c20, subsystem 1028:0886.
- `run_model.sh` clones nvdriver once, then for each pinned revision makes a disposable git worktree,
  appends the test there, and runs it; an exit trap removes the worktrees even when a build or test
  fails, so the clone's tracked files are never modified. Default revisions: PR #1483 head 914ab2bc
  (primary base) then master ac1dd0b (secondary). `REVS=<sha>` runs one. `RESULTS.txt` is the
  output for both (2026-12-15); they give identical results.

## Result (identical at 914ab2bc and ac1dd0b)

| Layout | Failing RM steps | What fails |
|---|---|---|
| 550 (what nvp.h sends on the laptop today) | 3 | MAP_MEMORY_DMA is refused at the escape (EINVAL: NVOS46 is 56 bytes, nvdriver requires exactly 64), twice. GPFIFO_SCHEDULE returns INVALID_ARGUMENT (2 bytes sent, 3 required). |
| 580 (`NVP_ABI=580`, the kaggle/nvt.h sizes) | 0 | Everything passes: root, device, subdevice, virtual memory, VA space, GID, channel group, VRAM ring with BAR1 map and GPU map, sysmem notifier, PASCAL_CHANNEL_GPFIFO_A, MC_GET_ARCH_INFO, PASCAL_COMPUTE_B, GPFIFO_SCHEDULE (the runlist is submitted), and the channel-handle USERD map. |
| Control: the 580 layout on the harness's V100 | 2 | PASCAL_COMPUTE_B and PASCAL_COMPUTE_A are refused (INVALID_CLASS). This shows the model checks classes per architecture, so the GP106 pass is meaningful. |

The 550 VA space (48 bytes) and channel parameters (360 bytes) are accepted, but nvdriver copies its
580 sizes (56 and 368). On real hardware it would read 8 bytes past our struct, into pasid and
tpcConfigID. The model accepted both zero and 0xAA in those bytes. That is why the 580 layout must
be selected explicitly rather than relied on by accident.

`nvp.h` now selects the 580 layouts on a 580-or-newer module, or with `NVP_ABI=580`. The 550 path
sends the same bytes as before. The version guard is unchanged and stays conservative: only
550.163.01 runs unless `NVP_ALLOW_UNTESTED_DRIVER=1` is set. The 580 layouts are model-tested,
not hardware-tested. The laptop scripts set that override for exactly one other version, stock
580.178.04 (the approved control and trace runs), write that into their output, and refuse any
other version; nothing sets it for nvdriver.

## What this does not show

- **Hardware.** The hardware side is a recording fake. GPFIFO_SCHEDULE passes here, but on a real
  GP106 with nvdriver master it fails (status 0x65, nvdriver issue #1593). QMD launches,
  SET_PROGRAM_REGION, local memory, the PTE kinds and the GR context are not modelled. Neither are
  memory clocks: on GP106 they stay at P8, which is the real blocker for our bandwidth-bound decode.
- **UVM.** The UVM node is not replayed. Its two effects on RM are applied by hand, as nvdriver's
  replay tests do: the page directory set by REGISTER_GPU_VASPACE, and the context-bound flag set by
  REGISTER_CHANNEL.
- **CARD_INFO.** CARD_INFO still shows the harness's V100 PCI id. The RM facts (architecture and
  class table) are the GP106 ones.
- **The vendor caveat.** The test harness's CHECK_VERSION_STR accepts "550.163.01". The real module
  refuses any userspace major other than 580, 615, 620 or 621 before a device opens
  (`driver_version_major_supported`).
- **The map harness.** MAP_MEMORY_DMA runs with `NoEngine`. The harness's RecordingEngine refuses
  every VRAM page-table write, on the V100 too, so with it every VRAM map fails whatever the caller
  sends (`OURS_RECORDING_ENGINE_DMA=1`).

## Milestone 1 (fork scope, GPFIFO and memory-clock findings, source map)

See `MILESTONE1.md`. `RESULTS.txt` now also covers 10 repeated sessions (new process, full init,
exit): all pass with no leaked clients or resources. The same three tests pass unchanged on
nvdriver PR #1483 (914ab2bc), the branch where GP106 CUDA has run on hardware:
`NVDRIVER_REV=914ab2bc ./run_model.sh`.
