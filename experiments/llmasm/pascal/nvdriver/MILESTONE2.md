# Milestone 2: GP106 memory clock (P8 405 MHz -> P0) for our engine

Goal: on nvdriver, our GTX 1060 Max-Q (10de:1c20, subsystem 1028:0886, GDDR5) runs our
engine with DRAM at P0, so 9B decode gets back to the stock-driver ~61 tok/s. Today nvdriver
leaves GP106 at 405 MHz (issue #1593: memset 12-13 GB/s), which costs us roughly 10x on a
bandwidth-bound engine. Base: nvdriver PR #1483 at 914ab2bc (the only stack with the GP10x
runtime); read with `git show 914ab2bc:<path>`.

Nothing in this milestone loads nvdriver. Hardware steps are the stock-driver trace only,
with the user's explicit approval (given 14:30Z, scheduled after the laptop queue drains).

## 1. Why GP106 stays at P8 today (source chain at 914ab2bc)

| Step | Where | GP106 today |
|---|---|---|
| Signed PMU/GR runtime starts | `kernel/adapter_start.rs:3027` (GP102/104/106/107) | yes |
| Runtime with clock control? | `adapter_start.rs:2987` `runtime_clock_chip()` -> `src/gpu/gp107_boost.rs:19` | **no**: only GP102, GP107, GP104 with `gp104_runtime_boost=1`. GP106 takes `run_runtime(..., None)`, "the card stays at its boot clocks" (comment at 2862) |
| Board gate | `kernel/gp107_firmware.rs:2095` `prepare_runtime_clock` | GP106 has no `board_ids` entry and takes the non-GP102 VIN/ACPI path (GP107's) |
| MCLK scope | `kernel/gp107_pmu.rs:3141` `mclk_in_scope` -> `gp104_in_scope` / `verify_gp102_strap0` | neither accepts boot0 arch 0x136 |
| MCLK replay | `gp107_pmu.rs:3039` `run_gp104_steps` (data in `src/gpu/gp104_mclk.rs`) | no GP106 board in `gp104_mclk::BOARDS` |
| hwmon live clocks | `kernel/rmapi_node.rs:1978` `gp10x_clock_board` | GP106 absent (telemetry only) |

So there is no GP106 bug to fix: GP106 has no memory-clock implementation. Every working
Pascal board got one the same way: an owner-approved mmiotrace of the stock 580 driver doing
the switch, turned into a per-board step list plus headless PMU SEQ scripts.

## 2. The template: GP104 GTX 1070 Ti (GDDR5), `src/gpu/gp104_mclk.rs`

GP104 GDDR5 is the closest relative of our GP106 GDDR5 (GP102 is GDDR5X with a hand-built
SEQ generator in `gp10x_mclk_p0.rs`). The GP104 module is pure data plus a small step
interpreter that is already generic:

- `Step` list per transition: `Fbpa050(high)` (RMW bits 15:8 of `0x900050 + fbp*0x4000`:
  0x04 slow, 0x10 fast), `Pairs(FBPA_04XX_*)` (six `0x9a04xx` timing words for SAFE/P5/P0),
  `Write(0x137300, ...)`, `Write(0x132000, ...)` (PLL control), `Seq(script, id)` (headless
  PMU SEQ script uploaded to the SEQ surface at `0x206f60` and run via RPC unit 0x02),
  `CheckTraining` (`0x900974 + fbp*0x4000 & 0xf == 0` on every FBP), `WriteIf`, training
  pattern RAM writes.
- `UP_P8_TO_P0` (13 steps), `DOWN_P0_TO_P8` (29 steps via P2 and P5), and `UP_COLD_P8_TO_P0`
  (30 steps from a power-on card: `COLD_FB_INIT` 66 writes, training patterns, two extra load
  scripts, four one-time `WriteIf` clock/FB writes).
- Entry guards refuse to switch from an unrecorded state: warm P8 = `0x132000 == 0x98010002`,
  `0x132024 == 0x00043b01`, counter 395-415 MHz; cold = `0x132000 == 0x18010000`. Upstream
  learnt this the hard way: replaying warm steps from a cold card broke the next CUDA context.
- Scope guard (`gp104_gddr5_scope`): boot0 arch, PCI id in `BOARDS`, RAM strap
  (`0x101000 & 0x3c`), FBP count (`0x22438`), no subpartition fused off (`0x21c00`).
- Scripts are made headless by dropping the display preamble, opcode 0x34 and
  `0x61xxxx-0x63xxxx` writes; tests check that and that each script ends in EXIT.

The GTX 1080 entry shows the cost of a second board: its own scripts, its own FBPA sets
(shared with GP102), pad calibration patching (`PAD_CAL_REGS`), a `BOARDS` row.

## 3. What must be discovered for our GP106 (and where each comes from)

| Item | GP104 value | Ours: source | Expected |
|---|---|---|---|
| Board id gate | `0x1b82_10de` | known | `0x1c20_10de` (+ subsystem 1028:0886 as extra gate) |
| boot0 arch | 0x134 | known (`gddr5x_timings.rs:691`) | 0x136, boot0 0x136000a1 |
| FBP count / stride | 4 / 0x4000 | trace (`0x22438` read) | 3 (192-bit) / 0x4000 |
| Subpartition fuse | 0 | trace (`0x21c00`) | must read 0; anything else = refuse |
| RAM strap | 0 | trace (`0x101000`) | record; refuse others |
| `0x900050` speed field | 0x04 / 0x10 | trace | likely same (GDDR5) |
| `FBPA_04XX_SAFE/P5/P0` | 6 words each | trace | board-specific timings |
| `0x137300`, `0x132000` writes | fixed | trace | likely same shape |
| SEQ scripts (retrain, P8->P0, P0->P2, P2->P5, P5->P8) | 5 scripts | trace (PMU SEQ surface writes), made headless | Max-Q may skip P2/P5 |
| DRAMPLL coeff for P0 | in script | trace; cross-check `mclk_khz()` decode | Max-Q P0 ~3802 MHz (not the desktop 4004) |
| Training status mask | 0xf | trace | depends on subpartitions per FBP |
| Warm P8 entry state | `0x98010002` / `0x00043b01` | trace (driver's own reads) | record |
| Cold entry state + cold steps | run42 | trace of a power-on load | see 4 |
| Pad calibration patching | 1080 only | trace (`0x9a0b04..18` read-then-write?) | check |
| Core clock path (VIN fuses, ACPI VBIOS clock/voltage tables) | GP102-style for GP104 | source + ACPI _ROM | GP106 should take the existing GP107-style path (`read_vin_fuses` non-GP102 reads gpc0/gpc1 = GP106's 2 GPCs per nvgpu `hw_fuse_gp106.h`); needs a module test with our VBIOS |
| Runtime-PM / D3cold | desktop, n/a | `run_control.sh` env section (now records it) | Optimus laptop: if the dGPU drops to D3cold between sessions, every load is a cold entry |

Not needed for our engine: display, PCIe gen switching, fan tables, boost3 overclock ladders,
hwmon (nice to have only).

## 4. Hardware step (approved, after the queue drains): stock 580 trace

`laptop/capture_mclk_trace.sh --yes` on stock 580.178.04 reloads the stock driver under
mmiotrace and runs our own 9B decode (not CUDA), so the trace shows exactly the
transitions our engine's load triggers: idle P8 -> P0 under load -> back to P8 (40 s idle
tail, so the down-switch is in the trace). It records runtime-PM state before and after the
reload. Whether the reload is a warm or a cold entry is read from the trace itself (first
`0x132000` read). If it was warm, the cold path needs one more capture right after a power-on
with nvidia not auto-loaded for that boot (one-time `modprobe.blacklist=` at the GRUB
prompt, or the laptop's D3cold if the analysis shows the GPU loses state there). That second
capture is a separate ask.

## 5. Cloud work after the trace (no hardware)

1. Run upstream `tools/analyze_mmiotrace.py` on the trace and write our own extractor for the
   step list and scripts (the GP104 module names `gp104-boost/mclk/gen_gp104_mclk.py`, which is
   not in the nvdriver tree); fill the table in section 3.
2. Add a `gp106_mclk.rs` board module (data + `BOARDS` row) shaped exactly like GP104's,
   with its own scope guard (arch 0x136, `0x1c20_10de`, subsystem `0x0886_1028`, 3 FBPs,
   strap, fuse), warm and cold entry guards, and the generic `Step` interpreter unchanged.
3. Gate it like GP104: `runtime_clock_chip` admits GP106 only with a module parameter
   (`gp106_runtime_boost=1`, default off), and `prepare_runtime_clock` adds GP106 board ids.
4. Offline tests before any load, all in the model harness (`run_model.sh`, PR #1483 base):
   scripts headless and ending in EXIT, sizes within `SEQ_MAX_WORDS`, FBP loop covers 3 FBPs
   only, scope guard accepts only our recorded probe values and rejects 1060 3GB/desktop/P106
   variants, entry guards reject everything but the recorded states, step replay against a
   recorded register file reproduces the trace's write sequence byte for byte, and the
   `ours_engine` RM sequence still passes on both revisions.
5. Only then: first nvdriver load (approved, someone present), MCLK switch off first, then on.

## 6. Risks

- Max-Q laptop specifics (lower P0 MCLK, Dell power limits, Optimus D3cold) are not covered
  by any upstream board; nobody has reported a laptop Pascal on nvdriver.
- The P106-090 report (#1593) says a P0 attempt hung CUDA. Our guards (entry state, scope,
  training check, default-off parameter) are the mitigation; a wrong replay can still hang
  the GPU, which is why the first load needs someone at the laptop.
- If the trace is cold-only or warm-only, half the transitions need a second capture.
