# Turing (sm_75) driver layer

`nvt.h` is the Turing twin of `../pascal/nvp.h`: same API, so the engines compile unchanged with it in place of
`nvp.h` (TURING_CHANNEL_GPFIFO_A `c46f`, TURING_COMPUTE_A `c5c0`, QMD v02_03, client-owned USERD, usermode
doorbell, async subcontext, driver 580 structure sizes). It was developed and measured on Kaggle's Tesla T4s
(driver 580.178.04, open kernel module); see `docs/gpu-generations.md` and `docs/lab-notes/kaggle-t4.md`.

- `rmprobe.c`: driver-only probe (client, device, VA space, UVM, doorbell page; no kernel launch).
- `tprobe.c`: launches a raw sm_75 kernel from PTX (needs `ptxas`) and checks it.
- `spill_scan.py`: lists kernels in a cubin that spill registers (refused at load).

Experimental in this repo: the T4 results were measured with the lab's Kaggle branch, whose engine is a few days
apart from the snapshot here. To try it, rebuild the kernels for sm_75 (`ARCH=sm_75` for `build_cubin.py`) and copy
`nvt.h` over `engine/pascal/nvp.h` in a scratch copy of the tree. Both engines compile that way.
