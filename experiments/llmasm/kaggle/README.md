# llm.asm on Kaggle GPUs

Goal: run llm.asm's no-CUDA GPU path (direct `/dev/nvidia*` RM ioctls + raw kernels,
ported to Pascal in `../pascal`) on a Kaggle GPU. Kaggle now offers T4 x2
(Turing, sm_75); P100 is retired.

## K1: feasibility probe

`rmprobe.c` only talks to the driver: opens `/dev/nvidiactl`, `/dev/nvidia<N>`,
`/dev/nvidia-uvm`, allocates client / device / subdevice / VA space, registers
with UVM, lists the GPU's classes and maps the Turing usermode doorbell page.
No kernel is launched. If a container blocks the RM ioctls this fails at the
root client step.

From the laptop (kaggle CLI + credentials already set up):

    cd ~/1060/experiments/llmasm/kaggle && ./run_kaggle.sh probe

It pushes a private GPU script `llmasm-probe`, waits, and prints `probe.log`.
`pack.py` bundles the sources into the single file Kaggle runs.
