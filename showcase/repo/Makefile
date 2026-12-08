# Build everything that runs on the host. No CUDA toolkit: the GPU kernels ship as precompiled sm_61 cubins,
# and `make cubin` rebuilds them with NVRTC from pip (see docs/building.md).
CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wno-unused-function
PY      ?= python3
NVFLAGS := --use_fast_math -default-device -std=c++17

P := engine/pascal
B := engine/bonsai
T := engine/turing

BINS := $(P)/probe $(P)/qwen3_pascal \
        $(B)/bonsai_pascal $(B)/bonsai_serve $(B)/q2_bench $(B)/q8_bench $(B)/ptq1_bench $(B)/load_bench $(B)/tune_test \
        $(T)/tprobe $(T)/rmprobe

.PHONY: all cubin check-cubin selftest clean
all: $(BINS)

$(P)/probe: $(P)/probe.c
	$(CC) -O1 -Wall -o $@ $<
$(T)/%: $(T)/%.c
	$(CC) -O1 -Wall -o $@ $<
$(P)/qwen3_pascal: $(P)/qwen3_pascal.c $(P)/nvp.h $(P)/gguf_min.h
	$(CC) $(CFLAGS) -o $@ $< -lm
$(B)/%: $(B)/%.c $(wildcard $(B)/*.h) $(P)/nvp.h $(P)/gguf_min.h
	$(CC) $(CFLAGS) -o $@ $< -lm

# NVRTC 12.6 from pip reproduces the committed cubins byte for byte:
#   python3 -m venv .nvrtc && .nvrtc/bin/pip install "nvidia-cuda-nvrtc-cu12==12.6.*" "nvidia-cuda-runtime-cu12==12.6.*"
#   make cubin PY=.nvrtc/bin/python3
RTINC = $(shell $(PY) -c "import nvidia.cuda_runtime as m; print(list(m.__path__)[0] + '/include')")
cubin:
	cd $(B) && $(PY) ../pascal/build_cubin.py bonsai_kernels.cu $(NVFLAGS) -I$(RTINC) -I. -I../pascal
	cd $(P) && $(PY) build_cubin.py qwen3_kernels.cu $(NVFLAGS) -I$(RTINC)

# Rebuild in a scratch copy and compare with the committed cubins (nothing in the tree changes)
check-cubin:
	@set -e; d=$$(mktemp -d); cp $(B)/*.cu $(B)/*.cuh $(B)/*.h $(P)/*.cu $(P)/*.h $$d/; \
	cd $$d && $(PY) $(CURDIR)/$(P)/build_cubin.py bonsai_kernels.cu $(NVFLAGS) -I$(RTINC) -I. >/dev/null \
	       && $(PY) $(CURDIR)/$(P)/build_cubin.py qwen3_kernels.cu $(NVFLAGS) -I$(RTINC) >/dev/null; \
	cmp $$d/bonsai_kernels.cubin $(CURDIR)/$(B)/bonsai_kernels.cubin && cmp $$d/qwen3_kernels.cubin $(CURDIR)/$(P)/qwen3_kernels.cubin; \
	rm -rf $$d; echo "check-cubin: both cubins identical to the committed ones"

# CPU only: a synthetic GGUF and a protocol emulator stand in for the GPU engine (~20 s)
selftest:
	bash $(B)/serve_selftest/run.sh
	AGENTS=4 PORT=8318 bash $(B)/serve_selftest/run.sh

clean:
	rm -f $(BINS)
