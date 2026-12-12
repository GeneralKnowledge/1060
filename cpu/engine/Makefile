# CPU track engine. AVX2 + FMA + F16C only (the lab laptop's i7-8750H has no AVX-512 / VNNI).
CC ?= gcc
CFLAGS ?= -O2 -std=gnu11 -mavx2 -mfma -mf16c -mno-avx512f -ffp-contract=off -fopenmp -Wall -Wno-unused-function
LDLIBS = -lm

all: kbench ternc

kbench: kbench.c kernels.h
	$(CC) $(CFLAGS) -o $@ kbench.c $(LDLIBS)

ternc: ternc.c kernels.h gguf.h
	$(CC) $(CFLAGS) -o $@ ternc.c $(LDLIBS)

clean:
	rm -f kbench ternc
