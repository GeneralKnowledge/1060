#!/bin/bash
# Runs on Kaggle: describe the container, then try the raw RM ioctls.
LOG=/kaggle/working/probe.log; [ -d /kaggle/working ] || LOG=probe.log
exec > >(tee "$LOG") 2>&1
echo "== host"; uname -a; id; grep -E 'Seccomp|CapEff|NoNewPrivs' /proc/self/status
echo "== driver"; cat /proc/driver/nvidia/version 2>&1
echo "== nvidia-smi"; nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total,pci.bus_id --format=csv 2>&1
echo "== devices"; ls -l /dev/nvidia* /dev/nvidia-caps 2>&1
echo "== container"; cat /proc/1/cgroup 2>&1 | head -5; ls /dev | head -40 | tr '\n' ' '; echo
echo "== toolchain"; gcc --version | head -1; command -v ptxas nvcc; ptxas --version 2>&1 | tail -1; nvcc --version 2>&1 | tail -1
ls -d /usr/local/cuda* 2>&1
echo "== rmprobe"
RC=0
gcc -O1 -Wall -o rmprobe rmprobe.c || exit 1
for g in 0 1; do ./rmprobe $g; r=$?; echo "rmprobe gpu $g exit $r"; [ $r -eq 0 ] || RC=$r; done
exit $RC
