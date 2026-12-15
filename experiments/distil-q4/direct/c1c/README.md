# C1c: activation statistics of Qwen4 on the cloud CPU

1. Build ggml-org/llama.cpp (tested at 17cc846, CPU only) with `moestat.cpp` added as `tools/moestat/`
   (CMake: `add_executable(llama-moestat moestat.cpp)` linked to `llama-common llama`, plus `add_subdirectory(moestat)` in tools/CMakeLists.txt).
2. `python3 make_text.py ITEMS RAW TEXT_DIR` (ITEMS/RAW from the capability benchmark's `build_bench.py --cache`; DEV items only).
3. `run_c1c.sh` (Qwen4 UD-IQ2_XXS from unsloth/Qwen4-35B-A3B-GGUF, ~27 min for 32.7K tokens on 4 cores).
4. `python3 analyze.py OUT_DIR --aware-layers 3,20,30 > out/C1C.md` (the aware part streams BF16 expert weights from HF).
