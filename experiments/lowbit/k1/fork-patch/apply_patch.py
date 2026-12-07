#!/usr/bin/env python3
"""Apply the K1 Pascal PTQ1_0 mat-vec to a PrismML llama.cpp checkout at d7b2896.
Usage: apply_patch.py <fork source dir>. Idempotent: refuses to patch twice."""
import pathlib, shutil, sys

src = pathlib.Path(sys.argv[1])
cuda = src / "ggml/src/ggml-cuda"
here = pathlib.Path(__file__).resolve().parent
mmvq = cuda / "mmvq.cu"
s = mmvq.read_text()
if "mmvq-ptq1-pascal.cuh" in s:
    sys.exit("already patched")
shutil.copy(here / "mmvq-ptq1-pascal.cuh", cuda / "mmvq-ptq1-pascal.cuh")

inc_old = '#include "mmvq-pq2_0.cuh"\n'
assert s.count(inc_old) == 1
s = s.replace(inc_old, inc_old + '#include "mmvq-ptq1-pascal.cuh"\n')

anchor = "    const int64_t s01 = src0->nb[1] / ts_src0;\n"
assert s.count(anchor) == 1, "anchor not unique: fork version differs from d7b2896?"
hook = r'''    // Lab K1: Pascal one-column PTQ1_0 path (mmvq-ptq1-pascal.cuh). GGML_CUDA_PTQ1_PASCAL=0 disables it.
    if (src0->type == GGML_TYPE_PTQ1_0 && y_layout == GGML_CUDA_Q8_1_SOA_ISUM && !ids && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
        ne02 == 1 && ne03 == 1 && ggml_cuda_ptq1_pascal_enabled()) {
        const int  cc_k1   = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const int  nb_k1   = (int) (ne00 / QK_PTQ1_0);
        const bool fuse_ok = !fusion || (!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                                         !fusion->shared_up);
        if (GGML_CUDA_CC_IS_NVIDIA(cc_k1) && cc_k1 < GGML_CUDA_CC_VOLTA && fuse_ok && ne00 % QK_PTQ1_0 == 0 && nb_k1 >= 32 &&
            (PTQ1P_R * nb_k1) % 32 == 0 && ne01 % (PTQ1P_NWARPS * PTQ1P_R) == 0 &&
            nb01 == (size_t) nb_k1 * sizeof(block_ptq1_0) &&
            ne10_padded / QK_PTQ1_0 * GGML_CUDA_PTQ1_Q8_WORDS_PER_KB * 4 <= 48 * 1024) {
            const dim3 grid_k1(ne01 / (PTQ1P_NWARPS * PTQ1P_R)), block_k1(PTQ1P_NWARPS * 32);
            const int    nwords_k1 = (int) (ne10_padded / QK_PTQ1_0 * GGML_CUDA_PTQ1_Q8_WORDS_PER_KB);
            const size_t smem_k1   = (size_t) nwords_k1 * 4;
            if (fusion && fusion->gate) {
                mul_mat_vec_ptq1_0_pascal<true><<<grid_k1, block_k1, smem_k1, stream>>>(
                    src0->data, fusion->gate->data, src1_q8_1_d, dst_d, (int) ne01, nb_k1, nwords_k1, fusion->glu_op, fusion->glu_limit);
            } else {
                mul_mat_vec_ptq1_0_pascal<false><<<grid_k1, block_k1, smem_k1, stream>>>(
                    src0->data, nullptr, src1_q8_1_d, dst_d, (int) ne01, nb_k1, nwords_k1, GGML_GLU_OP_SWIGLU, 0.0f);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

'''
s = s.replace(anchor, hook + anchor)
mmvq.write_text(s)
print("patched", mmvq)
