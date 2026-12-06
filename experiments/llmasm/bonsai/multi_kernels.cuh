// multi_kernels.cuh - several independent sequences ("agents") decoded in lockstep over one copy of the
// weights (bonsai_serve BONSAI_AGENTS=N, multi_agent.h). Each agent has its own State, conv/DeltaNet ring
// slots and KV cache; agent a's token is column j of the shared mat-vecs, so one weight read serves all
// of them. The head's argmax of column j lands in bst->bestc[j] of a scratch State.

// after a lockstep pass: agent `st` takes the argmax of column `col` (one token, no drafts). The same
// bookkeeping as k_spec_amax + k_sv_accept with T = 1, nd = 0 (the server's one-token path), into this
// agent's info block: [0] pos before, [1] 1, [2] new pos, [3] ring before, [4] argmax, [8..12) next vtok,
// [12] sequence number.
extern "C" __global__ void k_mb_accept(State *st, State *bst, int col, uint32_t *info) {
    if (threadIdx.x != 0) return;
    uint32_t a = key_idx(bst->bestc[col]); bst->bestc[col] = 0;
    uint32_t pos = st->pos, np = st->n_prompt;
    st->amax[0] = a;
    st->nxt[0] = pos + 1 < np ? st->prompt[pos + 1] : a;
    for (int c = 0; c < 4; c++) { st->bestc[c] = 0; st->bestm[c] = 0; }
    info[0] = pos; info[1] = 1; info[3] = st->ring; info[4] = a;
    st->out[pos] = a;
    pos += 1;
    st->pos = pos; st->nacc = 1;
    st->ring = (st->ring + 1) % NRING;
    for (int c = 0; c < 4; c++) st->vtok[c] = pos + c < np ? st->prompt[pos + c] : (c == 0 ? a : 0);
    st->token = st->vtok[0];
    info[2] = pos;
    for (int c = 0; c < 4; c++) info[8 + c] = st->vtok[c];
    __threadfence_system();
    info[12]++;
}
