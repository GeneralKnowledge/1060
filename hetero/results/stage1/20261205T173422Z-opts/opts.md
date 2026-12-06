| config | env | exit | decode tok/s | vs base | same 64 ids |
|---|---|---:|---:|---:|---|
| base | BONSAI_PB_VARIANT= | 0 | 58.49 | +0.0% | yes |
| prep2_g4 | BONSAI_PREP2=4 BONSAI_PB_VARIANT= | 0 | 60.44 | +3.3% | yes |
| prep2_g8 | BONSAI_PREP2=8 BONSAI_PB_VARIANT= | 0 | 60.61 | +3.6% | yes |
| prep2_g16 | BONSAI_PREP2=16 BONSAI_PB_VARIANT= | 0 | 59.82 | +2.3% | yes |
| add_r2 | BONSAI_ADD_R=2 BONSAI_PB_VARIANT= | 0 | 55.18 | -5.7% | yes |
| add_r1 | BONSAI_ADD_R=1 BONSAI_PB_VARIANT= | 0 | 51.07 | -12.7% | yes |
| noconstinv | BONSAI_PB_VARIANT=noconstinv | 0 | 59.00 | +0.9% | yes |
combined: 61.41 tok/s vs base 58.49, same ids: yes
