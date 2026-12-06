| config | env | exit | decode tok/s | vs base | same 64 ids |
|---|---|---:|---:|---:|---|
| base | BONSAI_PB_VARIANT= | 0 | 58.51 | +0.0% | yes |
| prep2_g4 | BONSAI_PREP2=4 BONSAI_PB_VARIANT= | 0 | 60.37 | +3.2% | yes |
| prep2_g8 | BONSAI_PREP2=8 BONSAI_PB_VARIANT= | 0 | 60.53 | +3.5% | yes |
| prep2_g16 | BONSAI_PREP2=16 BONSAI_PB_VARIANT= | 0 | 59.79 | +2.2% | yes |
| add_r2 | BONSAI_ADD_R=2 BONSAI_PB_VARIANT= | 0 | 55.17 | -5.7% | yes |
| add_r1 | BONSAI_ADD_R=1 BONSAI_PB_VARIANT= | 0 | 50.92 | -13.0% | yes |
| noconstinv | BONSAI_PB_VARIANT=noconstinv | 0 | 58.89 | +0.6% | yes |
combined: 61.42 tok/s vs base 58.51, same ids: yes
