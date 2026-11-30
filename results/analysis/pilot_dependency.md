# Pilot: dependency configuration

Gates were fixed before the pilot ran. All four are measured against the confidence arm on the same pilot proteins.

| configuration | firing | decision coverage | factorization gain | committed-probability cost | NFE | verdict |
|---|---|---|---|---|---|---|
| probe5 | 0.23 | 0.34 x | +0.000 x | +0.001 | 150 | reject: factorization, coverage |
| probe10 | 0.58 | 0.77 | +0.000 x | +0.001 | 200 | reject: factorization |
| probe5_phased | 0.39 | 0.61 | -0.000 x | -0.002 | 195 | reject: factorization |
| probe10_phased | 0.60 | 0.91 | +0.000 x | +0.001 | 290 | reject: factorization |

## Decision

**No configuration clears the gates.** That is the finding, not a reason to retune. Report the dependency mechanism as inert on this model, run experiment 3 with the arms that exist so the comparison is still made, and say in the paper which gate each configuration failed.

No frozen configuration was written, so the manifest keeps its placeholder arms.
