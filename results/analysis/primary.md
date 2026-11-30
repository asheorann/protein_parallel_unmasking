# The confirmatory comparisons

Each row is the paired difference over the ten reference proteins, seeds collapsed to one mean per reference. `resolvable` is the smallest paired difference this panel could detect at 80 % power: a `no difference` verdict only rules out effects larger than that.

| comparison | a vs b | paired difference | resolvable | verdict |
|---|---|---|---|---|
| block arrangement (primary_rmsd) | 3.266 vs 3.562 | -0.296 [-0.610, +0.005] | 0.464 | no difference |
| position selection (Pranam, required) (reference_tm) | 0.277 vs 0.288 | -0.011 [-0.030, +0.006] | 0.027 | no difference |
| family against exact residues (Pranam, required) (identity_free) | 0.060 vs 0.063 | -0.003 [-0.010, +0.003] | 0.009 | no difference |
| probe dependency against confidence (plddt) | 34.795 vs 32.992 | +1.802 [+0.194, +3.630] | 2.571 | a better |
| probe dependency against DAPD attention (plddt) | 34.795 vs 33.860 | +0.934 [-0.908, +2.900] | 2.915 | no difference |
| family-aware against family-hidden scoring (plddt) | 34.795 vs 32.974 | +1.820 [-0.655, +4.436] | 3.900 | no difference |
| mechanism diagnostic (primary) (mean_factorization_error) | 0.005 vs 0.005 | +0.000 [-0.000, +0.001] | 0.001 | no difference |

**The ablation at matched probe count**, which the manifest's placeholder pairing does not give:

| comparison | a vs b | paired difference | resolvable | verdict |
|---|---|---|---|---|
| probe10 vs probe10_family_hidden (plddt) | 32.974 vs 32.974 | +0.000 [+0.000, +0.000] | 0.000 | no difference |

## Experiment 2: arrangement of the same labels (secondary)

`primary_rmsd` is the endpoint, read on ONE shared set of windows for every arm. Lower is better.

| selection | block | primary RMSD | SSE agreement | Ref-TM | pLDDT |
|---|---|---|---|---|---|
| random | 1 | 3.562 | 0.320 | 0.288 | 33.0 |
| random | 5 | 3.616 | 0.369 | 0.273 | 33.4 |
| random | 10 | 3.266 | 0.390 | 0.280 | 33.9 |
| random | 25 | 3.676 | 0.359 | 0.277 | 34.0 |
| homogeneous | 5 | 3.631 | 0.392 | 0.273 | 35.4 |
| homogeneous | 10 | 3.749 | 0.342 | 0.278 | 35.6 |
| homogeneous | 25 | 3.720 | 0.332 | 0.282 | 33.7 |
| buried | 1 | 3.630 | 0.363 | 0.277 | 36.7 |
| buried | 5 | 3.600 | 0.355 | 0.270 | 36.6 |
| buried | 10 | 3.719 | 0.375 | 0.292 | 35.4 |
| buried | 25 | 3.773 | 0.344 | 0.274 | 33.9 |

## Experiment 3: decoding rules at 25 % (secondary)

All arms share one mask. `factorization` is the independent replay diagnostic, lower is better; `firing` is the share of steps where the rule changed the committed group.

| arm | NFE | firing | factorization | pLDDT | Ref-TM |
|---|---|---|---|---|---|
| confidence (Experiment 1) | 100 | 0.00 | 0.0053 | 33.0 | 0.288 |
| random | 100 | 0.99 | 0.0057 | 31.1 | 0.283 |
| margin | 100 | 0.99 | 0.0070 | 34.0 | 0.275 |
| attention_dapd | 100 | 0.05 | 0.0053 | 33.9 | 0.277 |
| probe5 | 150 | 0.27 | 0.0054 | 34.8 | 0.263 |
| probe10 | 200 | 0.63 | 0.0054 | 33.0 | 0.271 |
| probe10_family_hidden | 210 | 0.63 | 0.0054 | 33.0 | 0.271 |
| confidence_steps150 | 150 | 0.00 | 0.0050 | 35.1 | 0.279 |
| confidence_steps200 | 200 | 0.00 | 0.0046 | 35.0 | 0.277 |

## Experiment 3 at 100 % conditioning: the only cell with structural dynamic range

Experiment 1 put 25 % conditioning at the unconditional background, so this is where a structural endpoint can move at all.

| arm | pLDDT | Ref-TM | >=0.5 | factorization |
|---|---|---|---|---|
| confidence | 44.6 | 0.521 | 45.0 % | 0.0023 |
| probe5 | 47.9 | 0.565 | 60.0 % | 0.0023 |

probe5 vs confidence at 100 % (reference_tm) | 0.565 vs 0.521 | +0.044 [-0.042, +0.135] | 0.133 | no difference |

## Experiment 4: does conditioning buy speed (secondary)

The endpoint is forward passes to completion under a fixed entropy tolerance, NOT quality at a fixed budget. Binding caps a conditioned position's entropy, so a monotone fall in NFE with conditioning is the prediction.

| conditioned | NFE to completion | mean group size | pLDDT | Ref-TM |
|---|---|---|---|---|
| 0 % | 205.7 | 1.00 | 36.8 | 0.265 |
| 10 % | 205.6 | 1.00 | 34.5 | 0.277 |
| 25 % | 205.6 | 1.00 | 34.6 | 0.273 |
| 50 % | 205.6 | 1.00 | 32.8 | 0.280 |
| 100 % | 205.6 | 1.00 | 46.4 | 0.541 |
