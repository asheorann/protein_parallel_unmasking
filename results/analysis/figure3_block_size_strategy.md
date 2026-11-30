# Figure 3: block size and selection strategy (25 %)

Primary comparison, fixed in advance: random block 10 against random block 1, on local RMSD over the shared windows.

| strategy | block | local RMSD, shared windows (A) | reference TM-score | secondary-structure agreement | sequence diversity |
|---|---|---|---|---|---|
| random | 1 | 3.562 | 0.288 | 0.320 | 0.860 |
| random | 5 | 3.616 | 0.273 | 0.369 | 0.857 |
| random | 10 | 3.266 | 0.280 | 0.390 | 0.857 |
| random | 25 | 3.676 | 0.277 | 0.359 | 0.856 |
| buried | 1 | 3.630 | 0.277 | 0.363 | 0.851 |
| buried | 5 | 3.600 | 0.270 | 0.355 | 0.858 |
| buried | 10 | 3.719 | 0.292 | 0.376 | 0.857 |
| buried | 25 | 3.773 | 0.274 | 0.344 | 0.861 |
| homogeneous | 5 | 3.631 | 0.273 | 0.392 | 0.863 |
| homogeneous | 10 | 3.749 | 0.278 | 0.342 | 0.860 |
| homogeneous | 25 | 3.720 | 0.282 | 0.332 | 0.863 |
