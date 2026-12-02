# Final GPU run — protocol v3

**Read this instead of RERUN_V2.md.** The earlier document is retained for history; v3 defaults to `results/rerun_v3/`. Original results and v2 outputs are untouched. No training, no new reveal-group sizes, no new checkpoint. Use the original trained `ckpt/clustered_cath/dms6.pt` (weights not included here), original masks, and deposited CATH PDBs. Restore the PDBs to `data/cath_domains` and cache the ESMFold and DPLM-150M weights before the GPU window. Keep a copy of the exact environment and checkpoint identity. Original generation JSON identifies the checkpoint by path and config fingerprint; it does not expose a separately verifiable historical weight hash. New MDM captures and generation store SHA-256.

## Before GPU allocation

From the repository root:

```bash
bash run/rerun_v3.sh preflight
python tests/smoke_test_gpu.py --ckpt ckpt/clustered_cath/dms6.pt
```

The latter is best done with the real checkpoint on GPU, but can run on CPU. Preflight checks mask counts, tests, historical results, coordinate mappings, checkpoint presence and `tmtools`. For DPLM, use the official ByteDance repository and its dependencies, https://github.com/bytedance/dplm. Pre-cache `airkingbd/dplm_150m`. If the environments conflict, generate in the DPLM environment, then fold in the original one. Perform a real one-sequence preflight on actual DPLM (not the mock used in local tests):

```bash
RERUN_OUT=/tmp/dplm_v3_smoke python -m protein_conditioning.rerun.generate --model dplm --fractions 25 --limit 1 --seeds 0 --steps 10
RERUN_OUT=/tmp/dplm_v3_smoke python -m protein_conditioning.rerun.generate --model dplm --fractions 0 --arms native --limit 1 --seeds 0 --steps 10
```

Verify the installed upstream API. Native generation uses the public `generate` interface as in upstream `generate_dplm.py`, with `gumbel_argmax`, BOS/EOS pinned and native remasking/resampling. The controlled adapter uses the same absorbing schedule as MDM; DPLM receives family restrictions only at the output. All sequences are checked for length/canonical vocabulary and applicable constraints. Native requested iterations are recorded, not guessed NFE (upstream may resample and bypass module hooks). The default 100 iterations compares decoding policies at equal requested iterations, not the original published 500-iteration benchmark, and not equal measured NFE. Native noncanonical tokens cause a clear error rather than silent repair. DPLM model identifier is recorded; archive the downloaded weight revision and installed source commit separately.

## Execution order

Each stage is separately executable. Do **not** submit the entire list blindly if only 30 minutes remain. `SEEDS="0 1"` is the default for new sequences; set `SEEDS="0"` and/or `LIMIT=5` **before** starting a run if needed, and use the same subset for all new arms. These are exploratory small panels, not a substitute for five seeds. `FOLD_BATCH=4`, `DEVICE=cuda`, `CKPT=...`, `PYTHON=...`, `RERUN_OUT=...` are configurable. Use a fresh output directory for changed configs. Re-running generation with an unchanged config resumes completed cells; changing reference/seed settings in-place is rejected. Do not delete old results or run legacy preparation scripts that overwrite the original panel.

### 1. Native structural reliability control (first)

```bash
bash run/rerun_v3.sh native
```

One ESMFold instance for both 10 final and 3 pilot references, plus full untruncated domains where uniquely mapped. Score the exact native sequence against the experimental reference, and the original truncated region inside the full-domain prediction. Primary reporting includes all references, then native-evaluable (native TM >= .5), complete domains, and their intersection. Native TM is not a physical foldability ceiling. The full-parent-chain context experiment is not included (requires separate chain sequences and residue mapping). Retain failures rather than silently excluding based on generated results.

### 2. Pilot tau and attention diagnostics

```bash
bash run/rerun_v3.sh info
bash run/rerun_v3.sh pilot
```

Information: fixed 10% evaluation residues, all identities masked, nested true and shuffled supplied families at 0/25/50/70/90%, three independently fixed mask orders per reference. Save per-position native NLL in bits, entropy, accuracy and full probabilities. This is a one-state conditional prediction test of the explicit family channel, not likelihood of whole sequences or physical folding. Improvement is not guaranteed. DPLM output projection cannot directly change unconditioned logits in this all-masked test; do not compare its unchanged logits as evidence against DPLM.

Pilot: reconstruct original confidence states at 0/20/40/60/80 and +5 on three pilot references, seed 0. Recompute proposals with common deterministic Gumbel vectors; not exact historical proposals. Capture directed raw pairwise TV, known masks, proposal tokens, argmax probe identities, and same-state attention-derived scores. Sweep empirical p50/p75/p90/p95, .30, 1.01. 1.01 disables numeric rejection but retains unknown-cache restrictions. Five shuffled realizations per refresh preserve per-row known entries and values; cached controls persist for the +5 state. All selectors retain original group sizes. Independent scoring uses sampled proposal identities, not the argmax probe values, and evaluates leave-one-out TV on each selected group. A sensitivity surrogate, not exact mutual information or total correlation.

The pilot screen requires >=10% relative independent-TV reduction versus confidence, true reduction larger than coverage-only and average shuffled reduction, probability cost <= .05, and numerical veto observed. Pick the largest reference-paired reduction among eligible thresholds. A small pilot screening rule, not significance. `pilot/frozen_tau.json` records accepted/rejected, actual tau, capture checkpoint and probes. Final generation refuses mismatched configuration; it is never tuned on final structural outcomes. If rejected, spend remaining GPU time on DPLM; an explicitly labeled exploratory run is possible with `--exploratory --tau VALUE`, not automatic.

Attention audit is CPU-only after capture: compare symmetric rescaled attention to directed measured TV on the same measured pairs, within-state Spearman and top-decile AUROC, alongside negative sequence distance; report conditioned/unconditioned target strata and fresh/stale states separately. Correlation is not proof of independence. We do not retune or reproduce DAPD's full published sampler in this extension.

### 3. Final mechanism + new dependency sequences (only after accepted pilot)

```bash
bash run/rerun_v3.sh final-mechanism
bash run/rerun_v3.sh dependency
bash run/rerun_v3.sh trajectory
```

Final capture on the ten existing final references tests ONLY the frozen tau, with the same controls and no retuning. These references were already inspected under the original protocol, so call this a revised follow-up on a separate evaluation panel, not a pristine confirmatory holdout. Full generation uses true/coverage/shuffled/family-hidden arms (same steps and probes; family hidden requires extra baseline inference). Family-hidden scoring follows the original implementation: hiding labels can change probe identities, so this is not a pure fixed-probe-identity ablation. Use original 100-step and 200-step confidence controls on matching reference/seed keys; if actual NFE differ, report that. Do not claim equal wall-clock from equal NFE. If needed, generate a new matched control:

```bash
python -m protein_conditioning.rerun.generate --model mdm --fractions 25 --arms matched --matched-steps 200 --seeds 0 1
```

Trajectory evaluation independently replays 20 predetermined step indices (0,5,...,95) of seed 0 for every completed sequence in relevant arms and original confidence. It advances every recorded step, scores only selected multi-residue groups, verifies reconstruction, retains per-step TV and actual diagnostic evaluation counts. Different trajectories encounter different states; report alongside final shared-state mechanism test. Save each replayed cell. Original confidence replay assumes the supplied MDM checkpoint is the historical one.

### 4. DPLM priority conditions and optional partial fraction

```bash
bash run/rerun_v3.sh dplm
# if GPU budget permits
bash run/rerun_v3.sh partial
```

DPLM absorbing 0/25/100%, native unconditional, full shuffled family pattern, exact 25%; optional both models at 70%. All true family and exact masks are identical across models. 100% shuffled pattern retains family composition. At 10 refs x 2 seeds, the six core DPLM arms need 120 sequences, plus 40 for optional 70% comparison. No assumption that actual runtime fits your allocation: the absorbing sampler generates one protein at a time and DPLM may be expensive. Time a real run. Reduce seed/reference count consistently rather than drop the native or composition control. If one arm fails, other completed cells remain available; use individual CLI commands from the script to continue. Preserve all completed outputs.

### 5. Fold and CPU analysis

```bash
bash run/rerun_v3.sh fold
bash run/rerun_v3.sh cpu
```

Fold new cells (even completed cells from an interrupted generation condition). ESMFold loads once for this invocation, saves each batch. Native and later generated folding are intentionally separate invocations so the native-control results land first. Use `--native --generated --panel both` directly if all sequences already exist and you want one model load for both. Use `--conditions` to prioritize specific condition files. No repeated ESMFold needed for CPU reanalysis of saved predictions. `cpu` recomputes legacy reference and unrelated-reference TM from stored coordinates with the same full-length reference-normalized TM-align and deterministic next-reference pairing used for new predictions; original scoring cropped unrelated pairs, so do not pool permuted controls before rescoring. Requires actual deposited PDBs and tmtools. No inference. Paired analysis uses matching reference+seed intersection; reports unmatched counts, per-reference differences and bootstrap intervals (descriptive, no multiplicity adjustment). Separate all-reference/complete/native-evaluable subsets. `sequence_summary.json` includes reference identity/diversity globally and by constraint, NFE, runtime and compliance. `trajectory_comparisons.json` includes matched trajectory diagnostics.

## What to preserve before losing GPU access

- Entire `results/rerun_v3/` (not only summary JSON): `pilot/states`, `final/states`, selections, independently scored groups, frozen tau, attention analyses, `information.json`, generated cells, `traces/`, `trajectory/`, native and generated folds. Captured states contain raw arrays; trace NPZs retain per-step probabilities/ranks/entropy/proposal tokens and raw dependency matrices at refresh for seed 0 by default (set `--trace-seeds 0 1` if desired; traces consume disk and trace collection time is included in sampler runtime, compression is outside). All arms retain committed groups and tokens. Native DPLM has no absorbing trace, only final sequence and runtime/requested iterations.
- Fold JSON retains per-residue pLDDT, CA/CB/O, atom14 positions and atom-existence masks when exposed by the folding model, plus mean pLDDT/pTM/pAE. These are predicted structures, not experimental validation.
- Original checkpoint, deposited structures, masks, original results, DPLM weights/revision, environment and Git commit. The legacy checkpoint itself is not supplied. Do not upload large weights or private datasets to a public repository without permission.
- Captures are non-overwriting; if interrupted, move partial `states/` and rerun capture rather than mix incompatible states. Scoring saves each completed state to `scored_partial.json` and resumes when capture metadata and selections are identical. Do not edit captured NPZ files in place. Frozen result is invalidated on new pilot select/score. Use separate result directories for exploratory reruns.

## Verification performed in the editing environment

Executed historical CPU audit; original expanded sampler smoke test on synthetic checkpoint; all original selector, statistics, compute-budget tests; v2 and v3 regression tests. V3 tests include nested masks for all 13 references, trace on/off sequence and NFE equality, rank correlations, fixed NLL holdouts, mock native DPLM API, frozen configuration guard, paired intersection and mocked folding/resume. Executed end-to-end synthetic checkpoint pilot (30 states, five shuffles), final frozen-only capture (100 states), independent scoring, attention analysis, all four dependency generation arms (2 references, 1 seed), trajectory replay and information prediction (10 references x 3 mask orders). Synthetic weights and outputs are not bundled. Actual DPLM/ESMFold, TM-align and GPU runtime were not verified; `tmtools` and real weights/PDBs are absent here. Do not treat mock results as biology. Upstream DPLM API checked against public source; installed runtime still needs preflight.
