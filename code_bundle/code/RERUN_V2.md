> Historical protocol. For new runs use RERUN_V3.md and run/rerun_v3.sh.

# Targeted rerun: 30-minute GPU window

This is an additive protocol. Original generation, folding, pilot, and report files are preserved. New results go to `results/rerun_v2/` (override with `RERUN_OUT=/absolute/path`). Do not copy a synthetic checkpoint into `ckpt/`. Use the **original trained DMS6 checkpoint**, identical to the one used in the original experiment. The uploaded archive has checkpoint metadata but no weights or domain PDBs. Restore those from the GPU machine. This code does not train anything or change the original group size schedule.

## 0. Before GPU time: prepare inputs and packages

From repo root, with the original environment active, run:

```bash
python -m protein_conditioning.rerun.cpu_audit
python -m protein_conditioning.rerun.compare
PYTHONPATH=. python tests/test_rerun_v2.py
```

`cpu_audit.json` is included (computed on your real saved results). It separates the 100/150/200-step confidence arms, verifies identical family-aware/hidden trajectories, records reference truncation, and summarizes logged sensitivity. The original logs do **not** retain full dependency matrices or complete confidence ranks. They cannot support exact offline counterfactual selection.

Ensure `ckpt/clustered_cath/dms6.pt`, all 13 CATH domain PDBs in `data/cath_domains`, `tmtools` and cached ESMFold weights are available. If needed, download the CATH data *before* GPU time:

```bash
python -m protein_conditioning.preparation.fetch_structures --length 160
```

Check each PDB against the reference sequence; the new native evaluator refuses invalid mapping. For DPLM, install the official ByteDance repository and its dependencies in an environment compatible with the existing code; see https://github.com/bytedance/dplm. Cache the official `airkingbd/dplm_150m` weights before GPU time. The adapter uses `byprot.models.dplm.DiffusionProteinLanguageModel.from_pretrained`, then `model(input_ids=...)`. Do not substitute ESM-2. If DPLM's dependencies conflict with the ESMFold environment, run the generation command in its separate environment and folding in the original one. Validate actual DPLM load before booking the main run. Example CPU preflight (may take time):

```bash
RERUN_OUT=/tmp/dplm_preflight python -m protein_conditioning.rerun.generate --model dplm --device cpu --fractions 25 --limit 1 --seeds 0 --steps 2
```

## 1. Native folding control — do this first

```bash
python -m protein_conditioning.rerun.native_fold --native --panel final --batch 4
python -m protein_conditioning.rerun.native_fold --native --panel pilot --batch 4
python -m protein_conditioning.rerun.compare
```

Native means the exact sequence our model was tasked to reproduce. We check PDB residue identity and mapping, predict the exact sequence with ESMFold, and compare against experimental C-alpha coordinates using reference-normalized TM-align. For truncated domains we also fold the full held-out domain where uniquely mapped; report full-domain TM and the original region's TM for a like-for-like truncation comparison. This does NOT fold the full multidomain parent chain: that is a separate optional biological context test requiring chain sequences and mappings. Do not infer that native TM < .5 proves a domain cannot physically fold. It flags the reliability of this particular structure-prediction endpoint. Report all ten references, the native-evaluable subset (native TM >= .5, predefined), and complete-domain subset. Do not exclude based on generated outcomes. `native.json` stores CA coordinates; `comparison.json` reuses original folded outputs without GPU.

## 2. Tau sweep: model inference once, all selectors on CPU

```bash
python -m protein_conditioning.rerun.selector_replay capture --panel pilot --probes 10 --seeds 0
python -m protein_conditioning.rerun.selector_replay select --panel pilot
python -m protein_conditioning.rerun.selector_replay score --panel pilot
python -m protein_conditioning.rerun.selector_replay freeze
```

Capture uses the original pilot confidence trajectories and reconstructs states at steps 0,20,40,60,80 and five steps after each. It creates new common Gumbel proposal/ranking vectors (not the exact historical vectors, which were not saved), measures 10 argmax probe rows at each refresh, and drops committed rows/columns on the intervening trajectory. This is a controlled fixed-state diagnostic, NOT a reconstruction of full counterfactual trajectories. The original commit group sizes remain unchanged; one-residue steps are skipped when calculating the error. A single capture saves raw pairwise TV matrices, known masks, clean distributions and proposals; subsequent `select` is pure NumPy. `score` needs model inference to independently evaluate unique selected groups with the same sampled proposal tokens. It batches/deduplicates across thresholds and controls. The actual groupwise leave-one-out TV is a sensitivity surrogate, not exact mutual information or total correlation.

The candidate thresholds are actual measured TV percentiles 50/75/90/95, original tau .30, and 1.01 (strict `<tau` so all feasible TV values pass, but unknown pairs still remain unknown). The coverage-only control zeros measured values without changing known entries. Shuffling permutes measured values within each probed row at refresh, preserving missingness and row distributions. The same shuffled cache persists until the next refresh. `selections.json`, `scored.json` and `summary.json` record numerical/unknown vetoes, fallback, commitment probabilities, firing, paired reference-level reductions. The predeclared **revised**, exploratory pilot screen requires >=10% relative reduction versus confidence, lower independent error than coverage-only and shuffled, probability cost <= .05, and at least one numerical veto; pick maximum paired reduction among eligible thresholds. Not a significance test. If none passes, report rejection, do not relabel a failing method as a confirmed success. The original impossible pilot gate is left intact as historical record. This new gate is not a retroactive change to that run.

Optional held-out shared-state validation, only using pilot-defined thresholds (the old final references were already inspected, so this is a follow-up, not untouched confirmation):

```bash
python -m protein_conditioning.rerun.selector_replay capture --panel final --probes 10 --seeds 0
python -m protein_conditioning.rerun.selector_replay select --panel final
python -m protein_conditioning.rerun.selector_replay score --panel final
```

If the pilot accepts, inspect `results/rerun_v2/pilot/frozen_tau.json` and substitute the exact accepted value below. These are full generation runs with equal reveal schedule and NFE across three dependency modes. Use a small panel first if time is tight; use fresh `RERUN_OUT` for any change in reference/seed settings. Include matched-compute confidence (10 fixed probes -> nominal 200 NFE, actual may vary; number of meaningful sequential steps capped by sequence length). The original confidence baseline already exists for the same 25% mask and seeds.

```bash
TAU=<accepted-value> # replace this placeholder with the measured value, e.g. 0.01 ONLY if selected
python -m protein_conditioning.rerun.generate --model mdm --fractions 25 --arms true coverage shuffled family_hidden --tau "$TAU" --seeds 0 1
python -m protein_conditioning.rerun.generate --model mdm --fractions 25 --arms matched --matched-steps 200 --seeds 0 1
```

The family-hidden generation arm follows original implementation (probe argmax identities may differ when labels hidden); do not call it a pure fixed-probe-identity ablation. Optional. Full generation results have trajectory logs but do not automatically perform independent replay on each full trajectory; prioritize the shared-state diagnostic in the limited GPU window. `--arms true coverage shuffled` still evaluates the probes in all arms to match cost. The original `sample_conditioned` default remains unchanged.

## 3. DPLM — strongest external benchmark, not architectural ablation

```bash
# Minimal smoke run in an isolated directory, on actual model before main runs
RERUN_OUT=/tmp/dplm_smoke python -m protein_conditioning.rerun.generate --model dplm --fractions 25 --limit 1 --seeds 0 --steps 10
# Main conditions, all ten references and two seeds, if budget allows
python -m protein_conditioning.rerun.generate --model dplm --fractions 0 25 100 --seeds 0 1
python -m protein_conditioning.rerun.generate --model dplm --fractions 25 --arms exact --seeds 0 1
# Add the most informative partial fraction and composition-matched control if time permits
python -m protein_conditioning.rerun.generate --model dplm --fractions 70 --seeds 0 1
python -m protein_conditioning.rerun.generate --model mdm --fractions 70 --seeds 0 1
python -m protein_conditioning.rerun.generate --model dplm --fractions 100 --arms pattern_shuffle --seeds 0 1
# Fold completed conditions with the same predictor; loads ESMFold once for this invocation
python -m protein_conditioning.rerun.native_fold --generated --batch 4
python -m protein_conditioning.rerun.compare
```

DPLM adapter maps canonical amino acids by tokenizer identity, uses BOS/EOS/mask tokens, restricts logits at all constrained positions before sampling, checks exact/family compliance. It uses the **same absorbing sampler, 100 steps and Gumbel ranking** as MDM (not the original DPLM native remasking policy). This isolates differences in model/conditioning interface under a shared decoding policy, but pretrained models still differ in training data, objective, scale and family channel. DPLM family labels are output restrictions, not input features. It is not fair to claim a controlled architecture-only comparison or compare native literature pLDDT as a directly matched number. Exact pins remain fixed. Shuffled pattern preserves family composition. New 70% mask is deterministic extension of the saved 50% mask, shared across models; other masks are exactly the saved ones. Generation writes per-cell progress and checks the configuration on resume. Timing is not guaranteed: the adapter currently generates one sequence per sampler invocation, so DPLM may dominate runtime. Start with seeds 0 and 1, reduce *both* models to the same seed/reference subset if necessary. Use separate result directories for different plans. No GPU time estimates claimed.

## 4. Budget priorities

Native controls, pilot shared-state calibration/controls, then DPLM 0/25/100 and exact-25. If time remains, add 70% on both models, composition-shuffled 100%, and full-generation tau controls. Do not train a larger model, change group sizes, or rerun the whole original grid. Preserve partial results when time is up. Do not interpret a missing evaluation as a failed scientific result.

`comparison.json` is an overview, not a hypothesis test: use identical reference/seed pairs for direct contrasts, retain per-reference variation, and separate original results from exploratory rerun. Corrected legacy Figure 7/8 grouping and family-hidden contrast are source changes; original reports remain as historical outputs.

## Verification performed here

- CPU audit on supplied real results.
- Syntax compilation and new control/mapping test using a fake DPLM with reversed amino-acid indices.
- Capture/select/score/freeze pipeline on the three real pilot reference masks and original saved trajectories with a small random synthetic MDM checkpoint (30 states); generated true/coverage/shuffled/family-hidden arms on CPU with synthetic weights.
- No real GPU, trained checkpoint, DPLM weights or native PDBs available in this environment; actual DPLM/ESMFold execution unverified. Synthetic results removed from deliverable. No biology claims based on synthetic tests.
