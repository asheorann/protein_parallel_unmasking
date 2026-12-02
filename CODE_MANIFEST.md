# What is in this bundle

Source for the partial chemical-family conditioning study: three models, one
conditioning protocol, one evaluation pipeline, five figures.

**Code and small provenance records only.** No weights, no corpora, no
structures, no stage outputs — see "What is deliberately not here" at the end,
which also says how to regenerate each one.

Nothing here is a copy made for the bundle: every path below is the path in
the repository, so a line number in a traceback still means something.

---

## 1. Model construction

| file | what it is |
|---|---|
| `protein_conditioning/model.py` | the two-level denoiser. `d=512`, 12 blocks, 8 heads. `esm_dim` switches the identity channel from a learned `id_emb` to a trainable `Linear(640 -> 512)` over frozen features. Exposes `(ids, fam, pad_mask) -> (id_logits, fam_logits)` in both modes — that invariance is why no sampler or evaluation stage knows which backbone it is running. |
| `protein_conditioning/esm_features.py` | `FrozenESM2`, the frozen ESM-2-150M identity channel. Deliberately **not** an `nn.Module`, and held by `model.py` in a plain list rather than as a submodule, so a frozen encoder cannot be swept into a `state_dict` or an optimizer by accident. Counts its own calls/tokens/seconds. |
| `protein_conditioning/alphabet.py` | `AA20`, `ID_MASK`, `FAM_MASK`, the six chemical families. |
| `protein_conditioning/data.py` | corpus loading and the three-state corruption. |

## 2. Model training

| file | what it is |
|---|---|
| `protein_conditioning/train_two_level.py` | the training loop, arms `flat` and `hier`. `--esm` selects the frozen channel; everything else is shared with the from-scratch run. |
| `run/train_esm_hybrid.sh` | trains the frozen-ESM-2 backbone on one A100 (3 h 23 m), **after** running the leakage guard under `set -e`. Prints a CE report against the from-scratch baseline at the end. |
| `ckpt/clustered_cath/dms6.json` | training record for the from-scratch model: 37,988,378 params, 20 k steps, final `ce_id` 2.1743 nats = 3.137 bits/residue. |
| `ckpt/esm_hybrid/dms6_esm150m.json` | training record for the frozen-ESM-2 model: 38,305,818 trainable params over a frozen 147,728,601, final `ce_id` 2.1017 nats = 3.032 bits/residue, encoder fingerprint, wall clock. |

**The two runs share every training hyperparameter** — `d`, `layers`, `heads`,
`max_len`, `steps`, `batch`, `lr`, `warmup`, `wd`, `seed`, `gamma`, `soft_xi`,
corpus, length filter, corruption and schedule. Only the identity channel
differs. That is what makes the from-scratch checkpoint a clean *no-pretrain
ablation* rather than a differently-trained model. **No hyperparameter sweep
was run on either**, so results are specific to this configuration; in
particular `esm_layer = -1` (ESM-2's last layer) was never varied.

## 3. Conditioning, sampling and the experiment scripts

**Preparation** — run once, CPU only, before any generation.

| file | what it is |
|---|---|
| `protein_conditioning/preparation/select_references.py` | picks the ten reference proteins, stratified alpha/beta/mixed. |
| `.../fetch_structures.py`, `annotate_residues.py`, `burial.py` | CATH domains, per-residue table, burial proxy (a documented coordination proxy, never called accessibility). |
| `.../conditioning_masks.py`, `candidate_windows.py`, `designed_patterns.py` | every frozen conditioning mask: fractions 0/10/25/50/100, random/buried/homogeneous, blocks 1/5/10/25, family and exact. |
| `run/prepare.sh` | drives all of the above. |

**Sampling.**

| file | what it is |
|---|---|
| `protein_conditioning/sampling/conditioned_sampler.py` | the absorbing-diffusion sampler under partial constraints. One entry point for every arm. |
| `.../position_selectors.py` | confidence, random, margin, entropy-bounded, attention-DAPD, dependency. |
| `.../dependency_probes.py` | probe-based TV sensitivity `D[i,j]`, and the `hide_family` ablation. |
| `.../dependency_attention.py`, `dependency_cache.py` | the attention baseline and probe reuse. |
| `.../compute_budget.py` | `gen_nfe`, `probe_nfe`, `model_calls`, `seconds_*`, and `frozen_calls`/`frozen_seconds`. **`frozen_seconds` is a subset of `seconds_total`, not an addition.** Dependency-scoring calls are inside the budget, as the protocol requires. |

**Experiment drivers.**

| file | what it is |
|---|---|
| `protein_conditioning/experiment_plan.py` | builds `results/manifest.json`: the 32 conditions and what each one tests. |
| `protein_conditioning/experiments/generate_sequences.py` | generates any condition from the manifest. `load_arm` rebuilds and re-attaches the frozen encoder from the checkpoint's own fingerprint, erroring on a dimension mismatch. |
| `run/experiment1_gate.sh` … `run/experiment4_speed.sh`, `run/pilot_dependency.sh` | the original panel, by experiment. |
| `run/esm_figure_panel.sh` | **the frozen-ESM-2 panel**: the 16 conditions the figures draw, 10 proteins × 5 seeds, generate → fold → rescore → redraw. |
| `run/esm_f70.sh` | the 70 % cell, whose masks are interpolated rather than in the manifest. |
| `run/rerun_v3.sh` | the v3 protocol: DPLM-150M arms, native controls, τ pilot, trajectory and CPU audits. |
| `protein_conditioning/rerun/*.py` | that protocol's modules — `generate.py` (`--model mdm|dplm|esm`), `native_fold.py`, `selector_replay.py`, `attention_audit.py`, `cpu_audit.py`, `information.py`, `trajectory.py`, `compare.py`. |

**Evaluation.**

| file | what it is |
|---|---|
| `protein_conditioning/evaluation/fold_conditions.py`, `fold_structures.py` | ESMFold, batched, resumable. |
| `.../reference_tm.py`, `score_reference_tm.py` | TM-align against the deposited CATH structures. |
| `.../sequence_metrics.py`, `local_structure.py`, `secondary_structure.py`, `factorization_error.py` | identity, diversity, perplexity; local RMSD; parallel-commit error. |
| `.../stage.py` | shared stage plumbing: selection, fingerprinting, skip-by-default. A stage's fingerprint covers its own settings, not just its input, so folding `--seeds 0` then `--seeds 0 1` does not silently keep half the structures. |
| `run/evaluate.sh` | drives the scoring stages. |

## 4. Figure generation

| file | what it is |
|---|---|
| `paper_figures/make_figures.py` | draws figures 1–4, S1 and S2. `--esm-results` adds the third model series; without it the two-model set is reproduced unchanged. |
| `paper_figures/pfclib.py` | loading, bootstrap statistics, the violin helper, the palette. |
| `paper_figures/README.md` | **every caption, with its numbers.** The figures themselves carry no prose — no annotations, footnotes or panel titles — so this file is the only place the captions exist. Read it before quoting any figure. |
| `paper_figures/figures/*.tsv` | exactly the numbers plotted, one row per condition per model, with a `model` column (`ours`, `ours_esm150m`, `dplm`). |
| `paper_figures/figures/provenance.json` | which conditions, seeds and results roots were drawn. |

Figure S2 is the exploratory generation-side τ sweep (p50/p75/p90/p95 of the
measured pairwise coupling). It exists because the pre-registered dependency
arms ran at the pipeline default τ = 0.30, roughly six times the largest
coupling ever measured, so they could not reject any pair and were measuring
probe coverage rather than a threshold. **It was run on the from-scratch model
only — the frozen-ESM-2 series has no τ sweep,** and no training
hyperparameter was swept on either model.
| `protein_conditioning/analysis/*.py` | the repository's own analysis stage: `load_results.py`, `experiment1_gate.py`, `statistics.py`, `pilot_dependency.py`, `figures.py`. |

## 5. Tests

`tests/test_esm_hybrid.py` is **not optional**. ESM-2 must see exactly the
mask the diffusion state has; feeding it the native sequence and asking the
head to predict masked identities hands it the answer, and every
masked-position number would be void while the structures looked excellent.
The test asserts no amino-acid token reaches the encoder at a masked
position, that no encoder parameter requires grad, and that the from-scratch
path is untouched. Both training and panel drivers run it first under
`set -e`.

Also: `test_compute_budget.py`, `test_position_selectors.py`,
`test_statistics.py`, `test_rerun_v2.py`, `test_rerun_v3.py`,
`test_no_undefined_names.py`. Run with `PYTHONPATH=.`; there is no pytest in
the project environment, so each file is a plain `main()` that prints
PASS/FAIL and returns an exit code.

## 6. Documentation

`README.md` (overview), `SETUP.md` (what to download, in what order),
`docs/01_preparation.md`, `docs/02_evaluation.md`, `docs/03_audit_fixes.md`,
`docs/04_esm_backbone.md` (the frozen channel: rationale, the leakage rule,
and its two honest limitations), `RERUN_V2.md`, `RERUN_V3.md`, `REUSE.md`,
`requirements.txt`.

---

## What is deliberately not here

| missing | size | how to get it |
|---|---|---|
| `ckpt/**/*.pt` | ~150 MB each | retrain: `sbatch run/train_esm_hybrid.sh` (3 h 23 m, one A100). Check the result against the committed `.json` sidecar — final `ce_id` 2.1017 nats for the ESM model — rather than trusting it. |
| `data/clustered_cath/train_purged.txt` | 25 MB | 158,590 SwissProt sequences, length-filtered to [40, 254] and homology-purged of BLAST neighbours (E ≤ 1e-3, depth 2) of the 128 held-out CATH domains. See `SETUP.md`. |
| `data/swissprot_dev.txt` | 19 MB | validation split, same source. |
| `data/cath_domains/*.pdb` | ~15 MB | downloaded by `preparation/fetch_structures.py`. |
| `results/`, `results_esm150m/` | ~200 MB | regenerate: `run/prepare.sh`, then the experiment drivers, then `run/evaluate.sh`. `results_esm150m/` comes from `run/esm_figure_panel.sh` (~1 h 20 m). |
| `facebook/esmfold_v1`, `facebook/esm2_t30_150M_UR50D`, `airkingbd/dplm_150m` | 2.6 GB / 600 MB / 600 MB | downloaded from HuggingFace on first use. |
| rendered figures (`.pdf`, `.png`) | 4 MB | `cd paper_figures && python make_figures.py --repo .. --esm-results results_esm150m`. The `.tsv` tables they draw from **are** included. |

## Reproducing the figures from nothing

```bash
pip install -r requirements.txt
bash run/prepare.sh                       # CPU; references, masks, manifest
sbatch run/train_esm_hybrid.sh            # GPU 3 h 23 m; runs the leakage guard first
sbatch run/esm_figure_panel.sh            # GPU 1 h 20 m; generate, fold, rescore, redraw
sbatch run/esm_f70.sh                     # GPU ~5 min; the 70 % cell
```

The from-scratch and DPLM-150M series come from `run/experiment*.sh` and
`run/rerun_v3.sh` respectively; `paper_figures/README.md` "Known gaps" records
what was and was not run for each.

## One thing to know before reading the numbers

All TM-scores in the figures come from **one** scorer: the v3 full-length
reference-normalised TM-align with a deterministic permuted-reference
pairing. The ordinary `score_reference_tm` stage uses an older
cropped-permuted convention, and the two must never be mixed on one axis —
which is why `run/esm_figure_panel.sh` rescores its panel at stage 4 instead
of using the stage output directly. `pfclib.py` reads only the rescored
files.
