# Partial chemical-family conditioning for protein masked diffusion

CIS 6270 project 2. Yan Pan, Neha Peddinti, Anushka Sheoran.

Hand a frozen masked diffusion model the chemical family of **some** positions
of a real protein and let it fill in the rest. Three questions:

1. How much of the pattern does the model need?
2. Does it matter where you put it, and whether it is contiguous?
3. Does dependency-aware unmasking improve the tradeoff at comparable cost?

The denoiser is never retrained. Everything runs on the existing
homology-purged CATH checkpoint, `ckpt/clustered_cath/dms6.pt`.

Detailed walkthroughs live in `docs/`. This file is the run order.

---

## Step by step

Each step says who runs it and what to check before moving on. Do not skip the
checks: three of the previous project's findings died from problems that a
check at the right step would have caught.

### Step 1. Preparation, on CPU. No GPU, no checkpoint.

Full detail, including how the ten references are made diverse and how the
specified positions get chosen: **`docs/01_preparation.md`**. References are
complete domains kept at their own length, so the 25 % budget is derived per
reference (50 positions at length 200, 53 at 213) rather than fixed.

```bash
python -m protein_conditioning.preparation.fetch_structures --out data/cath_domains
python -m protein_conditioning.preparation.annotate_residues
python -m protein_conditioning.preparation.select_references
python -m protein_conditioning.preparation.conditioning_masks
python -m protein_conditioning.experiment_plan
```

Or all five at once: `bash run/prepare.sh`

**Check:** the reference table printed by step 3 spans structure (helix and
strand fractions differ across rows) and has no missing coordinates. The mask
table printed by step 4 ends with an empty list of incomplete configurations.

Hand over `results/preparation/` and `results/manifest.json` with the repo.

### Step 2. Smoke test, on GPU. Before any experiment.

```bash
python tests/smoke_test_gpu.py --ckpt ckpt/clustered_cath/dms6.pt
```

Checks five things that would otherwise silently void every later number: the
checkpoint's chemical partition matches the one the masks were built with,
every selection rule produces a complete sequence, hard binding really binds,
forward-pass counts match what was budgeted, and the dependency arms actually
change the committed set.

**Check:** it prints `SMOKE PASS`. If a dependency arm reports `NEVER FIRES`,
that arm is identical to the confidence arm and cannot explain any result.
Fix it before spending GPU time, not after.

### Step 3. Experiment 1, on GPU. This is the gate.

```bash
python -m protein_conditioning.experiments.generate_sequences --experiment experiment1
```

Conditioning at 0, 10, 25, 50 and 100 %, random individual positions, nested
masks, five seeds per reference.

**Check, and this decides the rest of the project.** In the previous project,
on 128 domains, scattered partial conditioning sat at the unconditional
background from 10 % through 50 % (Ref-TM 0.286 to 0.297 against 0.288),
reached 0.349 at 70 %, and only reached 0.588 at 100 %.

If that reproduces here, then Experiments 2 and 3 are anchored on a floor
where no structural endpoint can separate arms, and the anchor has to move
before the compute is spent. `experiment3_high` exists for exactly this case.
Read the curve before launching anything else.

### Step 4. The dependency pilot, on GPU. Separate references.

The pilot runs on `pilot_references.json`, chosen disjoint from the final
panel in Step 1. Tuning on the final proteins would be tuning on the test set.

```bash
python -m protein_conditioning.experiments.generate_sequences --pilot
```

Mechanism endpoints only, nothing folded. Compares four probe-and-refresh
configurations plus the attention baseline and margin.

The factorization diagnostic must run BEFORE the acceptance analysis: one of
the four gates is a factorization improvement, and without that stage it is
undefined and every configuration fails for the wrong reason.

```bash
python -m protein_conditioning.evaluation.factorization_error \
    --experiment pilot --seeds 0
python -m protein_conditioning.analysis.pilot_dependency   # -> frozen_sampler.json
python -m protein_conditioning.experiment_plan             # rebuild from that choice
```

**Check:** the manifest should stop printing its placeholder warning.
Experiment 3's probe arms and its family-hidden ablation are generated from
the frozen file, so the ablation inherits the primary arm's probe count and
refresh schedule and differs only in family information. If no configuration
clears the gates, that is the finding; report which gate each one failed
rather than retuning.

### Step 5. Experiments 2, 3 and 4, on GPU.

Everything is tagged by scope. `--scope required` runs the 600 sequences
Pranam asked for by name; the full plan is 1,600. `python -m
protein_conditioning.experiment_plan` prints the split. If compute or time is
short, cut the extensions first: `margin`, `experiment3_high` and
`experiment4`.

```bash
python -m protein_conditioning.experiments.generate_sequences --experiment experiment2
python -m protein_conditioning.experiments.generate_sequences \
    --experiment experiment3 experiment3_high --tau <frozen by the pilot>
python -m protein_conditioning.experiments.generate_sequences --experiment experiment4
```

All resumable. A job that dies halfway can be resubmitted and will skip what
already landed. Nothing is overwritten without `--force`.

### Step 6. Scoring, then analysis.

Full detail in **`docs/02_evaluation.md`**.

```bash
# structures on a FIXED seed subset, the same ids in every condition
python -m protein_conditioning.evaluation.fold_conditions --experiment experiment1 --seeds 0 1
python -m protein_conditioning.evaluation.score_reference_tm --experiment experiment1
python -m protein_conditioning.evaluation.sequence_metrics --experiment experiment1
python -m protein_conditioning.evaluation.local_structure --experiment experiment2
python -m protein_conditioning.evaluation.factorization_error --experiment experiment3

python -m protein_conditioning.analysis.load_results   # what has been computed
python -m protein_conditioning.analysis.experiment1_gate
python -m protein_conditioning.analysis.figures
```

**Check:** `load_results` prints a table of which stages exist per condition.
Every analysis reports only what it has, so run it early and often.

---

## The four experiments

**Experiment 1, how much.** Random individual positions at five fractions,
nested. The gate for everything else.

**Experiment 2, where and how grouped.** The same 50 labels arranged as 50
singles, 10 blocks of 5, 5 blocks of 10, or 2 blocks of 25, under three
selection strategies: random, chemically homogeneous, most buried. Plus
exact-residue controls at identical positions.

Primary comparison, fixed in advance: random blocks of 10 against random
individual positions, on a **local** endpoint. Global TM cannot be primary when
only a quarter of the chain is specified.

Block size, block count and spatial coverage move together at a fixed budget.
That is deliberate, because it is the choice a researcher actually faces, but
it bounds the claim. "Concentrated specification beats distributed
specification at a fixed budget" is supported. "Contiguity is the mechanism" is
not, because coverage is a competing explanation, and the text has to say so.

**Experiment 3, dependency-aware unmasking.** Six arms on one shared 25 %
mask: random, confidence, margin, DAPD-style attention, probe-based dependency,
and the family-hidden scoring ablation, plus two matched-compute confidence
baselines.

Margin is in there because arXiv 2611.33823 proves that a position whose margin
exceeds its sensitivity cannot have its top prediction changed by revealing
others, so maximum-margin decoding already commits dependency-ready positions.
That makes margin the baseline their theory says is sufficient, and therefore
the one to beat. Attention is in there because DAPD (arXiv 2603.12996, ICML
2026) is the published version of this idea and gets its graph for free.

**Experiment 4, does conditioning buy speed.** Entropy-bounded group sizing at
each conditioning fraction. Binding caps a conditioned position's residual
entropy at log2 of its family size, at most 2.58 bits and as little as 1,
against 4.32 unconstrained, so a tighter bound should admit larger parallel
groups at the same error tolerance. The endpoint is forward passes to
completion, not quality at a fixed budget.

This is the one claim no text diffusion paper can make: text models have no
coarse channel, so the only way to constrain a position there is to reveal it,
which removes it from the budget entirely.

---

## Two accounting rules

**Measured bits, not percentages.** Selecting blocks for chemical homogeneity
selects for low entropy, so the homogeneous arm receives about 16 % less
information than random at the same position count. Every
meaningful-versus-random comparison is paired against the random arm nearest it
in measured bits. Details and the numbers: `docs/01_preparation.md`.

**Firing fraction before quality.** A rule that rarely changes the committed
set cannot explain a quality difference. Every sampler records whether it
fired, how much it displaced, cache coverage and fallbacks, and the pilot reads
these before anything is folded.

---

## Layout

```
protein_conditioning/
  experiment_plan.py            every condition; the source of truth
  paths.py                      condition id -> file path at every stage
  model.py                      the denoiser; esm_dim switches the identity channel
  esm_features.py               FrozenESM2, the frozen ESM-2-150M channel (not an nn.Module)
  train_two_level.py            the training loop, arms flat and hier
  preparation/                  CPU. structures, annotations, windows, masks
    fetch_structures.py         download the CATH domain coordinates
    annotate_residues.py        per-residue secondary structure and burial
    burial.py                   the coordination proxy, never called SASA
    select_references.py        the ten, stratified on measured structure
    candidate_windows.py        every window, annotated and rankable
    conditioning_masks.py       build and freeze every mask
  sampling/                     GPU. the sampler and its rules
    conditioned_sampler.py      the ONE sampler loop; the rule is an argument
    position_selectors.py       confidence, random, margin, low_dep, entropy
    dependency_probes.py        total-variation probing of the model itself
    dependency_attention.py     DAPD-style graph from self-attention
    dependency_cache.py         refresh schedules and staleness bookkeeping
    information.py              measured bits and residual-entropy bounds
    compute_budget.py           forward passes, model calls, wall clock
  evaluation/                   folding, reference TM-score, secondary structure
  experiments/generate_sequences.py   the driver; manifest-driven, resumable
  analysis/                     load_results, experiment1_gate, statistics, figures
  rerun/                        the v3 protocol: DPLM arms, native controls, audits
paper_figures/                  the manuscript figures; CAPTIONS.md holds every caption
docs/01..04_*.md                preparation, evaluation, audit fixes, the ESM backbone
tests/                          CPU unit tests; test_esm_hybrid.py is the leakage guard
code_bundle/                    generated source snapshot; see below
results/<stage>/<condition>.json   one file per condition per stage
```

Condition names are full words, so `ls results/generated` is the record of what
has run:

```
experiment1_fraction25_random_block1_family_confidence
experiment2_fraction25_homogeneous_block5_family_confidence
experiment3_fraction25_random_block1_family_attention_dapd
experiment4_fraction50_random_block1_family_entropy_bounded
```

---

## State of the code

Everything below has been executed; the table that used to sit here described
the code before any of it had run.

| part | state |
|---|---|
| preparation: windows, masks, bits, burial | run; ten references and every mask frozen |
| position selectors, cache, refresh schedules | run; unit-tested on CPU |
| sampler, probes, attention | run across all 32 conditions |
| three trained backbones | from scratch (38 M, CE 3.137 bits/residue), frozen ESM-2-150M + 38 M trainable (3.032), DPLM-150M zero-shot |
| folding, reference TM, local structure, factorization | run; five seeds over ten proteins |
| statistics and figures | five figures, three model series, each shipping its own table |
| external audit of 2026-11-29 | 11 issues raised, 10 real, all closed (`docs/03_audit_fixes.md`) |

Known negatives, stated here because they are the result rather than a gap:
partial family conditioning does not recover the reference fold below 100 %
conditioning on any of the three models; no decoding rule beats confidence at
matched compute; and the family-hidden ablation returns byte-identical
sequences on both of our backbones. `paper_figures/CAPTIONS.md` carries the
intervals.

What was reused from the previous project, verbatim or modified, is listed
file by file in `REUSE.md`.

---

## Documentation map

One README at the root — this file. Everything else is a named document, so
nothing has to be opened to find out what it is. The single exception is
`tests/README.md`, which documents how to run the suite and belongs beside it.

| file | what is in it |
|---|---|
| `SETUP.md` | what to download or copy, in what order, on which machine |
| `paper_figures/CAPTIONS.md` | **every figure caption, with its numbers.** The figures carry no prose at all — no annotations, footnotes or panel titles — so this is the only place the captions exist. Read it before quoting a figure. |
| `docs/01_preparation.md` | how the ten references and the conditioned positions are chosen |
| `docs/02_evaluation.md` | the scoring stages and what each metric does and does not mean |
| `docs/03_audit_fixes.md` | the external audit and every fix |
| `docs/04_esm_backbone.md` | the frozen ESM-2 channel: rationale, the leakage rule, two limitations |
| `RERUN_V2.md`, `RERUN_V3.md` | the rerun protocols, including the exploratory-run rules |
| `REUSE.md` | what came from the previous project, file by file |
| `tests/README.md` | what each test protects, and how to run a suite with no pytest |

---

## The code bundle

`code_bundle/` is a self-contained source snapshot for handing in: `code/` plus
`code.zip`, the same tree as one file. About 300 KB.

**It is generated, not maintained.** Every file in it is copied from this tree
by `run/make_code_bundle.sh`. Edit the root and re-run the generator; editing
the snapshot directly leaves two versions of `model.py` in one repository, with
the one that runs not being the one that changed, and the next rebuild
discards it silently. The generator also byte-compiles the snapshot and runs
the leakage guard and the undefined-name check *from inside it*, rather than
trusting that the copy worked.

```bash
bash run/make_code_bundle.sh
```

### What the snapshot leaves out, and how to get it back

| missing | size | how |
|---|---|---|
| `ckpt/**/*.pt` | ~150 MB each | `sbatch run/train_esm_hybrid.sh` (3 h 23 m, one A100). The `.json` sidecars **are** included, so check the retrain against the recorded final `ce_id` — 2.1017 nats frozen-ESM-2, 2.1743 from scratch — rather than trusting it. |
| `data/clustered_cath/train_purged.txt` | 25 MB | 158,590 SwissProt sequences, length-filtered to [40, 254], homology-purged of BLAST neighbours (E <= 1e-3, depth 2) of the 128 held-out CATH domains. `SETUP.md`. |
| `data/swissprot_dev.txt` | 19 MB | validation split, same source |
| `data/cath_domains/*.pdb` | ~15 MB | `preparation/fetch_structures.py` |
| `results/`, `results_esm150m/` | ~200 MB | `run/prepare.sh`, the experiment drivers, then `run/evaluate.sh`; the ESM panel is `run/esm_figure_panel.sh` (~1 h 20 m) |
| `facebook/esmfold_v1`, `facebook/esm2_t30_150M_UR50D`, `airkingbd/dplm_150m` | 2.6 GB / 600 MB / 600 MB | HuggingFace, on first use |
| rendered `.pdf` / `.png` figures | 4 MB | `cd paper_figures && python make_figures.py --repo .. --esm-results results_esm150m`. The `.tsv` tables they plot **are** included, so every plotted number is in the snapshot as text. |

### One caveat on its contents

`protein_conditioning/analysis/primary.py`, `run/continue_experiments.sh` and
`run/verify_with_repo_scripts.sh` are in the snapshot because they are in the
working tree and appear to be in use, but they have no git history of their
own and were not reviewed.

---

## One thing to know before reading any number

All TM-scores in the figures come from **one** scorer: the v3 full-length
reference-normalised TM-align with a deterministic permuted-reference pairing.
The ordinary `score_reference_tm` stage uses an older cropped-permuted
convention, and the two must never be mixed on one axis — which is why
`run/esm_figure_panel.sh` rescores its panel at stage 4 instead of reading the
stage output. `paper_figures/pfclib.py` reads only the rescored files.
