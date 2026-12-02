# code_bundle — the source snapshot handed in with the write-up

`code/` is the complete source for the study: model construction, training,
the conditioning and experiment scripts, evaluation, and figure generation.
`code.zip` is the same tree as one file, for handing in.

Start at **`code/CODE_MANIFEST.md`**. It maps the four areas onto specific
files, says why each is written the way it is, lists what is not in the
snapshot, and gives the commands and wall-clock times to regenerate each
missing piece.

## This directory is generated — do not edit it

Every file under `code/` is copied from the live tree at the repository root.
To change something, **edit the root and re-run the generator**:

```bash
bash run/make_code_bundle.sh
```

Editing the snapshot directly leaves two versions of `model.py` in one
repository, and the one that actually runs is not the one you changed. The
generator rebuilds from scratch, so a direct edit is silently discarded on the
next run.

The generator also verifies the snapshot rather than assuming the copy
worked: it byte-compiles the whole tree, then runs the ESM leakage guard and
the undefined-name check **from inside `code/`**, not from the repo root.

## What is in it

| | |
|---|---|
| 70 `.py` | `protein_conditioning/` — model, sampling, preparation, experiments, evaluation, rerun protocol, analysis |
| 15 `.sh` | `run/` — every driver |
| `paper_figures/` | `make_figures.py`, `pfclib.py`, `README.md` (all captions, with their numbers), and the `.tsv` tables behind every figure |
| 11 tests | including `tests/test_esm_hybrid.py`, the leakage guard, which is a precondition of the training and panel drivers rather than an optional check |
| 12 `.md` | `SETUP.md`, `docs/01`–`04`, `RERUN_V2`, `RERUN_V3`, `REUSE` |
| 6 `.json` | checkpoint training records and the homology-purge records |

## What is not, and why

No weights, no corpora, no downloaded structures, no stage outputs, no
virtualenv, and no rendered `.pdf`/`.png` figures — about 400 MB in total,
all of it regenerable. Two substitutions keep the snapshot honest about what
it omits:

- The checkpoint **`.json` sidecars are included**, so a retrain can be
  checked against the recorded result (final `ce_id` 2.1017 nats for the
  frozen-ESM-2 model, 2.1743 for the from-scratch one) instead of trusted.
- The figure **`.tsv` tables are included**, so every number plotted in every
  figure is present as text even though the images are not.

## One caveat on scope

Three files in the snapshot — `protein_conditioning/analysis/primary.py`,
`run/continue_experiments.sh`, `run/verify_with_repo_scripts.sh` — were in the
working tree when it was taken but have no git history of their own. They are
included because they appear to be in use, not because they were reviewed.
