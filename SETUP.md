# Setup: what to copy, what to download, in what order

Everything the repository cannot ship. Two people, two machines, and the
order matters because each step needs the one before it.

Anushka's steps run on a laptop. Yan's need a GPU.

---

## What is missing from the repository, and why

| what | size | why it is not here | who gets it |
|---|---|---|---|
| `ckpt/clustered_cath/dms6.pt` | ~150 MB | trained weights, too large to ship | Yan, from the cluster |
| `data/cath_domains/*.pdb` | ~15 MB | 128 downloaded structures | Anushka, step 2 |
| `facebook/esmfold_v1` | ~2.6 GB | HuggingFace model, downloaded on first use | Yan, step 5 |
| `facebook/esm2_t33_650M_UR50D` | ~2.5 GB | HuggingFace model, downloaded on first use | Yan, step 5 |

The repository ships the `.json` training sidecars for the checkpoints, not
the weights. The sidecar is useful on its own: `ckpt/clustered_cath/dms6.json`
records that this checkpoint is 37,988,378 parameters, trained 20,000 steps on
`data/clustered_cath/train_purged.txt`, best validation 8.5287. Check those
numbers against whatever `.pt` you copy.

---

## The only weights you need

**`ckpt/clustered_cath/dms6.pt`** and nothing else.

That is the homology-purged CATH checkpoint: the two-level model trained after
deleting every BLAST relative of the 128 pattern-source domains. It is the one
the previous project's conditioning results were measured on.

`ckpt/clustered_cath/rand6.pt`, the bit-matched random-partition control, is
declared in the plan but **no current condition uses it**. Copy it if it is
convenient; nothing will ask for it.

Do not substitute `ckpt/dms6.pt` from the unpurged run. Same architecture,
different corpus, and the panel's references would no longer be purged from
its training data.

```bash
# on the cluster
cp /path/to/old/project2/ckpt/clustered_cath/dms6.pt \
   protein-family-conditioning/ckpt/clustered_cath/
```

The smoke test in step 4 verifies the checkpoint's chemical partition matches
the one the masks were built from. If they disagree it stops there, which is
the point: a mismatched checkpoint does not crash, it quietly produces numbers
that mean nothing.

---

## Order of operations

### Step 1. Environment, both machines

```bash
python -m venv venv2
./venv2/bin/pip install -r requirements.txt
```

The run scripts assume `./venv2/bin/python`, matching the previous project. On
the laptop you only need numpy and matplotlib, so a plain `pip install numpy
matplotlib` is enough if torch is awkward to install there.

### Step 2. Download the structures (Anushka, laptop, needs internet)

```bash
python -m protein_conditioning.preparation.fetch_structures --out data/cath_domains
ls data/cath_domains/*.pdb | wc -l      # expect about 127
```

This is the only step that needs the open internet, and it is the one the
cluster usually cannot do. In the previous project 127 of 128 downloaded.

### Step 3. Preparation (Anushka, laptop, no GPU, a few minutes)

```bash
python -m protein_conditioning.preparation.annotate_residues
python -m protein_conditioning.preparation.select_references
python -m protein_conditioning.preparation.conditioning_masks
python -m protein_conditioning.preparation.conditioning_masks \
    --references results/preparation/pilot_references.json \
    --out results/preparation/pilot_masks.json
python -m protein_conditioning.experiment_plan
```

Or `bash run/prepare.sh`.

Three things to read before moving on:

- `annotate_residues` prints how many candidates map cleanly onto their
  coordinates. Any that do not are excluded, deliberately.
- `select_references` prints the ten chosen, with helix and strand fractions
  that should differ across rows. It refuses to continue with fewer than ten
  unless you pass `--allow-short`. The length column should read `complete`
  for all ten: domains are kept at their own length rather than cut to 200,
  and a truncated one is only reached when a stratum has too few complete
  domains. If any row says `TRUNC`, the report line above it says which
  stratum ran short, and that is worth a look before you accept the panel,
  because a cut domain's deposited structure is not the structure of the
  fragment being conditioned.
- `conditioning_masks` runs twice, once for the final panel and once for the
  three pilot proteins. Each prints its masks and ends with a list of
  configurations it could not build. Both lists must be empty.

Then send Yan the whole repository including `results/preparation/`. That
folder is the frozen experimental input and everything downstream reads it.

### Step 4. Smoke test (Yan, GPU, 20 minutes)

```bash
python tests/smoke_test_gpu.py --ckpt ckpt/clustered_cath/dms6.pt
```

Nothing else runs until this prints `SMOKE PASS`. It checks that the
checkpoint loads, its family table matches the masks, every sampler produces a
complete sequence, binding gives exactly 1.0 compliance, and the forward-pass
counts match what was budgeted.

If it warns that a dependency arm `never changed the committed group`, that is
a scientific finding for the pilot to settle, not a build failure. Carry on.

### Step 5. Experiment 1, the gate (Yan, GPU, a few hours)

```bash
python -m protein_conditioning.experiments.generate_sequences --experiment experiment1
python -m protein_conditioning.evaluation.fold_conditions --experiment experiment1 --seeds 0 1
python -m protein_conditioning.evaluation.score_reference_tm --experiment experiment1
python -m protein_conditioning.analysis.experiment1_gate
```

Or `sbatch run/experiment1_gate.sh`.

The ESMFold and ESM-2 weights download on the first `fold_conditions` call, so
that step needs internet once or a pre-populated HuggingFace cache. On an
offline cluster, run `huggingface-cli download facebook/esmfold_v1` from a
login node first.

**Stop here and read the gate verdict.** It states whether 25 % conditioning
has enough signal to anchor Experiments 2 and 3, or whether the anchor must
move. Everything after this depends on that answer.

### Step 6. The pilot, which must come before Experiment 3 (Yan, GPU)

```bash
python -m protein_conditioning.experiments.generate_sequences --pilot
python -m protein_conditioning.evaluation.factorization_error \
    --experiment pilot --seeds 0
python -m protein_conditioning.analysis.pilot_dependency
python -m protein_conditioning.experiment_plan        # rebuild from the choice
```

Or `sbatch run/pilot_dependency.sh`, which does all four in order. The
factorization stage must come before the analysis: one of the four gates is a
factorization improvement, so without it every configuration fails for a
reason that has nothing to do with whether it works.

The pilot runs on three separate proteins, chosen disjoint from the ten. It
applies four thresholds fixed in advance and writes
`results/preparation/frozen_sampler.json`. Rebuilding the manifest then
generates Experiment 3's arms from that file.

Until this is done the plan prints a warning that Experiment 3's probe arms
are placeholders. Do not launch Experiment 3 before that warning disappears.

### Step 7. The rest (Yan, GPU)

```bash
python -m protein_conditioning.experiments.generate_sequences \
    --scope required --experiment experiment2 experiment3
bash run/evaluate.sh
```

`--scope required` runs the 600 sequences Pranam asked for by name. Drop the
flag for all 1,600. `python -m protein_conditioning.experiment_plan` prints
the split.

### Step 8. Analysis and figures (Anushka, laptop)

```bash
python -m protein_conditioning.analysis.load_results    # what exists so far
python -m protein_conditioning.analysis.figures
```

`load_results` prints a table of which stages have run per condition. The
figures render on partial data, so run them early.

---

## If something is wrong, it will say so here

| symptom | meaning |
|---|---|
| smoke test stops on the family table | wrong checkpoint, or preparation built with a different partition |
| `PANEL SHORT` from `select_references` | not enough structures downloaded, or too many fail the coordinate check |
| `REDO (different configuration)` | an existing result came from another checkpoint or threshold; it is being regenerated rather than mixed in |
| `REDO (incomplete)` | a previous job died partway; the finished part is kept but the condition is rerun |
| constraint satisfaction below 1.0 | the binding or pinning path is broken and that run is void |
