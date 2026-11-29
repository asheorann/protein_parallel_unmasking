#!/bin/bash
# Preparation, CPU only, no GPU needed. Run this before booking a GPU.
# Order matters: annotation comes before reference selection, because the ten
# references are chosen to span measured secondary structure.
set -e
PY=${PY:-python}
$PY -m protein_conditioning.preparation.fetch_structures --out data/cath_domains
$PY -m protein_conditioning.preparation.annotate_residues
$PY -m protein_conditioning.preparation.select_references
$PY -m protein_conditioning.preparation.conditioning_masks
# the pilot tunes on DIFFERENT proteins, so it needs its own masks built from
# its own reference file. Without this the pilot silently runs on the final
# panel and every hyperparameter is chosen on the test set.
$PY -m protein_conditioning.preparation.conditioning_masks \
    --references results/preparation/pilot_references.json \
    --out results/preparation/pilot_masks.json
$PY -m protein_conditioning.experiment_plan
echo
echo "Preparation done. Review results/preparation/ before generating anything."
