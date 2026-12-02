#!/bin/bash
#SBATCH -J pfc_eval
#SBATCH -t 12:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/evaluate.out
#SBATCH -e logs/evaluate.err
# Scoring. SEEDS must be the same ids for every condition and must be chosen
# before anyone looks at a generated sequence.
set -e
PY=${PY:-./venv2/bin/python}
SEEDS=${SEEDS:-"0 1"}
# the optional extensions are excluded by default; add them explicitly
EXP=${EXP:-"experiment1 experiment2 experiment3"}

$PY -m protein_conditioning.evaluation.fold_conditions --experiment $EXP --seeds $SEEDS
$PY -m protein_conditioning.evaluation.score_reference_tm --experiment $EXP
$PY -m protein_conditioning.evaluation.sequence_metrics --experiment $EXP
$PY -m protein_conditioning.evaluation.local_structure --experiment experiment1 experiment2
# The two panels use different references and different masks, so they are
# scored separately. And the FINAL factorization comparison needs the
# confidence baseline from experiment 1, because the primary mechanism
# endpoint is the difference E(confidence) - E(dependency): without the
# control there is nothing to subtract.
$PY -m protein_conditioning.evaluation.factorization_error \
    --experiment experiment3 --seeds 0
$PY -m protein_conditioning.evaluation.factorization_error \
    --conditions experiment1_fraction25_random_block1_family_confidence \
    --seeds 0
$PY -m protein_conditioning.analysis.load_results
$PY -m protein_conditioning.analysis.experiment1_gate
$PY -m protein_conditioning.analysis.figures
