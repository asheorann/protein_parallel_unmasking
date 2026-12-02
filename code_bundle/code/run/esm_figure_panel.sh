#!/bin/bash
#SBATCH -J pfc_esm_panel
#SBATCH -A hpcusers
#SBATCH -p gpuq
#SBATCH -q normal
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH -o logs/esm_panel_%j.out
#SBATCH -e logs/esm_panel_%j.err
#
# Rerun Pranam's panel on the frozen-ESM-2 backbone, for the SIXTEEN conditions
# the paper figures actually draw, so the figures gain a third model series
# beside the from-scratch model and DPLM-150M.
#
# WHY THESE SIXTEEN AND NOT THE MANIFEST'S THIRTY-TWO. paper_figures draws
# exactly these; regenerating the other sixteen would not change a figure. The
# list is written out rather than taken from --scope required because the
# figure code names conditions literally, and a scope that drifts would
# silently leave a series half-drawn.
#
# WHY THE RESULTS ARE RESCORED AT THE END. paper_figures/pfclib.py draws TM
# from one scorer only: the v3 full-length reference-normalised TM-align with
# its deterministic permuted pairing. The ordinary score_reference_tm stage
# uses the older cropped-permuted convention. Mixing them would put two
# different measurements on one axis, so stage 4 rescores this panel with the
# same scorer the other two models were scored with.
#
# PREPARATION IS SHARED, DELIBERATELY: identical ten references, identical
# frozen masks, identical five seeds. That is what makes the from-scratch panel
# a no-pretrain ablation rather than a differently-conditioned experiment.
set -e
# SUBMIT FROM THE REPO ROOT. sbatch copies the script into its spool
# directory, so "$(dirname "$0")" is NOT the repo here; SLURM_SUBMIT_DIR is
# where sbatch was invoked. Guard on SLURM_JOB_ID: a login shell under an
# OnDemand session already exports SLURM_SUBMIT_DIR pointing elsewhere, so
# trusting it unconditionally sends a direct shell run to the wrong tree.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    cd "$SLURM_SUBMIT_DIR"
fi
test -d protein_conditioning || { echo "run this from the repo root"; exit 2; }
PY=${PY:-./venv2/bin/python}
export PYTHONPATH=.
export HF_HUB_OFFLINE=1                  # esm2_t30_150M_UR50D is cached
export PFC_RESULTS=${PFC_RESULTS:-results_esm150m}
CKPT=${CKPT:-ckpt/esm_hybrid/dms6_esm150m.pt}
FOLD_SEEDS=${FOLD_SEEDS:-"0 1 2 3 4"}
BATCH=${FOLD_BATCH:-4}

test -f "$CKPT" || { echo "missing $CKPT -- run run/train_esm_hybrid.sh first"; exit 2; }

F1="experiment1_fraction0_random_block1_family_confidence
experiment1_fraction10_random_block1_family_confidence
experiment1_fraction25_random_block1_family_confidence
experiment1_fraction50_random_block1_family_confidence
experiment1_fraction100_random_block1_family_confidence"
# figure 2: position choice (buried vs the random cell above) and exactness
F2="experiment2_fraction25_buried_block1_family_confidence
experiment2_fraction25_random_block1_exact_confidence
experiment2_fraction25_buried_block1_exact_confidence"
# figure 3: decoding rules at matched compute, plus the family-hidden ablation.
# NOTE the honest caveat: tau comes from results/preparation/frozen_sampler.json,
# which the pilot froze on the FROM-SCRATCH checkpoint. It is reused unchanged
# so the decoding comparison is like-for-like across backbones, but it is not
# tuned for this model and must not be described as if it were.
F3="experiment3_fraction25_random_block1_family_random
experiment3_fraction25_random_block1_family_margin
experiment3_fraction25_random_block1_family_attention_dapd
experiment3_fraction25_random_block1_family_probe5
experiment3_fraction25_random_block1_family_probe10
experiment3_fraction25_random_block1_family_probe10_family_hidden
experiment3_fraction25_random_block1_family_confidence_steps150
experiment3_fraction25_random_block1_family_confidence_steps200"

ALL=$(echo "$F1 $F2 $F3" | tr '\n' ' ')

echo "########## 0. leakage guard (cheap, and the run is void without it) ##########"
$PY tests/test_esm_hybrid.py

echo "########## 1. generate: 16 conditions x 10 proteins x 5 seeds ##########"
$PY -m protein_conditioning.experiments.generate_sequences \
    --conditions $ALL --ckpt "$CKPT" --ignore-pilot-status

echo "########## 2. fold with ESMFold, all five seeds ##########"
$PY -m protein_conditioning.evaluation.fold_conditions \
    --conditions $ALL --seeds $FOLD_SEEDS --batch-size "$BATCH"

echo "########## 3. sequence metrics (diversity/identity cross-check) ##########"
# The figures recompute identity and diversity themselves from the generated
# sequences, the same way for all three models. This stage is kept only as an
# independent cross-check, so a disagreement is visible rather than averaged.
$PY -m protein_conditioning.evaluation.sequence_metrics --conditions $ALL || true

echo "########## 4. rescore with the v3 scorer the figures read ##########"
# Own RERUN_OUT: the rescored filename is the condition id, which is identical
# across backbones, so sharing results/rerun_v3_5seed would overwrite the
# from-scratch panel's rescored files.
export RERUN_OUT="$PWD/$PFC_RESULTS/rerun_v3_5seed"
$PY -m protein_conditioning.rerun.native_fold --rescore-original --panel final

echo "########## 5. figures, now with three model series ##########"
cd paper_figures
../venv2/bin/python make_figures.py --repo .. --rerun rerun_v3_5seed \
    --esm-results "$PFC_RESULTS"

echo
echo "Read figures/figure1_partial_conditioning.tsv first: the rows tagged"
echo "'esm150m' beside 'ours' and 'dplm'. The question is whether the 25 %"
echo "cell has left the unrelated-reference control band. If it has not, the"
echo "0.105-bit gain in the denoiser did not reach a structural endpoint."
