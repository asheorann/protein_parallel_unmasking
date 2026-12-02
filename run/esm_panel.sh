#!/bin/bash
#SBATCH -J pfc_esm_panel
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/esm_panel.out
#SBATCH -e logs/esm_panel.err
# Regenerate Pranam's required panel on the frozen-ESM-2 backbone.
#
# Writes to results_esm150m/ via PFC_RESULTS. The from-scratch panel in
# results/ is NEVER touched: it is the no-pretrain ablation, on the identical
# frozen references and masks, which is the whole reason this is comparable.
# Preparation is not redirected -- same ten references, same frozen masks.
#
# RUN run/train_esm_hybrid.sh FIRST and read its closing CE report. If
# masked-identity CE has not fallen well below the from-scratch 3.14
# bits/residue, stop: a panel on a model that still cannot fold anything
# reproduces the floor at four times the cost.
set -e
PY=${PY:-./venv2/bin/python}
export PYTHONPATH=.
export HF_HUB_OFFLINE=1
export PFC_RESULTS=${PFC_RESULTS:-results_esm150m}
CKPT=${CKPT:-ckpt/esm_hybrid/dms6_esm150m.pt}
SEEDS=${SEEDS:-"0 1 2 3 4"}
FOLD_SEEDS=${FOLD_SEEDS:-"0 1"}

echo "########## 1. Pranam's twelve required conditions ##########"
# fractions 0/10/25/50/100 at random positions; buried-vs-random at 25 %;
# exact-vs-family at the same positions; random/probe5/probe10 decoding and
# the family-hidden ablation. --scope required reads them off the manifest
# rather than a list retyped here, so they cannot drift apart.
$PY -m protein_conditioning.experiments.generate_sequences \
    --scope required --ckpt "$CKPT" --ignore-pilot-status

echo "########## 2. cost-matched confidence controls ##########"
# The one positive dependency result on the old backbone (+1.80 pLDDT for
# probe5 over confidence) vanished against these: confidence at 150 and 200
# steps reached 35.1 and 35.0 against probe5's 34.8. Any claim that
# dependency-aware decoding helps MUST be read against equal NFE, so these
# are part of the required panel in practice whatever the manifest calls them.
$PY -m protein_conditioning.experiments.generate_sequences --conditions \
    experiment3_fraction25_random_block1_family_confidence_steps150 \
    experiment3_fraction25_random_block1_family_confidence_steps200 \
    experiment3_fraction25_random_block1_family_attention_dapd \
    experiment3_fraction25_random_block1_family_margin \
    --ckpt "$CKPT" --ignore-pilot-status

echo "########## 3. the 100 % cell, where a structural endpoint can move ##########"
# On the old backbone this was the ONLY cell with dynamic range (Ref-TM 0.521,
# 45 % above 0.5). Keep it: if the new model lifts the 25 % cells off the
# floor, this becomes the comparison that shows it; if it does not, this is
# again the only place anything is measurable.
$PY -m protein_conditioning.experiments.generate_sequences \
    --experiment experiment3_high --ckpt "$CKPT" --ignore-pilot-status

echo "########## 4. scoring ##########"
EXP="experiment1 experiment2 experiment3 experiment3_high"
$PY -m protein_conditioning.evaluation.fold_conditions --experiment $EXP --seeds $FOLD_SEEDS
$PY -m protein_conditioning.evaluation.score_reference_tm --experiment $EXP
$PY -m protein_conditioning.evaluation.sequence_metrics --experiment $EXP
$PY -m protein_conditioning.evaluation.local_structure --experiment experiment1 experiment2
$PY -m protein_conditioning.evaluation.factorization_error --experiment experiment3 --seeds 0
$PY -m protein_conditioning.evaluation.factorization_error \
    --conditions experiment1_fraction25_random_block1_family_confidence --seeds 0

echo "########## 5. analysis ##########"
$PY -m protein_conditioning.analysis.load_results
$PY -m protein_conditioning.analysis.experiment1_gate
$PY -m protein_conditioning.analysis.figures

echo
echo "The gate to read first: results_esm150m/analysis/experiment1_gate.md"
echo "On the old backbone 25 % conditioning sat at the unconditional"
echo "background and only 100 % cleared TM 0.5. If 25 % now clears it, the"
echo "position-selection and decoding comparisons finally have dynamic range"
echo "and Experiments 2 and 3 can be anchored where Pranam asked."
