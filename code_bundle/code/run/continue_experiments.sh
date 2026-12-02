#!/bin/bash
#SBATCH -J pfc_rest
#SBATCH -t 08:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/rest.out
#SBATCH -e logs/rest.err
# Experiments 2, 3, 3_high and 4, then the whole scoring chain.
#
# Run after run/experiment1_gate.sh and run/pilot_dependency.sh. It exists
# because the remaining work has two ordering constraints that a single
# --experiment call cannot express.
#
# CONSTRAINT 1, THE PILOT. The pilot REJECTED all four probe configurations, so
# the generation driver refuses the probe arms. Three of them are `required`
# scope -- Pranam asked for them by name -- so they are run here under
# --ignore-pilot-status, which the driver asks be recorded. The reason:
# the factorization gate is unreachable by construction rather than failed on
# the merits. It asks for the parallel-commit error to fall by 0.05 while the
# confidence arm's error is 0.0054, and the probe threshold is 0.30 while the
# largest dependency measured over 135k probed pairs is 0.067. The gate is NOT
# retuned, because a threshold moved after seeing the numbers is not a
# threshold; it stands as a reported failure, and the arms still run so the
# comparison Pranam asked for exists. Those two facts belong together in the
# write-up.
#
# CONSTRAINT 2, THE GATE VERDICT. Experiment 1 found 25 % conditioning sits at
# the unconditional background (Ref-TM 0.288 against 0.281 at 0 %) and only
# 100 % clears the same-fold threshold. So `experiment3_high`, filed as an
# optional extension, is now the ONLY cell where a structural endpoint can
# move, and it is run here rather than cut. Experiments 2 and 3 at 25 % are
# read on the local and mechanism endpoints, which do have dynamic range:
# local RMSD on the shared windows went 3.70 A to 2.22 A across the sweep.
set -e
PY=./venv2/bin/python

echo "########## Experiment 2: arrangement of the same 50 labels ##########"
$PY -m protein_conditioning.experiments.generate_sequences --experiment experiment2

echo "########## Experiment 3: the arms that need no override ##########"
$PY -m protein_conditioning.experiments.generate_sequences --conditions \
    experiment3_fraction25_random_block1_family_random \
    experiment3_fraction25_random_block1_family_margin \
    experiment3_fraction25_random_block1_family_attention_dapd \
    experiment3_fraction25_random_block1_family_confidence_steps150 \
    experiment3_fraction25_random_block1_family_confidence_steps200 \
    experiment3_high_fraction100_random_block1_family_confidence

echo "########## Experiment 3: the probe arms, pilot override, see header ##########"
$PY -m protein_conditioning.experiments.generate_sequences --ignore-pilot-status --conditions \
    experiment3_fraction25_random_block1_family_probe5 \
    experiment3_fraction25_random_block1_family_probe10 \
    experiment3_fraction25_random_block1_family_probe10_family_hidden \
    experiment3_high_fraction100_random_block1_family_probe5

echo "########## Experiment 4: does conditioning buy speed ##########"
# The smoke test already showed the entropy sampler committing one position per
# step at tolerance 1.0, so a flat curve here is the expected reading and the
# endpoint is forward passes to completion, not quality.
$PY -m protein_conditioning.experiments.generate_sequences --experiment experiment4

echo "########## ESMFold, seeds 0 and 1, the same ids as Experiment 1 ##########"
$PY -m protein_conditioning.evaluation.fold_conditions \
    --experiment experiment2 experiment3 experiment3_high experiment4 --seeds 0 1

echo "########## Reference TM-score against the deposited structures ##########"
$PY -m protein_conditioning.evaluation.score_reference_tm \
    --experiment experiment2 experiment3 experiment3_high experiment4

echo "########## Sequence metrics (no ESM-2: it is not a discriminator here) ##########"
$PY -m protein_conditioning.evaluation.sequence_metrics \
    --experiment experiment2 experiment3 experiment3_high experiment4 --no-perplexity

echo "########## Local structure: the PRIMARY endpoint of Experiment 2 ##########"
$PY -m protein_conditioning.evaluation.local_structure \
    --experiment experiment1 experiment2 experiment3 experiment3_high

echo "########## Factorization replay: the primary mechanism diagnostic ##########"
# The two panels use different references and different masks, so they are
# scored separately; the Experiment 1 confidence arm is the control the
# dependency arms are differenced against.
$PY -m protein_conditioning.evaluation.factorization_error --experiment experiment3 --seeds 0
$PY -m protein_conditioning.evaluation.factorization_error \
    --conditions experiment1_fraction25_random_block1_family_confidence --seeds 0

echo "########## What exists, the gate, and the figures ##########"
$PY -m protein_conditioning.analysis.load_results
$PY -m protein_conditioning.analysis.experiment1_gate
$PY -m protein_conditioning.analysis.figures

echo ALL DONE
