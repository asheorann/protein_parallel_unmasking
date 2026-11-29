#!/bin/bash
#SBATCH -J pfc_e1
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/e1.out
#SBATCH -e logs/e1.err
# Experiment 1 is the gate: it decides the conditioning anchor for 2 and 3.
# Do not launch e2/e3 until protein_conditioning.analysis.exp1 has been read.
set -e
./venv2/bin/python -m protein_conditioning.experiments.generate_sequences --experiment experiment1
# fold_structures.py is the copied scorer from the previous project and takes
# that project's file format. The driver for THIS repository's per-condition
# files is fold_conditions.
./venv2/bin/python -m protein_conditioning.evaluation.fold_conditions \
    --experiment experiment1 --seeds 0 1
./venv2/bin/python -m protein_conditioning.evaluation.score_reference_tm \
    --experiment experiment1
./venv2/bin/python -m protein_conditioning.analysis.experiment1_gate
