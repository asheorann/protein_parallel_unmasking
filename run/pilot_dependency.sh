#!/bin/bash
#SBATCH -J pfc_pilot
#SBATCH -t 03:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/pilot.out
#SBATCH -e logs/pilot.err
# Rev 6 pilot: mechanism endpoints only, separate references, no folding.
# Freezes tau and the probe count before the final panel is touched.
set -e
PY=./venv2/bin/python
# 1. generate on the PILOT references, which have their own masks
$PY -m protein_conditioning.experiments.generate_sequences --pilot
# 2. the factorization gate needs this stage, so it runs before the analysis
$PY -m protein_conditioning.evaluation.factorization_error \
    --experiment pilot --seeds 0
# 3. apply the pre-registered gates and freeze a configuration
$PY -m protein_conditioning.analysis.pilot_dependency
# 4. rebuild the plan so experiment 3 is generated from that choice
$PY -m protein_conditioning.experiment_plan
