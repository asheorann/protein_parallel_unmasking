#!/bin/bash
#SBATCH -J pfc_e3
#SBATCH -t 10:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/e3.out
#SBATCH -e logs/e3.err
# Thresholds come from the pilot's frozen_sampler.json automatically, so no
# TAU is passed here: setting one by hand would be a second, unannounced
# hyperparameter choice. The driver also refuses to run the probe arms
# unless the pilot status says accepted.
#
# experiment3_high is an EXTENSION and is not run by default. Add it with
#   SCOPE="required design extension" EXPERIMENTS="experiment3 experiment3_high"
set -e
SCOPE=${SCOPE:-"required design"}
EXPERIMENTS=${EXPERIMENTS:-"experiment3"}
./venv2/bin/python -m protein_conditioning.experiments.generate_sequences \
    --experiment $EXPERIMENTS --scope $SCOPE
