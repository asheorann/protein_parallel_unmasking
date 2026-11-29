#!/bin/bash
#SBATCH -J pfc_e2
#SBATCH -t 08:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/e2.out
#SBATCH -e logs/e2.err
set -e
./venv2/bin/python -m protein_conditioning.experiments.generate_sequences --experiment experiment2
