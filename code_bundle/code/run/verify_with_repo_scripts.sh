#!/bin/bash
#SBATCH -J pfc_verify
#SBATCH -t 06:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/verify.out
#SBATCH -e logs/verify.err
# Run the repository's OWN scripts, unmodified, over the results already on
# disk. Two purposes.
#
# 1. CLOSE A GAP I CREATED. run/continue_experiments.sh called the Python
#    modules directly and passed --no-perplexity to sequence_metrics, so ESM-2
#    pseudo-perplexity -- which run/evaluate.sh asks for -- was never computed.
#    The stage fingerprints its own arguments, so dropping the flag makes every
#    sequence_metrics file rescore by itself; no --force is needed and nothing
#    else recomputes.
#
# 2. SHOW WHETHER THE SHIPPED SCRIPTS RUN AS WRITTEN. Everything already
#    generated should print SKIP, which is the resumability claim being tested
#    rather than asserted. run/experiment3_dependency.sh is EXPECTED to fail:
#    its default scope includes the probe arms and the pilot stands rejected,
#    so the driver refuses and `set -e` ends it. That is the shipped behaviour
#    and it is recorded here rather than worked around.
#
# `set +e` on purpose: a non-zero exit from one script must not hide the rest.
set +e
PY=./venv2/bin/python

for s in experiment2_blocks experiment3_dependency experiment4_speed evaluate; do
  echo ""
  echo "################################################################"
  echo "########## run/$s.sh, unmodified"
  echo "################################################################"
  bash "run/$s.sh"
  echo "---------- exit code of run/$s.sh: $?"
done

echo ""
echo "########## sequence_metrics for the two experiments evaluate.sh omits"
# Its EXP default is "experiment1 experiment2 experiment3", so experiment3_high
# and experiment4 would keep the perplexity-free files I wrote.
$PY -m protein_conditioning.evaluation.sequence_metrics \
    --experiment experiment3_high experiment4
echo "---------- exit code: $?"

echo ""
echo "########## the confirmatory table, rebuilt on the completed stages"
$PY -m protein_conditioning.analysis.primary
echo "VERIFY DONE"
