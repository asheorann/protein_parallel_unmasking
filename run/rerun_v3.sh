#!/usr/bin/env bash
# Run from repo root. Each phase can be executed independently, including in
# different environments. No timer-based kill; inspect outputs and remaining allocation.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export RERUN_OUT="${RERUN_OUT:-$PWD/results/rerun_v3}"
CKPT=${CKPT:-ckpt/clustered_cath/dms6.pt}
BATCH=${FOLD_BATCH:-4}
DEVICE=${DEVICE:-cuda}
# Keep the same reference and seed subset in all new conditions.
read -ra SEED_ARRAY <<< "${SEEDS:-0 1}"
LIMIT_ARGS=(); if [[ -n ${LIMIT:-} ]]; then LIMIT_ARGS=(--limit "$LIMIT"); fi
G=(--seeds "${SEED_ARRAY[@]}" "${LIMIT_ARGS[@]}" --device "$DEVICE")
case "${1:-help}" in
  preflight)
    "$PY" -m compileall -q protein_conditioning tests
    PYTHONPATH=. "$PY" tests/test_rerun_v2.py
    PYTHONPATH=. "$PY" tests/test_rerun_v3.py
    "$PY" -m protein_conditioning.rerun.cpu_audit
    "$PY" -m protein_conditioning.rerun.compare
    "$PY" - "$CKPT" <<'PY'
import sys
from pathlib import Path
from protein_conditioning.rerun.common import refs,paths
from protein_conditioning.rerun.native_fold import validated_ref
assert Path(sys.argv[1]).is_file(), 'Restore the original trained checkpoint first'
import tmtools
for pilot in (False,True):
    for r in refs(pilot): validated_ref(r,paths.STRUCTURES)
print('Checkpoint path, tmtools, and native reference mappings checked. Test actual pretrained DPLM and ESMFold separately.')
PY
    ;;
  native) "$PY" -m protein_conditioning.rerun.native_fold --native --panel both --batch "$BATCH" ;;
  info) "$PY" -m protein_conditioning.rerun.information --ckpt "$CKPT" --device "$DEVICE" ;;
  pilot)
    "$PY" -m protein_conditioning.rerun.selector_replay capture --panel pilot --ckpt "$CKPT" --device "$DEVICE"
    "$PY" -m protein_conditioning.rerun.selector_replay select --panel pilot
    "$PY" -m protein_conditioning.rerun.selector_replay score --panel pilot --ckpt "$CKPT" --device "$DEVICE"
    "$PY" -m protein_conditioning.rerun.selector_replay freeze
    "$PY" -m protein_conditioning.rerun.attention_audit --panel pilot
    ;;
  final-mechanism)
    "$PY" -m protein_conditioning.rerun.selector_replay capture --panel final --ckpt "$CKPT" --device "$DEVICE"
    "$PY" -m protein_conditioning.rerun.selector_replay select --panel final
    "$PY" -m protein_conditioning.rerun.selector_replay score --panel final --ckpt "$CKPT" --device "$DEVICE"
    "$PY" -m protein_conditioning.rerun.attention_audit --panel final
    ;;
  dependency)
    "$PY" -m protein_conditioning.rerun.generate --model mdm --ckpt "$CKPT" --fractions 25 --arms true coverage shuffled family_hidden "${G[@]}"
    # Original 100/200-step confidence controls exist already; reuse on matching keys.
    ;;
  trajectory) "$PY" -m protein_conditioning.rerun.trajectory --ckpt "$CKPT" --device "$DEVICE" --seeds 0 ;;
  dplm)
    # Primary arms first; run in DPLM environment if necessary.
    "$PY" -m protein_conditioning.rerun.generate --model dplm --fractions 0 25 100 "${G[@]}"
    "$PY" -m protein_conditioning.rerun.generate --model dplm --fractions 0 --arms native "${G[@]}"
    "$PY" -m protein_conditioning.rerun.generate --model dplm --fractions 100 --arms pattern_shuffle "${G[@]}"
    "$PY" -m protein_conditioning.rerun.generate --model dplm --fractions 25 --arms exact "${G[@]}"
    ;;
  partial)
    "$PY" -m protein_conditioning.rerun.generate --model mdm --ckpt "$CKPT" --fractions 70 "${G[@]}"
    "$PY" -m protein_conditioning.rerun.generate --model dplm --fractions 70 "${G[@]}"
    ;;
  fold) "$PY" -m protein_conditioning.rerun.native_fold --generated --batch "$BATCH" ;;
  cpu)
    "$PY" -m protein_conditioning.rerun.native_fold --rescore-original
    "$PY" -m protein_conditioning.rerun.compare
    ;;
  *) echo 'Usage: bash run/rerun_v3.sh {preflight|native|info|pilot|final-mechanism|dependency|trajectory|dplm|partial|fold|cpu}'; exit 2 ;;
esac
