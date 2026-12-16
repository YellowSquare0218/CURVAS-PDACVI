#!/bin/bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/$1/NoAnatGate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$D/code:$D/../pilot_pre_go:$D/../.."
P="$D/../../.venv/bin/python"
T=~/miniconda3/bin/python
for s in 'qc --headers' native check_inputs qc baseline simulate; do
  read -ra arg <<< "$s"
  engine=$P
  if [ "$s" = baseline ]; then engine=$T; fi
  echo "$s $(date -u --iso-8601=seconds)" >> prepare.log
  "$engine" -B "$D/code/${arg[0]}.py" "${arg[@]:1}" >> prepare.log 2>&1
done
date -u --iso-8601=seconds > PREPARED
