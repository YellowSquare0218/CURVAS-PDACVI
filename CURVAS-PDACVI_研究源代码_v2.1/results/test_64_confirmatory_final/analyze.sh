#!/bin/bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/$1/$2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$D/code:$D/../pilot_pre_go:$D/../.." MPLCONFIGDIR="$D/.mpl_$1_$2"
mkdir -p figures
for s in qc baseline aggregate inventory endpoints audit_methods reliability supplement showcase figures verify; do
  engine=~/miniconda3/bin/python
  if [ "$s" = qc ]; then engine="$D/../../.venv/bin/python"; fi
  echo "$s $(date -u --iso-8601=seconds)" >> analysis.log
  "$engine" -B "$D/code/$s.py" >> analysis.log 2>&1
done
date -u --iso-8601=seconds > PASS
