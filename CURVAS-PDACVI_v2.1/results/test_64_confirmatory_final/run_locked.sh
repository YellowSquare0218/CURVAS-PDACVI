#!/bin/bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D"
sha256sum -c --quiet code.sha256
s="${1:?split}"
case "$s" in
  test64) test -f "$s/explicit_unblind_authorization.txt" ;;
  val5|dev40) ;;
  *) exit 2 ;;
esac
test ! -e "$s/gate.csv"
mkdir -p "$s/NoAnatGate" qc_flagged_vessels
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$D/code:$D/../pilot_pre_go:$D/../.." MPLCONFIGDIR="$D/.mpl_flag"
if [ "$s" != dev40 ]; then
  test -s "$s/NoAnatGate/inputs.json"
  test ! -e "$s/NoAnatGate/stacks"
  bash prepare.sh "$s"
fi
(cd "$s/NoAnatGate"; ~/miniconda3/bin/python -B ../../gate.py; ~/miniconda3/bin/python -B ../../flagplot.py)
~/miniconda3/bin/python -B subset.py "$s"
bash analyze.sh "$s" NoAnatGate
if [ "$s" != dev40 ]; then
  for m in StrictCase Primary; do bash analyze.sh "$s" "$m"; done
fi
sha256sum -c --quiet code.sha256
