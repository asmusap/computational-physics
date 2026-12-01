#!/bin/bash
# E_s(v) scans at 1/(k_F a) = -0.18 used by analyze_decay.py (outputs go to data/).
# Each scan uses one process per CPU (override with --workers N); total runtime with 8 processes is roughly 4-5 hours.
set -e
cd "$(dirname "$0")"                                          # run from the code folder
PY=${PY:-python3}
C="$(seq -f '%.2f' 0.0 0.05 0.45 | paste -sd, -),$(seq -f '%.2f' 0.46 0.01 0.67 | paste -sd, -)"
W=$(seq -f '%.4f' 0.6025 0.0025 0.6400 | paste -sd, -)        # fine window, h = 0.5
G="0.0,0.1,0.2,0.3,0.4,0.5,0.55,0.58,$(seq -f '%.4f' 0.5975 0.0025 0.6325 | paste -sd, -)"

# h = 0.5, L = 60: coarse scan to v_pb, then fine window restarted from it
$PY -W ignore scan_coupling.py -0.18 data/m018_coarse --grid "$C"
$PY -W ignore scan_coupling.py -0.18 data/m018_fine --start data/m018_coarse_sol.npz --grid "$W"

# box-size check, h = 0.5
for L in 80 100; do
  $PY -W ignore scan_coupling.py -0.18 data/m018_L$L --L $L --grid "0.0,0.1,0.2,0.3,0.4,0.5,0.55,0.58,0.6,$W"
done

# grid-spacing series, L = 60
for h in 0.4 0.3; do
  $PY -W ignore scan_coupling.py -0.18 data/c018_L60_h${h#0.} --L 60 --h $h --grid "$G"
done
