# Travelling dark soliton in a 3D Fermi superfluid

Solves the mean-field Bogoliubov–de Gennes equations for a travelling dark soliton in a homogeneous 3D Fermi gas across the BEC–BCS crossover, computing the soliton energy `E_s(v)` and locating the velocity at which the soliton decays.

`soliton_bdg.py` is the self-consistent BdG solver; `scan_coupling.py` scans `E_s(v)` at fixed coupling; `run_scans.sh` reproduces a set of scans into `data/`; `analyze_decay.py` extracts the decay point from those scans.

Requires Python 3 with NumPy and SciPy.
