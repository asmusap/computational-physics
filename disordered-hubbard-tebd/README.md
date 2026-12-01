# Entanglement growth in a disordered Fermi–Hubbard chain

Time-evolves a disordered Fermi–Hubbard chain with TEBD (tensor networks) and tracks the total, charge-resolved, and spin-resolved entanglement entropy, which grow logarithmically in time.

The scripts are meant to run in one interpreter session, in order (`hopping_amps.py` → `tebd_engine.py` → `semilog_fit.py` / `output_generation.py`); later scripts use variables defined by earlier ones. `hopping_amps.py` reads the disorder realisation from a `transport_data.csv` placed in the folder.

Requires Python 3 with NumPy, SciPy, pandas, Matplotlib, and TenPy.
