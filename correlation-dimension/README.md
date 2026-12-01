# Correlation dimension of a time series

Reconstructs the phase space of a scalar time series — optimal delay and embedding window from the C–C method, then estimates the Grassberger–Procaccia correlation dimension `D_2` using a Theiler window to remove trivial temporal correlations.

Run `python cc_embedding_v2.py` with a `noisy_data.csv` (one value per line) in the folder. Requires Python 3 with NumPy, SciPy, and Matplotlib.
