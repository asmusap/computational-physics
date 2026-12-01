import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, cdist
import time
import os

# ==========================================
# 1. The C-C Method (Finds tau and m)
# ==========================================
def cc_correlation_integral(data, m, r):
    """Calculates correlation integral using Chebyshev distance for C-C method."""
    M = len(data) - (m - 1)
    if M < 2:
        return 0.0
    
    embedded = np.array([data[i:i+m] for i in range(M)])
    distances = pdist(embedded, metric='chebyshev')
    return np.sum(distances <= r) / (M * (M - 1) / 2.0)

def cc_method(x, max_t=200):
    """Computes the optimal delay and embedding window statistics."""
    sigma = np.std(x)
    m_vals = [2, 3, 4, 5]
    r_vals = [0.5 * sigma, 1.0 * sigma, 1.5 * sigma, 2.0 * sigma]
    
    S_mean = np.zeros(max_t)
    delta_S_mean = np.zeros(max_t)
    S_cor = np.zeros(max_t)
    
    for t in range(1, max_t + 1):
        S_t_list = []
        delta_S_t_list = []
        
        for m in m_vals:
            S_m_r = []
            for r in r_vals:
                S_sub_list = []
                for s in range(t):
                    sub_series = x[s::t]
                    if len(sub_series) - (m - 1) < 2:
                        continue
                    
                    C_m = cc_correlation_integral(sub_series, m, r)
                    C_1 = cc_correlation_integral(sub_series, 1, r)
                    S_sub_list.append(C_m - (C_1 ** m))
                
                if S_sub_list:
                    S_m_r.append(np.mean(S_sub_list))
            
            if S_m_r:
                S_t_list.extend(S_m_r)
                delta_S_t_list.append(np.max(S_m_r) - np.min(S_m_r))
                
        if S_t_list:
            S_mean[t-1] = np.mean(S_t_list)
            delta_S_mean[t-1] = np.mean(delta_S_t_list)
            S_cor[t-1] = delta_S_mean[t-1] + abs(S_mean[t-1])
            
    return S_mean, S_cor

def find_optimal_parameters(S_mean, S_cor):
    """Extracts the lag (tau) and dimension (m) from C-C statistics."""
    tau = 1
    for i in range(1, len(S_mean)):
        if S_mean[i-1] * S_mean[i] < 0:
            tau = i + 1
            break

    minima = (np.diff(np.sign(np.diff(S_cor))) > 0).nonzero()[0] + 1
    
    if len(minima) >= 2 and np.isclose(minima[0], 0, atol=2) and np.isclose(minima[1], 0, atol=2):
        minima = np.delete(minima, 1)

    valid_minima = [idx for idx in minima if (idx + 1) > tau]
    
    if valid_minima:
        tau_w = valid_minima[np.argmin(S_cor[valid_minima])] + 1
    else:
        tau_w = np.argmin(S_cor[tau:]) + tau + 1
        
    m = int(np.ceil(tau_w / tau)) + 1 if tau != 0 else 1
    return tau, tau_w, m

# ==========================================
# 2. Grassberger-Procaccia (Finds D2)
# ==========================================
def delay_embedding(data, m, tau):
    """Reconstructs the phase space using the delay coordinate method."""
    N = len(data)
    M = N - (m - 1) * tau
    if M < 2:
        raise ValueError("Time series is too short for these embedding parameters.")
    embedded = np.array([data[i : i + (m - 1) * tau + 1 : tau] for i in range(M)])
    return embedded

def grassberger_procaccia(data, m, tau, r_vals, max_points=4000, theiler_multiplier=3):
    """
    Calculates the Correlation Integral with a Theiler Window to remove 
    trivial temporal correlations.
    """
    embedded = delay_embedding(data, m, tau)
    theiler_window = tau * theiler_multiplier
    
    if len(embedded) > max_points:
        step = max(1, len(embedded) // max_points)
        indices = np.arange(0, len(embedded), step)
        embedded = embedded[indices]
        theiler_window = max(1, theiler_window // step)
        
    distances = cdist(embedded, embedded, metric='euclidean')
    
    N_pts = len(embedded)
    mask = np.ones((N_pts, N_pts), dtype=bool)
    for i in range(N_pts):
        lower = max(0, i - theiler_window)
        upper = min(N_pts, i + theiler_window + 1)
        mask[i, lower:upper] = False
        
    valid_pairs = np.sum(mask)
    
    C_r = np.zeros(len(r_vals))
    for i, r in enumerate(r_vals):
        C_r[i] = np.sum((distances <= r) & mask) / valid_pairs
        
    return C_r

def estimate_scaling_region(r_vals, C_r, noise_level=0.05, data_std=1.0):
    """
    Extracts fractal dimension by avoiding the noise floor and hunting 
    for the most stable derivative plateau.
    """
    valid = C_r > 0
    log_r = np.log(r_vals[valid])
    log_C = np.log(C_r[valid])
    
    if len(log_r) < 5:
        return log_r, log_C, np.zeros_like(log_r), np.nan
        
    local_slopes = np.gradient(log_C, log_r)
    
    noise_radius = noise_level * data_std
    log_noise_radius = np.log(noise_radius)
    
    upper_bound = log_r[-int(len(log_r)*0.2)]
    
    valid_plateau_idx = np.where((log_r > log_noise_radius) & (log_r < upper_bound))[0]
    
    if len(valid_plateau_idx) > 3:
        window_size = max(3, len(valid_plateau_idx) // 3)
        min_var = float('inf')
        best_slope = np.nan
        
        for i in range(len(valid_plateau_idx) - window_size):
            segment = local_slopes[valid_plateau_idx[i : i + window_size]]
            var = np.var(segment)
            if var < min_var:
                min_var = var
                best_slope = np.median(segment)
                
        estimated_D2 = best_slope
    else:
        estimated_D2 = np.median(local_slopes)
        
    return log_r, log_C, local_slopes, estimated_D2

# ==========================================
# 3. Main Execution and Plotting
# ==========================================
if __name__ == "__main__":
    filename = "noisy_data.csv"
    
    # 1. Load Data from CSV
    print(f"Loading data from '{filename}'...")
    if not os.path.exists(filename):
        print(f"Error: Could not find '{filename}'. Please ensure the file is in the same directory as the script.")
        exit()
        
    data = np.loadtxt(filename, delimiter=",")
    
    noise_level = 0.05 
    data_std = np.std(data)
    print(f"Successfully loaded {len(data)} points.")
    
    # 2. Run C-C Method
    print("\n--- Phase 1: C-C Method ---")
    start_time = time.time()
    S_mean, S_cor = cc_method(data, max_t=200) 
    tau, tau_w, m = find_optimal_parameters(S_mean, S_cor)
    cc_time = time.time() - start_time
    
    print(f"C-C Exec Time      : {cc_time:.2f} seconds")
    print(f"Optimal Lag (tau)  : {tau}")
    print(f"Optimal Window     : {tau_w}")
    print(f"Embedding Dim (m0) : {m}")
    
    # 3. Run Grassberger-Procaccia
    print("\n--- Phase 2: Grassberger-Procaccia ---")
    attractor_radius = np.max(data) - np.min(data)
    r_vals = np.logspace(np.log10(attractor_radius * 0.001), 
                         np.log10(attractor_radius * 0.5), 
                         num=50)
    
    # Explicitly define W (Theiler window) to save it later
    theiler_multiplier = 3
    W = tau * theiler_multiplier
    
    print(f"Embedding data in m={m} with lag={tau} (Theiler window W={W})...")
    C_r = grassberger_procaccia(data, m, tau, r_vals, theiler_multiplier=theiler_multiplier)
    
    log_r, log_C, local_slopes, D2 = estimate_scaling_region(
        r_vals, C_r, noise_level=noise_level, data_std=data_std
    )
    
    print(f"Estimated D2       : {D2:.2f}")

    # ------------------------------------------
    # 4. Save Final Parameters to TXT
    # ------------------------------------------
    out_filename = "out_values.txt"
    with open(out_filename, "w") as f:
        # Ensures tau, tau_w, m, and W are cast to integers, and D2 is formatted to 2 decimal places
        f.write(f"{int(tau)},{int(tau_w)},{int(m)},{int(W)},{D2:.2f}\n")
    print(f"\nValues successfully saved to '{out_filename}'.")
    
    # ------------------------------------------
    # 5. Visualizing the Results 
    # ------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    
    # Plot 1: Log-Log Plot
    ax1.plot(log_r, log_C, 'o-', markersize=4, label=r'$\ln C(r)$')
    fit_line = log_r * D2 + (np.mean(log_C) - D2 * np.mean(log_r))
    ax1.plot(log_r, fit_line, 'r--', alpha=0.7, label=r'Fit (Slope $\approx$ {:.2f})'.format(D2))
    ax1.axvline(np.log(noise_level * data_std), color='grey', linestyle=':', label='Noise Floor')
    
    ax1.set_ylabel(r'$\ln C(r)$')
    ax1.set_title(r'Grassberger-Procaccia Correlation Integral ($m={}, \tau={}$)'.format(m, tau))
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Plot 2: Local Derivative
    ax2.plot(log_r, local_slopes, 'g^-', markersize=4, label=r'Local Slope ($D_2$)')
    ax2.axvline(np.log(noise_level * data_std), color='grey', linestyle=':')
    
    ax2.set_xlabel(r'$\ln r$')
    ax2.set_ylabel(r'$d(\ln C) / d(\ln r)$')
    ax2.set_title(r'Local Derivative (Plateau Estimation)')
    ax2.set_ylim(0, max(m, 5)) 
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.show()
