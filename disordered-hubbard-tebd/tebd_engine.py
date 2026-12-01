import warnings
import numpy as np
import matplotlib.pyplot as plt
from tenpy.networks.mps import MPS
from tenpy.models.hubbard import FermiHubbardChain
from tenpy.algorithms import tebd

warnings.filterwarnings('ignore')

U_int = 12.00
V_int = 2.00
dt = 0.25
t_max = 15.00
steps = int(t_max / dt)
bond_cut = 5

model_params = {
    'L': L,
    't': t_random,
    'U': U_int,
    'V': V_int,
    'mu': 0.00,
    'bc_MPS': 'finite',
    'cons_N': 'N',
    'cons_Sz': 'Sz'
}

# --- Convergence Strategy Setup ---
chi_test_list = [50, 100, 150, 200, 250]
tolerance_pct = 2.5  # Target maximum percentage change (5.00%)
converged = False

# Arrays to store the previous trajectory for comparison
prev_S_total = np.zeros(steps + 1)
prev_S_charge = np.zeros(steps + 1)
prev_S_spin = np.zeros(steps + 1)

print("Starting automated convergence testing...")

# --- Outer Convergence Loop ---
for chi in chi_test_list:
    print(f"\n--- Testing Chi = {float(chi):.2f} ---")
    
    # Re-initialize the model and state
    M = FermiHubbardChain(model_params)
    product_state = ["up", "down"] * (L // 2)
    psi = MPS.from_product_state(M.lat.mps_sites(), product_state, bc=M.lat.bc_MPS)

    # --- Calculate Initial Energy ---
    # Evaluate <psi|H|psi> using the model's Hamiltonian MPO
    E_initial = M.H_MPO.expectation_value(psi)
    print(f"Initial State Energy: {E_initial:.2f}")

    # Force a hard truncation at the current test Chi
    tebd_params = {
        'order': 4,
        'dt': dt,
        'N_steps': 1,
        'trunc_params': {
            'chi_max': chi,
            'trunc_cut': 0.00,  
            'svd_min': 1e-10
        }
    }
    eng = tebd.TEBDEngine(psi, M, tebd_params)

    # Initialize lists using the same variable names as previous codes
    times = []
    chi_list = []
    S_total_list = []
    S_charge_list = []
    S_spin_list = []

    # Time Evolution
    for step in range(steps + 1):
        if step > 0:
            eng.run()
            
        current_t = step * dt
        current_chi = max(psi.chi)
        S_total = psi.entanglement_entropy()[bond_cut]
        
        # Calculate charge and spin resolved entropies
        SVs = psi.get_SL(bond_cut)
        p_weights = SVs**2

        charges = psi.get_B(bond_cut).get_leg('vL').to_qflat()
        N_charges = charges[:, 0]
        Sz_charges = charges[:, 1]

        charge_sectors = np.unique(N_charges)
        S_charge = 0.00
        for q_N in charge_sectors:
            mask = (N_charges == q_N)
            p_q = np.sum(p_weights[mask])
            if p_q > 1e-12:
                S_charge -= p_q * np.log(p_q)

        spin_sectors = np.unique(Sz_charges)
        S_spin = 0.00
        for q_Sz in spin_sectors:
            mask = (Sz_charges == q_Sz)
            p_q = np.sum(p_weights[mask])
            if p_q > 1e-12:
                S_spin -= p_q * np.log(p_q)

        # Store metrics into the final variables
        times.append(current_t)
        chi_list.append(current_chi)
        S_total_list.append(S_total)
        S_charge_list.append(S_charge)
        S_spin_list.append(S_spin)

    # --- Convergence Check ---
    curr_S_total = np.array(S_total_list)
    curr_S_charge = np.array(S_charge_list)
    curr_S_spin = np.array(S_spin_list)
    
    if chi > chi_test_list[0]:
        # Calculate maximum percentage difference across the entire time array
        # np.maximum is used to prevent division by zero at t=0.00
        pct_total = np.max(np.abs(curr_S_total - prev_S_total) / np.maximum(prev_S_total, 1e-10)) * 100.00
        pct_charge = np.max(np.abs(curr_S_charge - prev_S_charge) / np.maximum(prev_S_charge, 1e-10)) * 100.00
        pct_spin = np.max(np.abs(curr_S_spin - prev_S_spin) / np.maximum(prev_S_spin, 1e-10)) * 100.00
        
        print(f"Max % Change -> S_total: {pct_total:.2f}% | S_charge: {pct_charge:.2f}% | S_spin: {pct_spin:.2f}%")
        
        if pct_total < tolerance_pct and pct_charge < tolerance_pct and pct_spin < tolerance_pct:
            print(f"Convergence reached at Chi = {float(chi):.2f} within {tolerance_pct:.2f}% tolerance.")
            converged = True
            break
            
    # Update previous arrays for the next iteration
    prev_S_total = curr_S_total
    prev_S_charge = curr_S_charge
    prev_S_spin = curr_S_spin

if not converged:
    print(f"\nWarning: Strict convergence not reached up to Chi = {float(chi_test_list[-1]):.2f}.")

# --- Plotting Final Converged Result ---
plt.figure(figsize=(8.00, 5.00))
plt.plot(times, S_total_list, label='S_total', marker='o', color='teal')
plt.plot(times, S_charge_list, label='S_charge', marker='s', color='orange')
plt.plot(times, S_spin_list, label='S_spin', marker='^', color='purple')

plt.xlabel('Time (t)')
plt.ylabel('Entanglement Entropy (S)')
plt.title('Converged Entanglement Growth')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
