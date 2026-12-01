import numpy as np

# Extract hopping parameters (1st, 5th, and 15th bonds)
t_1 = t_random[0]
t_5 = t_random[4]
t_16 = t_random[15]

# Convert lists to arrays for safe indexing
t_arr = np.array(times)
S_charge_arr = np.array(S_charge_list)

# Safely extract S_charge at t=10.00 and t=15.00
S_charge_15 = S_charge_arr[np.isclose(t_arr, 15.00)][0]
S_charge_10 = S_charge_arr[np.isclose(t_arr, 10.00)][0]

# Calculate the charge entropy metric for the t=10 to t=15 window
charge_metric = (S_charge_15 - S_charge_10) / 5.00

# Write outputs to a text file (Numerical values only, space-separated)
output_filename = "output_values.txt"

with open(output_filename, "w") as f:
    f.write(f"{t_5:.2f} {t_16:.2f} {E_initial:.2f} {S_charge_10:.2f} {charge_metric:.3f} {m_A:.2f} {m_spin:.2f}\n")

print(f"Successfully saved calculated variables to {output_filename}")
