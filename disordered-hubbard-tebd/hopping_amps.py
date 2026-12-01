import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# Define the theoretical avoided crossing model to extract t
def avoided_crossing_model(epsilon, t_fit):
    return np.sqrt(epsilon**2 + 4 * t_fit**2)

try:
    # Load the spectroscopy data from the CSV file
    data = pd.read_csv("transport_data.csv")
    
    # Extract the detuning axis (x-axis)
    detuning_axis = data['Detuning_Voltage'].values
    
    # Identify all columns containing the bond energy gaps
    bond_columns = [col for col in data.columns if 'Bond_' in col]
    
    extracted_t = []
    
    # Iterate through each bond's data and fit the curve to find t
    for col in bond_columns:
        noisy_gap = data[col].values
        popt, _ = curve_fit(avoided_crossing_model, detuning_axis, noisy_gap, p0=[1.00])
        
        # Take the absolute value in case the fit returned a negative t
        extracted_t.append(abs(popt[0]))
        
    # Convert to the numpy array expected by the TEBD engine
    t_random = np.array(extracted_t)
    L = len(t_random) + 1
    
    print(f"Successfully extracted {len(t_random):.2f} hopping parameters from avoided crossing data.")
    print(f"System size determined as L = {L:.2f}.")
    
    # Optional: Print the first few extracted t values for verification
    print(f"First three extracted t values: {t_random[0]:.2f}, {t_random[1]:.2f}, {t_random[2]:.2f}")
    
except FileNotFoundError:
    print("Error: 'transport_data.csv' not found. Place it in the working directory.")
except KeyError:
    print("Error: The CSV does not contain the expected 'Detuning_Voltage' column.")
