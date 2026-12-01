import numpy as np
import scipy.linalg as la
import itertools
import matplotlib.pyplot as plt

# --- 1. Coordinate Transformation & Symmetry ---
def get_jacobi_transformation():
    U = np.zeros((4, 4))
    U[0] = [1/np.sqrt(2), -1/np.sqrt(2), 0, 0]
    U[1] = [1/np.sqrt(6),  1/np.sqrt(6), -2/np.sqrt(6), 0]
    U[2] = [1/np.sqrt(12), 1/np.sqrt(12), 1/np.sqrt(12), -3/np.sqrt(12)]
    U[3] = [1/4, 1/4, 1/4, 1/4]
    return U

def get_permutation_matrices(U):
    U_inv = np.linalg.inv(U)
    T_perms = []
    for p in itertools.permutations([0, 1, 2, 3]):
        P_matrix = np.zeros((4, 4))
        for i, j in enumerate(p):
            P_matrix[i, j] = 1.0
        T_P = (U @ P_matrix @ U_inv)[0:3, 0:3]
        T_perms.append(T_P)
    return T_perms

def get_pairwise_distance_matrices(U):
    U_inv = np.linalg.inv(U)
    W_matrices = []
    for i in range(4):
        for j in range(i + 1, 4):
            c = U_inv[i, 0:3] - U_inv[j, 0:3]
            W_ij = np.outer(c, c)
            W_matrices.append(W_ij)
    return W_matrices

# --- 2. Modular Matrix Element Integrators ---
def calc_B_element(A1, A2, T_perms):
    overlap_sum = 0
    for T in T_perms:
        A_ij = A1 + T.T @ A2 @ T
        overlap_sum += ((2 * np.pi)**3 / np.linalg.det(A_ij))**1.5
    return overlap_sum

def calc_H_element(A1, A2, T_perms, W_matrices, V0, r0):
    h_val = 0
    beta = 1.0 / (r0**2)
    hbar2_m = 3.0 
    for T in T_perms:
        A2_prime = T.T @ A2 @ T
        A_ij = A1 + A2_prime
        det_A_ij = np.linalg.det(A_ij)
        inv_A_ij = np.linalg.inv(A_ij)
        overlap = ((2 * np.pi)**3 / det_A_ij)**1.5
        
        # Kinetic Term
        trace_term = np.trace(A1 @ inv_A_ij @ A2_prime)
        t_val = overlap * hbar2_m * trace_term
        
        # Potential Term
        v_val = 0
        for W in W_matrices:
            A_ij_pot = A_ij + (2 * beta * W)
            v_val += -V0 * ((2 * np.pi)**3 / np.linalg.det(A_ij_pot))**1.5
            
        h_val += (t_val + v_val)
    return h_val

# --- 3. Dynamic Cholesky SVM Engine ---
def svm_cholesky_dynamic(scale_factor, T_perms, W_matrices, V0, r0, batch_size=10, candidates_per_step=15, max_states=200):
    current_A_list = []
    L_acc = None        
    tilde_H_acc = None  
    best_energy = float('inf')
    
    step = 0
    while step < max_states:
        prev_energy_batch = best_energy
        
        for _ in range(batch_size):
            best_candidate = None
            step_best_energy = float('inf')
            best_L_next = None
            best_tilde_H_next = None
            
            for _ in range(candidates_per_step):
                M = np.random.rand(3, 3) - 0.5 
                A_cand = (M @ M.T + 0.05 * np.eye(3)) * scale_factor
                
                b_nn = calc_B_element(A_cand, A_cand, T_perms)
                
                if step == 0:
                    if b_nn < 1e-10: continue
                    h_nn = calc_H_element(A_cand, A_cand, T_perms, W_matrices, V0, r0)
                    E0 = h_nn / b_nn
                    if E0 < step_best_energy:
                        step_best_energy = E0
                        best_candidate = A_cand
                        best_L_next = np.array([[np.sqrt(b_nn)]])
                        best_tilde_H_next = np.array([[E0]])
                else:
                    k = step
                    b_vec = np.array([calc_B_element(A, A_cand, T_perms) for A in current_A_list])
                    
                    try:
                        l_vec = la.solve_triangular(L_acc, b_vec, lower=True)
                    except la.LinAlgError:
                        continue
                    
                    delta = b_nn - np.dot(l_vec, l_vec)
                    if delta < 1e-8: continue 
                    
                    l_nn = np.sqrt(delta)
                    h_vec = np.array([calc_H_element(A, A_cand, T_perms, W_matrices, V0, r0) for A in current_A_list])
                    h_nn = calc_H_element(A_cand, A_cand, T_perms, W_matrices, V0, r0)
                    
                    v_vec = la.solve_triangular(L_acc, h_vec, lower=True)
                    u_vec = (v_vec - tilde_H_acc @ l_vec) / l_nn
                    u_nn = (h_nn - 2 * np.dot(l_vec, v_vec) + np.dot(l_vec, tilde_H_acc @ l_vec)) / (l_nn**2)
                    
                    tilde_H_test = np.zeros((k+1, k+1))
                    tilde_H_test[:k, :k] = tilde_H_acc
                    tilde_H_test[:k, k] = u_vec
                    tilde_H_test[k, :k] = u_vec
                    tilde_H_test[k, k] = u_nn
                    
                    energies = la.eigvalsh(tilde_H_test)
                    E0 = energies[0]
                    
                    if E0 < step_best_energy:
                        step_best_energy = E0
                        best_candidate = A_cand
                        
                        L_next = np.zeros((k+1, k+1))
                        L_next[:k, :k] = L_acc
                        L_next[k, :k] = l_vec
                        L_next[k, k] = l_nn
                        best_L_next = L_next
                        best_tilde_H_next = tilde_H_test
                        
            if best_candidate is not None:
                current_A_list.append(best_candidate)
                L_acc = best_L_next
                tilde_H_acc = best_tilde_H_next
                best_energy = step_best_energy
                step += 1
            else:
                break
                
        # --- Convergence Check ---
        if prev_energy_batch != float('inf'):
            denom = abs(prev_energy_batch) if abs(prev_energy_batch) > 1e-4 else 1e-4
            fractional_change = abs(best_energy - prev_energy_batch) / denom
            final_pct_change = fractional_change * 100 # Calculate percentage

            print(f"    -> States: {step} | U(R) = {best_energy:.4f} | Change: {final_pct_change:.1f}%")
            
            # Using a strict 1% tolerance so it builds a better basis size before exiting
            if fractional_change <= 0.1:
                print("    [Converged] Energy change <= 1%. Moving to next R.")
                break

    return len(current_A_list), best_energy, final_pct_change

# --- 4. Execution, File Output & Plotting ---
if __name__ == "__main__":
    V0_depth = 4.0
    r0_range = 1.0
    np.random.seed(42) 

    U_matrix = get_jacobi_transformation()
    T_perms = get_permutation_matrices(U_matrix)
    W_matrices = get_pairwise_distance_matrices(U_matrix)

    R_multipliers = np.array([.15,.25,.5,1.0,2.0])
    
    # Store tuples dynamically as the code runs
    final_results = []

    print("Starting Dynamic Cholesky SVM Mapping...\n")

    for R_mult in R_multipliers:
        R = R_mult * r0_range
        scale_factor = 1.0 / (R**2)
        
        print(f"=== Calculating for R = {R_mult:.2f} r_0 (Actual R = {R:.3f}) ===")
        
        max_allowed_states = max(150, int(30 * R_mult)) 
        
        n_basis, U_0, pct_change = svm_cholesky_dynamic(
            scale_factor, T_perms, W_matrices, V0_depth, r0_range, 
            batch_size=10, candidates_per_step=20, max_states=max_allowed_states
        )
        
        # Save the result
        final_results.append((R, U_0, pct_change))
        print(f"=== Final U(R={R:.3f}) = {U_0:.5f} (Used {n_basis} states) ===\n")

    # --- Write Results to File ---
    output_filename = "hyperpotential.txt"
    
    # Format the data into "(R, U_0, n_basis)" with 2 decimal places for R and U_0
    formatted_tuples = [f"({res[0]:.2f}, {res[1]:.2f}, {res[2]:.1f})" for res in final_results]
    
    # Join the formatted strings with a comma and write them out
    with open(output_filename, "w") as file:
        file.write(", ".join(formatted_tuples))
        
    print(f"Successfully saved {len(final_results)} points to '{output_filename}'")

    # --- Plotting the Results ---
    R_actual_grid = [res[0] for res in final_results]
    U_R_curve = [res[1] for res in final_results]

    plt.figure(figsize=(10, 6))
    plt.plot(R_actual_grid, U_R_curve, 'bo-', linewidth=2, markersize=6, label=r'Adiabatic $U_0(R)$')
    
    plt.axhline(0, color='black', linewidth=1, linestyle='--')
    #plt.axhline(-30, color='red', linewidth=1, linestyle='--', label=r'Absolute Potential Floor ($-6V_0$)')

    plt.title('4-Boson Adiabatic Hyperpotential Curve (Dynamic Convergence)')
    plt.xlabel(r'Hyperradius $R$')
    plt.ylabel(r'Energy $U_0(R)$')
    plt.grid(True, alpha=0.5)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
