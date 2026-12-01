import matplotlib.pyplot as plt
from scipy.stats import linregress

t_arr = np.array(times)
S_tot_arr = np.array(S_total_list)
S_sp_arr = np.array(S_spin_list)

fit_mask = t_arr > 3.00
t_fit = t_arr[fit_mask]
S_tot_fit = S_tot_arr[fit_mask]
S_sp_fit = S_sp_arr[fit_mask]

ln_t = np.log(t_fit)

res_tot = linregress(ln_t, S_tot_fit)
m_A = res_tot.slope
int_tot = res_tot.intercept

res_sp = linregress(ln_t, S_sp_fit)
m_spin = res_sp.slope
int_sp = res_sp.intercept

print(f"Calculated Slope m_A:    {m_A:.2f}")
print(f"Calculated Slope m_spin: {m_spin:.2f}")

plt.figure(figsize=(9, 6))

plt.semilogx(t_arr, S_tot_arr, 'ko-', label='Total $S_A$', markersize=5, alpha=0.6)
plt.semilogx(t_arr, S_sp_arr, 'rs-', label='Spin $S_{spin}$', markersize=5, alpha=0.6)

t_line = np.linspace(min(t_fit), max(t_fit), 100)
ln_t_line = np.log(t_line)

plt.semilogx(t_line, m_A * ln_t_line + int_tot, 'k--', linewidth=2.5, 
             label=f'Fit Total: {m_A:.2f} $\\ln(t)$')
plt.semilogx(t_line, m_spin * ln_t_line + int_sp, 'r--', linewidth=2.5, 
             label=f'Fit Spin: {m_spin:.2f} $\\ln(t)$')

plt.xlabel('Time $t$ (log scale)', fontsize=12)
plt.ylabel('Entropy', fontsize=12)
plt.title('Logarithmic Growth: $S_A$ vs $S_{spin}$ ($t > 3.00$)', fontsize=14)
plt.grid(True, which="both", linestyle='--', alpha=0.5)
plt.legend(fontsize=11)
plt.tight_layout()

plt.show()
