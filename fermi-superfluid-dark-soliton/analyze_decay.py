"""
Decay point of the dark soliton at 1/(k_F a) = -0.18 from the E_s(v) scans in data/.

    python analyze_decay.py            # prints the analysis, writes decay_values.txt

The output path can be overridden with the environment variable DECAY_VALUES_PATH.

For each scan the first local minimum of E_s(v) (and the bump after it) is located
by a 3-point parabolic fit.  The h = 0.5, 0.4, 0.3 runs (L = 60) are extrapolated to
h -> 0 with X(h) = X0 + b h^p for p = 1, 1.5, 2, and the L = 60 -> 100 shift measured
at h = 0.5 is added.  Value = midpoint of the three fits, error = half their spread.
Output line: 1/(k_F a), v_s^d/c, E_s/(E_F k_F^2), |dphi|  (2, 4, 2 decimals).
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DECAY_VALUES_PATH", "decay_values.txt")
INV_KFA = -0.18
H_RUNS = {0.5: ["m018_coarse", "m018_fine"], 0.4: ["c018_L60_h4"], 0.3: ["c018_L60_h3"]}
L60, L100 = ["m018_coarse", "m018_fine"], ["m018_L100"]
POWERS = (1.0, 1.5, 2.0)


def load(tags):
    """Merge scans (rows v/c, E_s, dphi, gap), later files win on duplicate v."""
    rows = {}
    for t in tags:
        for r in np.loadtxt(os.path.join(HERE, "data", f"{t}.dat")):
            rows[round(r[0], 4)] = r
    return np.array([rows[k] for k in sorted(rows)])


def vertex(x, y, i):
    a = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    xm = -a[1] / (2 * a[0])
    return xm, np.polyval(a, xm)


def decay_point(tags):
    """(v_min/c, E_min, dphi at v_min, dip depth) from the first local minimum."""
    v, E, p = load(tags)[:, :3].T
    i = next(j for j in range(1, len(v) - 1) if E[j] < E[j - 1] and E[j] < E[j + 1])
    k = next(j for j in range(i + 1, len(v) - 1) if E[j] > E[j - 1] and E[j] > E[j + 1])
    vm, Em = vertex(v, E, i)
    dphi = np.polyval(np.polyfit(v[i - 1:i + 2], p[i - 1:i + 2], 2), vm)
    return np.array([vm, Em, dphi, vertex(v, E, k)[1] - Em])


def main():
    names = ["v_s^d/c", "E_s", "|dphi|", "depth"]
    H = np.array(sorted(H_RUNS, reverse=True))
    X = np.array([decay_point(H_RUNS[h]) for h in H])
    dL = decay_point(L100) - decay_point(L60)
    print("h      v_min/c   E_min       dphi     depth")
    for h, x in zip(H, X):
        print(f"{h:<5}  {x[0]:.4f}    {x[1]:.7f}   {x[2]:.4f}   {x[3]:.2e}")
    print(f"L60->L100 shift: {dL[0]:+.4f}  {dL[1]:+.7f}  {dL[2]:+.4f}  {dL[3]:+.2e}")

    X0 = []
    for p in POWERS:
        A = np.vstack([np.ones_like(H), H ** p]).T
        X0.append(np.linalg.lstsq(A, X, rcond=None)[0][0] + dL)
    X0 = np.array(X0)
    mid, err = 0.5 * (X0.max(0) + X0.min(0)), 0.5 * (X0.max(0) - X0.min(0))
    print("\nh -> 0, L = 100   " + "   ".join(f"p={p}" for p in POWERS) + "   value +- error")
    for j, n in enumerate(names):
        print(f"{n:8s} " + "  ".join(f"{x:.6g}" for x in X0[:, j]) + f"   {mid[j]:.6g} +- {err[j]:.2g}")

    line = f"{INV_KFA}, {mid[0]:.2f}, {mid[1]:.4f}, {mid[2]:.2f}"
    with open(OUT, "w") as f:
        f.write(line + "\n")
    print(f"\n{OUT}:", line)


if __name__ == "__main__":
    main()
