"""
Soliton energy E_s(v) for any 1/(k_F a), using the BdG solver in soliton_bdg.py.

    python scan_coupling.py INV_KFA TAG [--L 60] [--grid v1,v2,...] [--start sol.npz] [--workers N]

Without --start the scan begins from a v=0 grey-soliton guess and continues in v.
With --start it continues from the saved solution nearest the first grid point.
Rows "v/c E_s phase_jump min_qp_energy" go to TAG.dat, solutions to TAG_sol.npz.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # before numpy loads: one thread per worker
import argparse
import time
import warnings
import numpy as np
from multiprocessing import Pool
from soliton_bdg import bulk, Model, SolitonSolver, initial_guess, _init_worker

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inv_kfa", type=float)
    ap.add_argument("tag")
    ap.add_argument("--L", type=float, default=60.0)
    ap.add_argument("--h", type=float, default=0.5)
    ap.add_argument("--n1", type=int, default=32)       # eps_perp nodes below E1
    ap.add_argument("--n2", type=int, default=16)       # eps_perp nodes above E1
    ap.add_argument("--order", type=int, default=6)     # FD stencil P (formal order 2P = 12)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())   # one process per CPU
    a = ap.parse_args()

    b = bulk(a.inv_kfa)
    vpbc = b["vpb"] / b["c"]
    print(f"bulk: mu={b['mu']:.5f} Delta0={b['Delta0']:.5f} c={b['c']:.5f} "
          f"v_pb/c={vpbc:.4f}", flush=True)
    if a.grid:
        VC = np.array([float(s) for s in a.grid.split(",")])
    else:
        VC = np.unique(np.round(np.concatenate([np.arange(0.0, 0.6, 0.05),
                                                np.arange(0.6, vpbc, 0.01)]), 4))
    m = Model(b["mu"], b["Delta0"], L=a.L, h=a.h, n1=a.n1, n2=a.n2, order=a.order)
    hist = []
    if a.start:
        s = np.load(a.start)
        order = np.argsort(np.abs(s["vc"] - VC[0]))[:2]
        order = order[np.argsort(s["vc"][order])]
        if abs(s["vc"][order[-1]] - VC[0]) > abs(s["vc"][order[0]] - VC[0]):
            order = order[::-1]
        hist = [(s["vc"][i] * b["c"], s["D"][i], s["theta"][i]) for i in order]
    sols = {"vc": [], "D": [], "theta": []}
    out = open(a.tag + ".dat", "w")
    out.write("# v/c  E_s/(E_F k_F^2 A)  phase_jump  min_qp_energy\n")
    with Pool(a.workers, initializer=_init_worker, initargs=(m.N, m.h, m.k, m.dcoef)) as pool:
        S = SolitonSolver(m, pool)
        D, th = initial_guess(m, b["Delta0"], 0.0, b["c"], width=2.5)
        for vc in VC:
            v, t0 = vc * b["c"], time.time()
            if len(hist) >= 2:      # continuation: linear extrapolation in v
                (v1, D1, t1), (v2, D2, t2) = hist[-2:]
                x = (v - v2) / (v2 - v1)
                D, th = D2 + x * (D2 - D1), t2 + x * (t2 - t1)
            elif len(hist) == 1:
                D, th = hist[-1][1], hist[-1][2]
            try:
                r = S.solve(v, D, th, maxit=60 if not hist else 8)
            except Exception as e:
                print(f"v/c={vc}: solver failed ({type(e).__name__}), stopping")
                break
            if r["resid"] > 1e-7:
                print(f"v/c={vc}: no self-consistent soliton found, stopping")
                break
            if hist and abs(hist[-1][0] - v) < 1e-12:   # re-solved a saved point
                hist.pop()
            hist.append((v, r["D"], r["theta"]))
            Es, dN, _ = S.soliton_energy(r, v)
            out.write(f"{vc:.4f} {Es:.8f} {abs(r['theta']):.6f} {r['gapmin']:.6f}\n")
            out.flush()
            sols["vc"].append(vc); sols["D"].append(r["D"]); sols["theta"].append(r["theta"])
            np.savez(a.tag + "_sol.npz", **{k: np.array(x) for k, x in sols.items()})
            print(f"v/c={vc:.4f}  E_s={Es:.8f}  dphi={abs(r['theta']):.4f}  "
                  f"gap={r['gapmin']:.5f}  ({time.time() - t0:.0f}s)", flush=True)
    out.close()


if __name__ == "__main__":
    main()
