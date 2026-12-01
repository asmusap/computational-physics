"""
Travelling dark soliton in a homogeneous 3D superfluid Fermi gas (BdG mean field),
following Scott et al., arXiv:1109.6444, Fig. 3(a) [and Liao & Brand, PRA 83, 041604].

The gas is uniform in y,z; the soliton moves along x with velocity v.  For each
transverse momentum (eps_perp = k_perp^2) we solve a 1D BdG problem, and integrate
over eps_perp with weight 1/(4 pi).

Units: hbar = 1, m = 1/2 (so eps_k = k^2), k_F = 1  ->  E_F = 1, v_F = 2.
Output energy: soliton energy per unit transverse area in units of E_F k_F^2.

Method
------
* Work in the soliton frame (Galilean boost Q = m v / hbar = v/2): no Doppler term,
  chemical potential mu~ = mu + Q^2, and the fluid at infinity flows with -v.
* Fourier-grid (DVR) discretisation of x on a periodic box of length L with a twist:
  Delta_lab(x) = D(x) exp(i theta x / L), D periodic.  theta (the phase jump across
  the soliton) is an unknown fixed by demanding zero superflow far from the soliton
  in the lab frame.
* PT symmetry D(-x) = -D*(x) fixes the global phase and the soliton position.
* Kinetic energy: central finite-difference dispersion with P = 6 neighbours per side
  (13-point stencil, formal order 2P = 12 in h); `order` below means P.
* Coupling g is tuned so the uniform state of the *same* discrete model has the
  exact mean-field Delta_0 at the exact mean-field mu.  This matches mu and Delta_0
  only: the finite cutoff Lambda = (pi/h)^2 still lowers the density, by about
  0.069 h relative (-3.5% at h = 0.5), which is removed by the h -> 0 extrapolation.
* Self-consistency by Anderson (Pulay) mixing.
* Soliton energy  E_s = Omega_lab(soliton) - Omega_lab(uniform), at fixed mu.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve, minimize_scalar, newton_krylov


# ----------------------------------------------------------------------------
# Bulk mean-field theory (infinite cutoff)
# ----------------------------------------------------------------------------
def _kint(f, mu):
    """int_0^inf f(k) dk, split at the Fermi surface for accuracy."""
    kf = np.sqrt(max(mu, 0.0))
    pts = [0.0, max(kf, 1e-3), kf + 2.0, kf + 20.0]
    s = sum(quad(f, a, b, limit=200, epsabs=1e-14, epsrel=1e-12)[0]
            for a, b in zip(pts[:-1], pts[1:]))
    # tail k > kf+20 with change of variable k = 1/t
    s += quad(lambda t: f(1.0 / t) / t**2, 0.0, 1.0 / pts[-1],
              limit=200, epsabs=1e-14, epsrel=1e-12)[0]
    return s


def bulk_equations(p, inv_kfa, kF=1.0):
    mu, D = p
    E = lambda k: np.sqrt((k * k - mu) ** 2 + D * D)
    gap = _kint(lambda k: k * k * (1 / (2 * E(k)) - 1 / (2 * k * k)), mu) / (2 * np.pi**2)
    num = _kint(lambda k: k * k * (1 - (k * k - mu) / E(k)), mu) / (2 * np.pi**2)
    # regularised gap equation: -m/(4 pi hbar^2 a) = sum_k [1/2E - 1/2eps], m = 1/2
    return [gap + inv_kfa * kF / (8 * np.pi), num - kF**3 / (3 * np.pi**2)]


def bulk(inv_kfa):
    mu, D = fsolve(bulk_equations, [0.7, 0.6], args=(inv_kfa,), xtol=1e-13)
    # sound speed c^2 = (n/m) dmu/dn at fixed a, with dn/dmu along the gap equation
    xi = lambda k: k * k - mu
    E = lambda k: np.sqrt(xi(k) ** 2 + D * D)
    n_mu = _kint(lambda k: k * k * D * D / E(k) ** 3, mu)
    n_D = _kint(lambda k: k * k * xi(k) * D / E(k) ** 3, mu)
    G_mu = _kint(lambda k: k * k * xi(k) / (2 * E(k) ** 3), mu)
    G_D = _kint(lambda k: -k * k * D / (2 * E(k) ** 3), mu)
    dndmu = (n_mu - n_D * G_mu / G_D) / (2 * np.pi**2)
    n = 1 / (3 * np.pi**2)
    c = np.sqrt(2 * n / dndmu)
    vpb = minimize_scalar(lambda k: np.sqrt((k * k - mu) ** 2 + D * D) / k,
                          bounds=(0.05, 3), method="bounded",
                          options={"xatol": 1e-12}).fun
    return dict(mu=mu, Delta0=D, c=c, vpb=vpb, n=n)


# ----------------------------------------------------------------------------
# Discrete model
# ----------------------------------------------------------------------------
def fd_coefficients(P):
    """Weights of the (2P+1)-point central finite-difference second derivative (formal order 2P)."""
    from math import factorial
    return np.array([2 * (-1) ** (p + 1) * factorial(P) ** 2
                     / (p * p * factorial(P - p) * factorial(P + p)) for p in range(1, P + 1)])


def dispersion(k, h, dcoef):
    """Smooth, 2pi/h-periodic approximation to k^2 (high-order finite differences).
    Being analytic, lattice sums over twisted k-grids converge exponentially in L,
    unlike the folded k^2 of a plain Fourier grid, whose kink at the zone edge gives
    O(2pi/L) errors that depend on the twist."""
    return sum(d * 2 * (1 - np.cos(p * k * h)) for p, d in enumerate(dcoef, 1)) / h**2


class Model:
    def __init__(self, mu, Delta0, L=80.0, h=0.5, Lam=None, n1=32, n2=16, E1=None, order=6):
        N = int(round(L / h))
        N += N % 2
        self.N, self.h, self.L = N, h, N * h
        self.K = np.pi / h
        self.x = (np.arange(N) - N / 2 + 0.5) * h          # symmetric, no point at 0
        self.k = 2 * np.pi * np.fft.fftfreq(N, d=h)          # FFT-ordered momenta
        self.mu, self.Delta0 = mu, Delta0
        self.dcoef = fd_coefficients(order)                  # order = P: formal order 2P
        self.Lam = self.K**2 if Lam is None else Lam
        E1 = mu + 4.0 if E1 is None else E1
        # eps_perp quadrature: Gauss-Legendre on [0,E1] and on [E1,Lam] in sqrt variable
        t, w = np.polynomial.legendre.leggauss(n1)
        e_a = 0.5 * E1 * (t + 1)
        w_a = 0.5 * E1 * w
        s0, s1 = np.sqrt(E1), np.sqrt(self.Lam)
        t, w = np.polynomial.legendre.leggauss(n2)
        s = 0.5 * (s1 - s0) * t + 0.5 * (s1 + s0)
        e_b = s * s
        w_b = 0.5 * (s1 - s0) * w * 2 * s
        self.eperp = np.concatenate([e_a, e_b])
        self.wperp = np.concatenate([w_a, w_b]) / (4 * np.pi)   # d^2k/(2pi)^2
        # tune g: uniform Delta0 at Q=0 is self-consistent in this discrete model
        self.g = 1.0
        S = self._uniform(Delta0, 0.0)["F"] / Delta0
        self.g = -1.0 / S

    def disp(self, k):
        return dispersion(k, self.h, self.dcoef)

    # ---------------- uniform, lab-static state (analytic 2x2 blocks) ----------
    def _uniform(self, Dr, Q):
        mut = self.mu + Q * Q
        a0 = self.disp(self.k - Q)
        b0 = self.disp(self.k + Q)
        F = nsum = esum = 0.0
        for ep, w in zip(self.eperp, self.wperp):
            a = a0 + ep - mut
            b = b0 + ep - mut
            m = 0.5 * (a + b)
            R = np.sqrt(m * m + Dr * Dr)
            d = 0.5 * (a - b)
            lp, lm = d + R, d - R
            v2p = 0.5 * (1 - m / R)     # |v|^2 of + state
            v2m = 0.5 * (1 + m / R)     # |v|^2 of - state
            uvp = Dr / (2 * R)
            pp, pm = lp > 0, lm > 0
            F += w * (np.sum(uvp[pp]) - np.sum(uvp[pm])) / self.L
            nsum += w * 2 * (np.sum(v2p[pp]) + np.sum(v2m[pm])) / self.L
            esum += w * 2 * (np.sum((lp * v2p)[pp]) + np.sum((lm * v2m)[pm]))
        Kt = -self.L * Dr * Dr / self.g - esum      # soliton-frame grand potential at mu~
        return dict(F=F, n=nsum, Kt=Kt)

    def uniform_reference(self, v):
        Q = v / 2
        Dr = brentq(lambda D: D + self.g * self._uniform(D, Q)["F"],
                    0.5 * self.Delta0, 1.5 * self.Delta0, xtol=1e-14)
        r = self._uniform(Dr, Q)
        r["Delta"] = Dr
        return r


# ----------------------------------------------------------------------------
# One eps_perp channel (run in worker processes)
# ----------------------------------------------------------------------------
_G = {}


def _init_worker(N, h, k, dcoef):
    _G.update(N=N, h=h, k=k, dcoef=dcoef)


def _circulant(f):
    """Real-space matrix of the operator diagonal in k with values f (FFT order)."""
    N = len(f)
    t = np.fft.ifft(f)                      # t_m = (1/N) sum_n f_n e^{i k_n m h}
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    return t[idx]


def channel(args):
    ep, w, D, s, mut = args
    N, h, k, dc = _G["N"], _G["h"], _G["k"], _G["dcoef"]
    H = np.zeros((2 * N, 2 * N), complex)
    H[:N, :N] = _circulant(dispersion(k + s, h, dc))
    H[N:, N:] = -_circulant(dispersion(k - s, h, dc))
    idx = np.arange(N)
    H[idx, idx] += ep - mut
    H[N + idx, N + idx] -= ep - mut
    H[idx, N + idx] = D
    H[N + idx, idx] = np.conj(D)
    lam, V = np.linalg.eigh(H)
    pos = lam > 0
    lam, V = lam[pos], V[:, pos]
    U, W = V[:N], V[N:]
    F = w * np.sum(U * np.conj(W), axis=1) / h
    n = w * 2 * np.sum(np.abs(W) ** 2, axis=1) / h
    vv = np.sum(np.abs(W) ** 2, axis=0)
    esum = w * 2 * np.sum(lam * vv)
    return F, n, esum, lam.min()


# ----------------------------------------------------------------------------
# Soliton solver
# ----------------------------------------------------------------------------
class SolitonSolver:
    def __init__(self, model, pool):
        self.m, self.pool = model, pool

    def evaluate(self, D, theta, v):
        m = self.m
        Q = v / 2
        Theta = theta - 2 * Q * m.L               # soliton-frame twist
        s = Theta / (2 * m.L)
        mut = m.mu + Q * Q
        jobs = [(ep, w, D, s, mut) for ep, w in zip(m.eperp, m.wperp)]
        res = self.pool.map(channel, jobs)
        F = sum(r[0] for r in res)
        n = sum(r[1] for r in res)
        esum = sum(r[2] for r in res)
        gapmin = min(r[3] for r in res)
        Dnew = -m.g * F
        # lab superfluid velocity far from the soliton, from the phase gradient of
        # Delta_lab = D exp(i theta x/L) at the box edge (v_s = hbar phi'/2m = phi')
        Dp = np.fft.ifft(1j * m.k * np.fft.fft(D))
        dphi = np.imag(np.conj(D) * Dp) / np.abs(D) ** 2
        vs_far = 0.5 * (dphi[0] + dphi[-1]) + theta / m.L
        Kt = -m.h * np.sum(np.abs(D) ** 2) / m.g - esum   # soliton-frame grand potential
        return dict(Dnew=Dnew, n=n, Kt=Kt, vs_far=vs_far, gapmin=gapmin)

    def soliton_energy(self, r, v):
        """E_s = Omega_lab(soliton) - Omega_lab(uniform) = dK~ + v P, with the physical
        momentum P = m v int (n - n_inf) dx  (from j_lab = v (n - n_inf)), m = 1/2."""
        ref = self.m.uniform_reference(v)
        dN = self.m.h * np.sum(r["n"] - ref["n"])
        return r["Kt"] - ref["Kt"] + 0.5 * v * v * dN, dN, ref

    @staticmethod
    def symmetrize(D):
        return 0.5 * (D - np.conj(D[::-1]))

    def solve(self, v, D0, theta0, tol=1e-9, tol_anderson=1e-5, maxit=60,
              beta=0.4, hist=10, verbose=False):
        """Anderson mixing to get close, then Newton-Krylov.  (Plain mixing alone
        stalls on the slowly relaxing long-wavelength phase / background-flow mode.)"""
        m = self.m
        N = m.N
        pack = lambda D, th: np.concatenate([D.real, D.imag, [th]])
        unpack = lambda X: (self.symmetrize(X[:N] + 1j * X[N:2 * N]), X[-1])
        self.nevals = 0

        def residual(X):
            D, th = unpack(X)
            r = self.evaluate(D, th, v)
            self.nevals += 1
            Dn = self.symmetrize(r["Dnew"])
            return pack(Dn, th - m.L * r["vs_far"]) - pack(D, th), r

        X = pack(self.symmetrize(D0), theta0)
        Xs, Rs = [], []
        for it in range(maxit):
            R, r = residual(X)
            R[-1] *= 0.5                                 # damp the theta update a bit
            err = np.max(np.abs(R))
            if verbose:
                print(f"  anderson {it:3d}  |R|={err:.2e}  theta={X[-1]:+.6f}  "
                      f"Kt={r['Kt']:.8f}", flush=True)
            if err < tol_anderson:
                break
            Xs.append(X.copy()); Rs.append(R.copy())
            Xs, Rs = Xs[-hist:], Rs[-hist:]
            if len(Xs) > 1:
                dR = np.array([Rs[i + 1] - Rs[i] for i in range(len(Rs) - 1)]).T
                dX = np.array([Xs[i + 1] - Xs[i] for i in range(len(Xs) - 1)]).T
                gam = np.linalg.lstsq(dR, R, rcond=None)[0]
                X = X + beta * R - (dX + beta * dR) @ gam
            else:
                X = X + beta * R

        def fk(X):
            R, _ = residual(X)
            R[-1] *= 0.02
            return R

        X = newton_krylov(fk, X, f_tol=tol, method="lgmres", verbose=verbose, maxiter=30)
        D, th = unpack(X)
        r = self.evaluate(D, th, v)
        r.update(D=D, theta=th, iters=self.nevals,
                 resid=np.max(np.abs(self.symmetrize(r["Dnew"]) - D)))
        return r


def initial_guess(model, Delta0, v, c, width=2.0):
    """Grey-soliton (GP-like) profile in the PT gauge."""
    al = np.arcsin(min(v / c, 0.99))
    theta = 2 * al - np.pi
    x = model.x
    Dlab = Delta0 * (1j * np.sin(al) + np.cos(al) * np.tanh(np.cos(al) * x / width))
    return Dlab * np.exp(-1j * theta * x / model.L), theta
