import numpy as np
import matplotlib.pyplot as plt
from gate_propagation import phase_midpoints

dim = 9
idx = {"00": 0, "01": 1, "10": 2, "11": 3, "0r": 4, "r0": 5, "1r": 6, "r1": 7, "rr": 8}


def H0(phase, B) -> np.ndarray:
    """
    Ideal CZ Hamiltonian in the simplified model:
      H0(t) = (Ω/2) Σ_i ( e^{+iφ(t)} |1_i><r_i| + h.c. ) + B |rr><rr|
    expressed in the 9D truncated basis above.
    """
    # ph = phi(tt)
    Rabi = 1
    e = np.exp(1j * phase)
    H = np.zeros((dim, dim), dtype=complex)

    # Qubit 2 couplings:
    # |01> <-> |0r|
    H[idx["01"], idx["0r"]] += (Rabi / 2) * e
    H[idx["0r"], idx["01"]] += (Rabi / 2) * np.conj(e)
    # |11> <-> |1r|
    H[idx["11"], idx["1r"]] += (Rabi / 2) * e
    H[idx["1r"], idx["11"]] += (Rabi / 2) * np.conj(e)
    # |r1> <-> |rr|
    H[idx["r1"], idx["rr"]] += (Rabi / 2) * e
    H[idx["rr"], idx["r1"]] += (Rabi / 2) * np.conj(e)

    # Qubit 1 couplings:
    # |10> <-> |r0|
    H[idx["10"], idx["r0"]] += (Rabi / 2) * e
    H[idx["r0"], idx["10"]] += (Rabi / 2) * np.conj(e)
    # |11> <-> |r1|
    H[idx["11"], idx["r1"]] += (Rabi / 2) * e
    H[idx["r1"], idx["11"]] += (Rabi / 2) * np.conj(e)
    # |1r> <-> |rr|
    H[idx["1r"], idx["rr"]] += (Rabi / 2) * e
    H[idx["rr"], idx["1r"]] += (Rabi / 2) * np.conj(e)

    # Blockade shift
    H[idx["rr"], idx["rr"]] += B
    return H


def O_nu() -> np.ndarray:
    """
    Frequency noise operator (detuning noise):
      O_ν = -2π Σ_i |r_i><r_i|
    In this truncated basis: singly excited r-states contribute -2π,
    and |rr> contributes -4π.
    """
    O = np.zeros((dim, dim), dtype=complex)
    for k in ["0r", "r0", "1r", "r1"]:
        O[idx[k], idx[k]] += -2 * np.pi
    O[idx["rr"], idx["rr"]] += -4 * np.pi
    return O


def O_I_inst(phase) -> np.ndarray:
    """
    Intensity noise operator (amplitude noise):
      O_I(t) = (Ω/4) Σ_i ( e^{+iφ(t)} |1_i><r_i| + h.c. )
    Same graph as H0 but Ω/4 instead of Ω/2.
    """
    # ph = phi(tt)
    Rabi = 1
    e = np.exp(1j * phase)
    pref = Rabi / 4
    O = np.zeros((dim, dim), dtype=complex)

    # Qubit 2 edges
    O[idx["01"], idx["0r"]] += pref * e
    O[idx["0r"], idx["01"]] += pref * np.conj(e)
    O[idx["11"], idx["1r"]] += pref * e
    O[idx["1r"], idx["11"]] += pref * np.conj(e)
    O[idx["r1"], idx["rr"]] += pref * e
    O[idx["rr"], idx["r1"]] += pref * np.conj(e)

    # Qubit 1 edges
    O[idx["10"], idx["r0"]] += pref * e
    O[idx["r0"], idx["10"]] += pref * np.conj(e)
    O[idx["11"], idx["r1"]] += pref * e
    O[idx["r1"], idx["11"]] += pref * np.conj(e)
    O[idx["1r"], idx["rr"]] += pref * e
    O[idx["rr"], idx["1r"]] += pref * np.conj(e)

    return O


# ---------------------------------------------------------------------------
# Leakage model: each atom in {0, 1, r (gate nP3/2 mj=3/2), p=r' (leak mj=1/2)}.
# 16-D basis, state (a,b) -> 4a+b.  The laser drives |1>->r at Omega/2 AND |1>->r' at
# Omega/(2 sqrt3); r' is detuned by mf (= mj12_split/Omega); blockades B (rr), B31 (r r' / r' r),
# B11 (r' r').
#
# !!! KNOWN LIMITATION -- do NOT use leak=True for the budget as-is. !!!
# The Eq.(G13) kernel sums the noise operator over all intermediate states, so the bare laser
# coupling to r' in O_I_inst_leak is counted at face value instead of being 1/mf-suppressed like
# a virtual off-resonant excursion.  Consequence: the intensity response does NOT return to the
# no-leak value as mf -> inf (it plateaus ~-17% at Omega/2pi=20MHz, d=2.1), which is unphysical.
# A correct far-detuned treatment needs adiabatic elimination of r' (light-shift + its noise
# modulation, an O(1/mf^2) effect), not this explicit inclusion.  Kept for the near-resonant
# study / as the basis for the eliminated version; leak defaults to False everywhere.
dim_leak = 16
_LBL = ["0", "1", "r", "p"]
IL = {_LBL[a] + _LBL[b]: 4 * a + b for a in range(4) for b in range(4)}
_SQ3 = np.sqrt(3.0)


def H0_leak(phase, B, B31, B11, mf) -> np.ndarray:
    """CZ Hamiltonian in the 16-D leakage basis (Rabi == 1, energies in units of Omega)."""
    e = np.exp(1j * phase)
    cr, cp = e / 2.0, e / (2.0 * _SQ3)
    H = np.zeros((dim_leak, dim_leak), dtype=complex)
    for b in range(4):                       # atom 1 driven: |1,b> <-> |r,b>, |r',b>
        i1 = 4 + b
        H[i1, 8 + b] += cr; H[8 + b, i1] += np.conj(cr)
        H[i1, 12 + b] += cp; H[12 + b, i1] += np.conj(cp)
    for a in range(4):                       # atom 2 driven: |a,1> <-> |a,r>, |a,r'>
        i1 = 4 * a + 1
        H[i1, 4 * a + 2] += cr; H[4 * a + 2, i1] += np.conj(cr)
        H[i1, 4 * a + 3] += cp; H[4 * a + 3, i1] += np.conj(cp)
    for a in range(4):                       # diagonals: leak detuning + blockades
        for b in range(4):
            d = (mf if a == 3 else 0.0) + (mf if b == 3 else 0.0)
            if a >= 2 and b >= 2:
                d += B if (a == 2 and b == 2) else (B11 if (a == 3 and b == 3) else B31)
            H[4 * a + b, 4 * a + b] += d
    return H


def O_nu_leak() -> np.ndarray:
    """Frequency-noise operator: -2pi per Rydberg-excited atom (r or r')."""
    O = np.zeros((dim_leak, dim_leak), dtype=complex)
    for a in range(4):
        for b in range(4):
            O[4 * a + b, 4 * a + b] += (-2 * np.pi if a >= 2 else 0.0) + (-2 * np.pi if b >= 2 else 0.0)
    return O


def O_I_inst_leak(phase) -> np.ndarray:
    """Intensity-noise operator: same drive graph as H0_leak but Omega/4 (and Omega/4sqrt3)."""
    e = np.exp(1j * phase)
    cr, cp = e / 4.0, e / (4.0 * _SQ3)
    O = np.zeros((dim_leak, dim_leak), dtype=complex)
    for b in range(4):
        i1 = 4 + b
        O[i1, 8 + b] += cr; O[8 + b, i1] += np.conj(cr)
        O[i1, 12 + b] += cp; O[12 + b, i1] += np.conj(cp)
    for a in range(4):
        i1 = 4 * a + 1
        O[i1, 4 * a + 2] += cr; O[4 * a + 2, i1] += np.conj(cr)
        O[i1, 4 * a + 3] += cp; O[4 * a + 3, i1] += np.conj(cp)
    return O


def step_unitary(H: np.ndarray, dt_: float) -> np.ndarray:
    evals, evecs = np.linalg.eigh(H)  # H is Hermitian
    return (evecs * np.exp(-1j * evals * dt_)) @ evecs.conj().T


def propagate_U(phases, dt, B, leak=False, B31=None, B11=None, mf=0.0) -> np.ndarray:
    """Propagators U(0 -> t_k), using the MIDPOINT phase of each step.

    leak=False uses the no-leak H0 (9-D).  leak=True uses the 16-D leakage Hamiltonian
    H0_leak (with the mj=1/2 branch); B31/B11 default to B and mf is the leak detuning.

    The step used to be evaluated at the end-point phase, phases[k+1], which is only
    first-order accurate and disagreed with linear_response_2photon.propagate_U_2photon, which
    has always used the midpoint. At resolution 200 the two differ by 0.7% in I_I and 0.6% in
    I_f, and the end-point rule is still drifting by 1.2% between 200 and 1600 steps while the
    midpoint rule is converged to 0.02%.
    """
    if leak and B31 is None:
        B31 = B
    if leak and B11 is None:
        B11 = B
    d = dim_leak if leak else dim
    Nt = len(phases)
    U = np.eye(d, dtype=complex)
    Us = np.empty((Nt, d, d), dtype=complex)
    Us[0] = U
    for k, phase_i in enumerate(phase_midpoints(phases)):
        H = H0_leak(phase_i, B, B31, B11, mf) if leak else H0(phase_i, B=B)
        U = step_unitary(H, dt) @ U
        Us[k + 1] = U
    return Us


def build_Oseq(phases, dt, B, is_intensity: bool, leak=False, B31=None, B11=None, mf=0.0) -> np.ndarray:
    """Heisenberg sequence of the noise operator.  leak=True includes the mj=1/2 branch
    (16-D H0_leak + O_nu_leak/O_I_inst_leak); the extra blockades B31/B11 and leak detuning mf
    are passed through to the propagator and Hamiltonian."""
    Nt = len(phases)
    d = dim_leak if leak else dim
    Us = propagate_U(phases=phases, dt=dt, B=B, leak=leak, B31=B31, B11=B11, mf=mf)
    Udag = np.conjugate(np.swapaxes(Us, 1, 2))

    Onu = O_nu_leak() if leak else O_nu()
    Oseq = np.empty((Nt, d, d), dtype=complex)
    for k in range(Nt):
        if is_intensity:
            Oinst = O_I_inst_leak(phases[k]) if leak else O_I_inst(phases[k])
        else:
            Oinst = Onu
        Oseq[k] = Udag[k] @ Oinst @ Us[k]
    return Oseq


def isometry_haar_full(leak=False) -> np.ndarray:
    """Isometry S (dim x 4) embedding logical {|00>,|01>,|10>,|11>} into the full basis.

    leak=False -> 9-D basis (rows 0..3).  leak=True -> 16-D leakage basis.
    """
    if leak:
        S = np.zeros((dim_leak, 4), dtype=complex)
        for col, st in enumerate(["00", "01", "10", "11"]):
            S[IL[st], col] = 1.0
        return S
    S = np.zeros((dim, 4), dtype=complex)
    for i in range(4):
        S[i, i] = 1.0
    return S

def isometry_symmetric() -> np.ndarray:
    """Isometry S (dim x 3) for the symmetric logical subspace."""
    S = np.zeros((dim, 3), dtype=complex)
    S[idx["00"], 0] = 1.0
    S[idx["01"], 1] = 1 / np.sqrt(2)
    S[idx["10"], 1] = 1 / np.sqrt(2)
    S[idx["11"], 2] = 1.0
    return S

def response_kernel_G13(Oseq: np.ndarray, S: np.ndarray, dt: float):
    """
    Builds the Eq.-(G13) kernel K(tau); response_G13 contracts it with cos(omega tau).

    Originally the body of response_G13 I(ω) for ω in omegas using Eq. (G13)
    with an isometry S (dim x D) defining the Haar ensemble subspace.
      P = S S†  (projector), D = Tr(P)

    Discrete form:
      I(ω) ≈ Σ_{j,k} cos(ω (t_j - t_k)) * K(t_j, t_k) * dt^2
    where K is the Eq.(G13) averaged connected correlator.
    """
    Nt_local = Oseq.shape[0]
    # Trapezoidal weights: N nodes span (N-1)*dt, including in both integrals.
    weights = np.ones(Nt_local)
    weights[[0, -1]] = 0.5
    Oseq = Oseq * weights[:, None, None]
    D = S.shape[1]
    Sdag = S.conj().T

    # Sequences needed for correlations
    # X(t)=S† O(t)  (D x dim),  Y(t)=O(t) S (dim x D)
    X = np.einsum("ad,tdk->tak", Sdag, Oseq)  # (Nt, D, dim)
    Y = np.einsum("tdk,kb->tdb", Oseq, S)  # (Nt, dim, D)

    # M(t)=S† O(t) S (D x D)
    M = np.einsum("ad,tdk,kb->tab", Sdag, Oseq, S)  # (Nt, D, D)

    # c(t)=Tr[O(t)P]=Tr[M(t)]
    c = np.trace(M, axis1=1, axis2=2)  # (Nt,)

    # Build lag correlations over k = -(Nt-1)...(Nt-1):
    # A_k = Σ_l Tr[ S†O(l+k) O(l) S ]  = Σ_l Tr[ X(l+k) Y(l) ]
    A_corr = np.zeros(2 * Nt_local - 1, dtype=complex)
    for a in range(D):
        for j in range(dim):
            A_corr += np.correlate(X[:, a, j], np.conj(Y[:, j, a]), mode="full")

    # B_k = Σ_l Tr[ M(l+k) M(l) ]
    B_corr = np.zeros(2 * Nt_local - 1, dtype=complex)
    for a in range(D):
        for b in range(D):
            B_corr += np.correlate(M[:, a, b], np.conj(M[:, b, a]), mode="full")

    # C_k = Σ_l c(l+k) c(l)
    C_corr = np.correlate(c, np.conj(c), mode="full")

    # Eq. (G13) kernel summed over the second time index:
    # Ksum(k) = (1/D) A_k - 1/(D(D+1)) (B_k + C_k)
    Ksum = (1.0 / D) * A_corr - (1.0 / (D * (D + 1.0))) * (B_corr + C_corr)

    # Discrete double integral factor
    K = np.real(Ksum) * (dt * dt)

    lags = np.arange(-(Nt_local - 1), Nt_local)
    tau = lags * dt
    return K, tau


def response_G13(Oseq: np.ndarray, S: np.ndarray, omegas_noise: float, dt: float) -> np.ndarray:
    """I(omega) for a single noise frequency.  I(w) = sum_k K(k) cos(w tau_k)."""
    K, tau = response_kernel_G13(Oseq, S, dt)
    return np.sum(K * np.cos(omegas_noise * tau))


def response_G13_spectrum(Oseq: np.ndarray, S: np.ndarray, omegas, dt: float) -> np.ndarray:
    """I(omega) for many noise frequencies at once.

    The Eq.-(G13) kernel K(tau) does not depend on omega -- only the final cosine sum
    does -- so a frequency sweep can build K once and contract it against every omega,
    instead of rebuilding the O(Nt^2) lag correlations per point. Identical results to
    calling response_G13 in a loop, but fast enough to afford the fine time grid that
    high noise frequencies need (the rectangle rule wants omega*dt << 1).
    """
    K, tau = response_kernel_G13(Oseq, S, dt)
    return np.cos(np.outer(np.asarray(omegas, dtype=float), tau)) @ K


# -----------------------------
# 8) Main: compute universal curves and plot
# -----------------------------
if __name__ == "__main__":
    # Frequency axis: x = ω/Ω = 2π f/Ω (as in Fig. 15)
    x = np.linspace(0.0, 3.0, 501)
    Omega = 7.7*2*np.pi
    omegas = x * Omega

    # Build Heisenberg sequences
    Oseq_nu = build_Oseq(is_intensity=False)
    Oseq_I = build_Oseq(is_intensity=True)

    # Isometries
    S_haar = isometry_haar_full()   # D=4
    S_sym = isometry_symmetric()    # D=3

    # Responses (Appendix G Eq. G13)
    I_nu_haar = response_G13(Oseq_nu, S_haar, omegas)
    I_nu_sym = response_G13(Oseq_nu, S_sym, omegas)
    I_I_haar = response_G13(Oseq_I, S_haar, omegas)
    I_I_sym = response_G13(Oseq_I, S_sym, omegas)

    # Fig. 15(a) convention often shown as Ω^2 Iν/(2π)^2 with "×4π^2"
    nu_plot_haar = (Omega**2) * I_nu_haar / ((2 * np.pi) ** 2)
    nu_plot_sym = (Omega**2) * I_nu_sym / ((2 * np.pi) ** 2)

    # Plot (a): frequency response
    plt.figure(figsize=(6.6, 4.0))
    plt.plot(x, nu_plot_haar, label="Haar")
    plt.plot(x, nu_plot_sym, label="Sym")
    plt.xlim(0, 3.0)
    plt.xlabel(r"Normalized frequency $2\pi f/\Omega$")
    plt.ylabel(r"Frequency response $\Omega^2 I_\nu/(2\pi)^2$  (axis shows $\times 4\pi^2$)")
    plt.title("Universal frequency-noise response (Appendix G)")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()

    # Plot (b): intensity response
    plt.figure(figsize=(6.6, 4.0))
    plt.plot(x, I_I_haar, label="Haar")
    plt.plot(x, I_I_sym, label="Sym")
    plt.xlim(0, 3.0)
    plt.xlabel(r"Normalized frequency $2\pi f/\Omega$")
    plt.ylabel(r"Intensity response $I_I$")
    plt.title("Universal intensity-noise response (Appendix G)")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()