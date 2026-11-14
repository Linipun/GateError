"""Shared propagation and fixed-calibration fidelity for the single-photon budget."""
import numpy as np
from scipy.linalg import expm


def phase_midpoints(phases):
    """Phase samples are grid nodes; N nodes specify N-1 intervals."""
    phases = np.asarray(phases, dtype=float)
    if phases.ndim != 1 or len(phases) < 2:
        raise ValueError("At least two phase-grid nodes are required")
    return 0.5 * (phases[:-1] + phases[1:])


def propagate_phase_modulated(H_zero, excitations, phases, dt):
    """Return U|0> for H(phi)=D(phi) H(0) D(phi)^dagger.

    D=diag(exp(-i*n_r*phi)). Each interval is an exact matrix exponential
    of the same midpoint Hamiltonian used by the response calculation.
    A batch of static Hermitian Hamiltonians reuses one eigendecomposition
    per sample; scalar non-Hermitian Hamiltonians retain their decay terms.
    """
    H_zero = np.asarray(H_zero, dtype=complex)
    if H_zero.ndim == 2:
        step = expm(-1j * H_zero * dt)
    elif H_zero.ndim == 3:
        if not np.allclose(H_zero, H_zero.swapaxes(-1, -2).conj(), atol=1e-14):
            raise ValueError("Batched propagation requires Hermitian Hamiltonians")
        energies, vectors = np.linalg.eigh(H_zero)
        step = (vectors * np.exp(-1j * energies * dt)[..., None, :]) @ vectors.swapaxes(-1, -2).conj()
    else:
        raise ValueError("Expected a matrix or a batch of matrices")
    state = np.zeros(H_zero.shape[:-1], dtype=complex)
    state[..., 0] = 1
    counts = np.asarray(excitations)
    for phi in phase_midpoints(phases):
        D = np.exp(-1j * counts * phi)
        state = D * np.einsum("...ij,...j->...i", step, D.conj() * state)
    return state


def fidelity_from_returns(a01, a10, a11, phase_corrections=None, metric="bell"):
    """Fidelity of the diagonal computational block, without postselection.

    phase_corrections=None calibrates a single NOMINAL trajectory. Noisy
    samples must use the saved nominal pair of unit-modulus corrections.
    Haar fidelity includes computational survival as well as the trace.
    """
    if phase_corrections is None:
        if np.ndim(a01) or np.ndim(a10):
            raise ValueError("Batched/noisy fidelities require nominal phase corrections")
        if min(abs(a01), abs(a10)) < 1e-14:
            raise ValueError("Cannot calibrate a phase from zero return amplitude")
        corrections = (a01 / abs(a01), a10 / abs(a10))
    else:
        corrections = np.asarray(phase_corrections, dtype=complex)
        if corrections.ndim == 0:
            corrections = np.repeat(corrections, 2)
        if corrections.shape != (2,) or not np.allclose(abs(corrections), 1, atol=1e-12):
            raise ValueError("Expected two fixed unit-modulus phase corrections")
    c01, c10 = a01 / corrections[0], a10 / corrections[1]
    c11 = -a11 / (corrections[0] * corrections[1])
    trace2 = abs(1 + c01 + c10 + c11)**2
    if metric == "bell":
        fidelity = trace2 / 16
    elif metric == "haar":
        fidelity = (1 + abs(c01)**2 + abs(c10)**2 + abs(c11)**2 + trace2) / 20
    else:
        raise ValueError("metric must be 'bell' or 'haar'")
    return fidelity, tuple(corrections)


def centered_quadratic_stark_shift(field_fluctuation, bias_V_per_m, rms_V_per_cm,
                                   alpha_MHz_per_Vcm2):
    """Return the mean-compensated Rydberg shift in rad/us for one field component.

    The zero-mean field fluctuation and its rms are both in V/cm.
    """
    fluctuation = np.asarray(field_fluctuation)
    bias_V_per_cm = bias_V_per_m / 100
    return -np.pi * alpha_MHz_per_Vcm2 * (
        2 * bias_V_per_cm * fluctuation + fluctuation**2 - rms_V_per_cm**2
    )


def static_noise_fidelities(Omega, blockade, detuning, omega1_scale, omega2_scale,
                            phases, dt, phase_corrections, metric="haar", *, detuning2=None):
    """Propagate finite-blockade samples with static Rabi and Rydberg-energy shifts.

    Frequencies are rad/us. The detuning arguments are additive shifts of the
    excited-state energies (the negative of laser detuning). When detuning2
    is omitted, both atoms see the same shift.
    """
    if detuning2 is None:
        detuning2 = detuning
    samples = np.broadcast_arrays(blockade, detuning, detuning2, omega1_scale, omega2_scale)
    B, delta1, delta2, s1, s2 = [x.reshape(-1) for x in samples]
    N = len(B)
    H01 = np.zeros((N, 2, 2), complex)
    H10 = H01.copy()
    for H, scale, delta in [(H01, s1, delta1), (H10, s2, delta2)]:
        H[:, 0, 1] = H[:, 1, 0] = scale / 2
        H[:, 1, 1] = delta / Omega
    H11 = np.zeros((N, 4, 4), complex)
    for a, b, scale in [(0, 1, s1), (0, 2, s2), (1, 3, s2), (2, 3, s1)]:
        H11[:, a, b] = H11[:, b, a] = scale / 2
    H11[:, 1, 1] = delta1 / Omega
    H11[:, 2, 2] = delta2 / Omega
    H11[:, 3, 3] = (delta1 + delta2 + B) / Omega
    a01 = propagate_phase_modulated(H01, [0, 1], phases, dt)[:, 0]
    a10 = propagate_phase_modulated(H10, [0, 1], phases, dt)[:, 0]
    a11 = propagate_phase_modulated(H11, [0, 1, 1, 2], phases, dt)[:, 0]
    return fidelity_from_returns(a01, a10, a11, phase_corrections, metric)[0]
