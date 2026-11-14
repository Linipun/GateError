import numpy as np
import matplotlib.pyplot as plt
from arc import *
import pickle
import scipy.optimize as opt
import scipy
import os
import json
from datetime import datetime
from pathlib import Path
from gate_propagation import propagate_phase_modulated, fidelity_from_returns, phase_midpoints


h = 6.626e-34
e = 1.602e-19
a0 = 5.291e-11
hbar = h/2/np.pi
EH = 4.359744e-18
c = 299792458
kb = 1.380649e-23
me = 9.1093837e-31
epi0 = 8.854e-12
bohr_r = 5.291e-11


with open(Path(__file__).resolve().parent / 'blockades_symmetric_p.pkl', 'rb') as file:
    # Load the object from the file
    blockade_dict = pickle.load(file)


def find_blockade_Mrad(atom_name, n, d):
    blockades = blockade_dict[atom_name][str(n)]
    b_r = [l[0] for l in blockades]
    b_values = [l[1] for l in blockades]
    b = np.interp(d, b_r, b_values)
    return b * 1e3 * 2 * np.pi

def gv(f):
    "Linear response for TO gate and frequency noise"
    a = 2.910
    b = -0.02715
    c = 0.5874
    d = 3.022
    e = 1.179
    g = 0.5337
    return a*np.exp(-((f-b)/c)**2)+d*np.exp(-((f-e)/g)**2)

def gi(f):
    "Linear response for TO gate and Intensity noise"
    a = 1.187
    b = 6.423
    c = 0.7670
    d = 0.07678
    e = 5.528
    g =0.2381
    return a*(1+d*np.tanh(e*(f-g)))/(1+np.exp(b*(f-c)))

class Hamiltonians:
    """
    Provides Hamiltonian constructors given pulse parameters.
    """

    def __init__(self,
                 Omega_Rabi1,
                 blockade_inf: bool,
                 blockade,
                 r_lifetime,
                 r_lifetime2,
                 Delta1,
                 Stark1,
                 Stark2,
                 pulse_time,
                 resolution,
                 mj12_split=None,
                 fidelity_metric="bell",
                 blockade_31=None,
                 blockade_11=None,
                 leak_scale=1.0,
                 ):
        # raw parameters
        self.Omega_Rabi1 = Omega_Rabi1
        self.fidelity_metric = fidelity_metric
        self.blockade_inf = blockade_inf
        self.blockade = blockade
        # mj-pair-specific pair interactions for the 9-level leakage model. `blockade` is the
        # gate-gate (mj 3/2, 3/2) value; these two cover the mixed/leak pairs. Both default to
        # `blockade` (the mj pairs differ by only ~6%), so existing callers are unchanged; pass
        # the real values from blockade_asymmetric.py (m1/m2 = the two mj) for the exact model.
        #   blockade_31 = (mj 3/2, 1/2) pair -> |gate,leak> states 4,5
        #   blockade_11 = (mj 1/2, 1/2) pair -> |leak,leak>  state 8
        self.blockade_31 = blockade if blockade_31 is None else blockade_31
        self.blockade_11 = blockade if blockade_11 is None else blockade_11
        # Multiplier on the mj=1/2 leak drive (Omega/sqrt(3)). 1.0 = the full leak coupling;
        # 0.0 decouples the leak states so a LeakageHamiltonians reduces EXACTLY to the 4-level
        # Hamiltonians in the populated subspace (the gate-model="noleak" switch).
        self.leak_scale = leak_scale
        self.r_lifetime = r_lifetime
        self.Delta1 = Delta1
        self.resolution = resolution
        self.Stark1 = Stark1
        self.Stark2 = Stark2
        self.r_lifetime2 = r_lifetime2

        self.pulse_time = pulse_time
        self.resolution = resolution

        # fixed initial state
        self.initial_psi01 = np.array([1, 0], dtype=complex)
        self.init_parameters()
        self.mj12_split = mj12_split
        self.phase = np.zeros(resolution)

    # Dynamic initial parameters
    def init_parameters(self):
        """Re-derive normalized / derived parameters"""
        assert self.blockade_inf in (0, 1), "blockade_inf must be 0 (finite blockade) or 1 (infinite blockade)"
        self.normalized_blockade = self.blockade / self.Omega_Rabi1

        if self.blockade_inf == 1:
            self.initial_psi11 = self.initial_psi01.copy()
        else:
            self.initial_psi11 = np.array([1, 0, 0, 0], dtype=complex)

        self.decay_rate = (1 / self.r_lifetime) / self.Omega_Rabi1
        self.decay_rate2 = (1 / self.r_lifetime2) / self.Omega_Rabi1

    def H11(self, phase_i, omega1_scale: float = 1.0, omega2_scale: float = 1.0):
        """Two-atom Hamiltonian at a given phase (Hermitian)."""
        Omega1 = omega1_scale * np.exp(1j * phase_i) / 2
        Omega2 = omega2_scale * np.exp(1j * phase_i) / 2
        Delta1 = self.Delta1 / self.Omega_Rabi1
        Stark1 = self.Stark1 / self.Omega_Rabi1
        Stark2 = self.Stark2 / self.Omega_Rabi1
        if self.blockade_inf == 1:
            H = np.array([
                [0, Omega1 * np.sqrt(2)],
                [np.conj(Omega1) * np.sqrt(2), Delta1],
            ], complex)
            decay_matrix = np.diag([0, -1j * self.decay_rate / 2])
        else:
            B = self.normalized_blockade
            H = np.array([
                [0, Omega1, Omega2, 0],
                [np.conj(Omega1), Delta1 + Stark1, 0, Omega2],
                [np.conj(Omega2), 0, Delta1 + Stark2, Omega1],
                [0, np.conj(Omega2), np.conj(Omega1), 2 * Delta1 + Stark1 + Stark2 + B],

            ], complex)
            decay_matrix = np.diag([0, self.decay_rate, self.decay_rate2, self.decay_rate + self.decay_rate2])
            H += (-1j * decay_matrix / 2)
        return H

    def H01(self, phase_i, omega_scale: float = 1.0, decay_rate=None):
        """Single-atom Hamiltonian at a given phase (Hermitian apart from -i*gamma/2).

        decay_rate defaults to atom 1's; pass self.decay_rate2 for the atom-2 term, otherwise
        an asymmetric pair (r_lifetime != r_lifetime2) silently gets atom 1's lifetime twice.
        """
        Omega1 = omega_scale * np.exp(1j * phase_i) / 2
        Delta1 = self.Delta1 / self.Omega_Rabi1
        g = self.decay_rate if decay_rate is None else decay_rate

        H = np.array([
            [0, Omega1],
            [np.conj(Omega1), Delta1],
        ], complex)
        decay_matrix = np.diag([0, -1j * g / 2])
        H += decay_matrix
        return H


    @staticmethod
    def bell_state_fidelity(psi10, psi01, psi11):
        return (1 / 16) * np.abs(1 + psi01[0] + psi10[0] - psi11[0]) ** 2  # bell state fidelity


    def asym_return_fidel(self, phases=None, dt=None, omega1_scale=1, omega2_scale=1,
                          phase_corrections=None):
        """Calibrate nominal phases, or evaluate with fixed supplied corrections."""
        n01 = [0, 1] if len(self.initial_psi01) == 2 else [0, 1, 1]
        if len(self.initial_psi11) == 2:
            n11 = [0, 1]
        elif len(self.initial_psi11) == 4:
            n11 = [0, 1, 1, 2]
        else:
            n11 = [0, 1, 1, 2, 2, 2, 1, 1, 2]
        psi01 = propagate_phase_modulated(self.H01(0, omega_scale=omega1_scale), n01, phases, dt)
        psi10 = propagate_phase_modulated(self.H01(0, omega_scale=omega2_scale,
                                                   decay_rate=self.decay_rate2), n01, phases, dt)
        psi11 = propagate_phase_modulated(self.H11(0, omega1_scale, omega2_scale), n11, phases, dt)
        return fidelity_from_returns(psi01[0], psi10[0], psi11[0],
                                     phase_corrections, self.fidelity_metric)

    def return_fidel(self, phases=None, dt=None, omega_scale=1, phase_corrections=None):
        fidelity, corrections = self.asym_return_fidel(
            phases, dt, omega_scale, omega_scale, phase_corrections)
        return fidelity, corrections[0]

class LeakageHamiltonians(Hamiltonians):
    """
    Provides Hamiltonian constructors given pulse parameters.
    """

    # Dynamic initial parameters
    def init_parameters(self):
        """Re-derive normalized / derived parameters"""
        assert self.blockade_inf in (0, 1), "blockade_inf must be 0 (finite blockade) or 1 (infinite blockade)"
        self.normalized_blockade = self.blockade / self.Omega_Rabi1
        self.normalized_blockade_31 = self.blockade_31 / self.Omega_Rabi1   # (3/2,1/2) pair
        self.normalized_blockade_11 = self.blockade_11 / self.Omega_Rabi1   # (1/2,1/2) pair
        self.initial_psi01 = np.array([1, 0,0], dtype=complex)
        if self.blockade_inf == 1:
            self.initial_psi11 = np.array([1, 0,0,0], dtype=complex)
        else:
            self.initial_psi11 = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=complex)
        self.decay_rate = (1 / self.r_lifetime) / self.Omega_Rabi1
        self.decay_rate2 = (1 / self.r_lifetime2) / self.Omega_Rabi1

    def leak_population(self, phases=None, dt=None):
        """End-of-gate population left in the mj=1/2 leak (r') states, averaged over the four
        computational basis inputs {00,01,10,11} (|00> contributes 0).

        This is >= 0 by construction, so it is a well-defined leakage error even in the
        strong-mixing regime where the baseline-subtracted definition (infid_base9 -
        infid_4level) goes negative because the 9-level-optimized pulse makes the 4-level
        baseline worse.  Single-atom leg basis [|1>, r, r']: the leak state is index 2.
        9-level |11> basis [11, r., .r, rr, r'r, rr', r'., .r', r'r']: leak states are 4..8.
        """
        n01 = [0, 1, 1]
        n11 = [0, 1, 1, 2, 2, 2, 1, 1, 2]
        psi01 = propagate_phase_modulated(self.H01(0), n01, phases, dt)
        psi10 = propagate_phase_modulated(self.H01(0, decay_rate=self.decay_rate2), n01, phases, dt)
        psi11 = propagate_phase_modulated(self.H11(0), n11, phases, dt)
        leak01 = abs(psi01[2]) ** 2
        leak10 = abs(psi10[2]) ** 2
        leak11 = sum(abs(psi11[k]) ** 2 for k in (4, 5, 6, 7, 8))
        return float((leak01 + leak10 + leak11) / 4.0)

    def H11(self, phase_i, omega1_scale: float = 1.0, omega2_scale: float = 1.0):
        """Two-atom Hamiltonian at a given phase (Hermitian)."""
        Omega1 = omega1_scale * np.exp(1j * phase_i) / 2
        Omega2 = omega2_scale * np.exp(1j * phase_i) / 2
        l_Omega1 = self.leak_scale * Omega1 / np.sqrt(3)
        l_Omega2 = self.leak_scale * Omega2 / np.sqrt(3)   # atom 2's leak drive follows atom 2's Rabi
        Delta1 = self.Delta1 / self.Omega_Rabi1
        Stark1 = self.Stark1 / self.Omega_Rabi1
        Stark2 = self.Stark2 / self.Omega_Rabi1
        mf_split = self.mj12_split / self.Omega_Rabi1
        if self.blockade_inf == 1:
            H = np.array([
                [0, Omega1 * np.sqrt(2)],
                [np.conj(Omega1) * np.sqrt(2), Delta1],
            ], complex)
            decay_matrix = np.diag([0, -1j * self.decay_rate / 2])
        else:
            B = self.normalized_blockade          # (3/2,3/2) gate-gate pair, on |r1 r1> (state 3)
            B_31 = self.normalized_blockade_31    # (3/2,1/2) gate-leak pair, on |gate,leak> (states 4,5)
            B_11 = self.normalized_blockade_11    # (1/2,1/2) leak-leak pair, on |r2 r2> (state 8)
            H = np.array([
                [0, Omega1, Omega2, 0, 0, 0, l_Omega1, l_Omega2, 0],
                [np.conj(Omega1), Delta1 + Stark1, 0, Omega2, 0 ,l_Omega2, 0, 0, 0],
                [np.conj(Omega2), 0, Delta1 + Stark2, Omega1, l_Omega1, 0, 0, 0, 0],
                [0, np.conj(Omega2), np.conj(Omega1), 2 * Delta1 + Stark1 + Stark2 + B, 0, 0, 0, 0, 0],
                [0 ,0, np.conj(l_Omega1), 0 , 2*Delta1+Stark1+Stark2+mf_split+B_31, 0, np.conj(Omega2), 0, 0],
                [0, np.conj(l_Omega2), 0, 0, 0, 2*Delta1+Stark1+Stark2+mf_split+B_31, 0, np.conj(Omega1), 0],
                [np.conj(l_Omega1), 0, 0, 0, Omega2, 0, Delta1+Stark1+mf_split, 0, l_Omega2],
                [np.conj(l_Omega2), 0, 0, 0, 0, Omega1, 0, Delta1+Stark2+mf_split, l_Omega1],
                [0, 0, 0, 0, 0, 0, np.conj(l_Omega2), np.conj(l_Omega1), B_11+Stark1+Stark2+2*Delta1+2*mf_split]
            ], complex)
            decay_matrix = np.diag([0, self.decay_rate, self.decay_rate2, self.decay_rate + self.decay_rate2,
                                    self.decay_rate + self.decay_rate2, self.decay_rate + self.decay_rate2, self.decay_rate,
                                    self.decay_rate2, self.decay_rate + self.decay_rate2])
            H += (-1j * decay_matrix / 2)
        return H

    def H01(self, phase_i, omega_scale: float = 1.0, decay_rate=None):
        """Single-atom Hamiltonian at a given phase (Hermitian apart from -i*gamma/2).

        Both Rydberg levels of that atom decay at the same rate; decay_rate selects which
        atom's lifetime is used (see Hamiltonians.H01).
        """
        Omega1 = omega_scale * np.exp(1j * phase_i) / 2
        Delta1 = self.Delta1 / self.Omega_Rabi1
        Omega2 = self.leak_scale * omega_scale / np.sqrt(3) * np.exp(1j * phase_i) / 2
        # The leak level sits mj12_split above the gate level, so the laser detuning from it is
        # Delta1 + mj12_split. H11 has always had this (its single-leak diagonals are
        # Delta1 + Stark + mf_split); H01 used mj12_split alone, which is invisible at
        # Delta1 = 0 (all this class was ever called with) but wrong as soon as the detuning
        # channel is evaluated in the 9-level model.
        Delta2 = (self.Delta1 + self.mj12_split) / self.Omega_Rabi1
        g = self.decay_rate if decay_rate is None else decay_rate
        H = np.array([
            [0, Omega1, Omega2],
            [np.conj(Omega1), Delta1, 0,],
            [np.conj(Omega2), 0 , Delta2]
        ], complex)
        decay_matrix = np.diag([0, -1j * g / 2, -1j * g / 2])
        H += decay_matrix
        return H

class FourCosineHamiltonian(Hamiltonians):
    """Two Rydberg levels per atom (r1 = gate level, r2 = mj 1/2), driven by a 4-cosine phase.

    Ported from "Rydberg Simulations Notebook - Created 09-11-2025 Final1.ipynb"
    (PulseParameters + Hamiltonians + CosineAnsatz + GateSimulator), so that the notebook's
    model can be used with the budget machinery.  Pair it with phase_four_cosine_generate and
    fid_optimize_four_cosine.

    Two-atom basis (9 states); A = atom 1, B = atom 2, "." = ground:
        0 |1 1>    1 |r1 .>   2 |. r1>   3 |r2 .>   4 |. r2>
        5 |r1 r1>  6 |r2 r1>  7 |r1 r2>  8 |r2 r2>
    with the pair shifts B11, B12, B21, B22 on states 5, 6, 7, 8 respectively (the notebook's
    naming: B12 sits on |r2 r1>, B21 on |r1 r2>).

    r2 is driven at Omega_Rabi2 and detuned by Delta2; for the Cs mj=1/2 leakage level the
    notebook uses Omega_Rabi2 = sqrt(3) * Omega_Rabi1 and Delta2 = 2*pi*18.7 MHz.

    Differences from the notebook, both deliberate:
      * Decay is always included (the notebook gates it behind `optimizer == 0`).  Pass
        r_lifetime = 1e10 to switch it off, as the rest of budget_monte_carlo does.
      * Per-atom Rabi scalings are supported, so asym_return_fidel works for the motional
        dOmega channel.  The A/B assignment of every coupling was read off the notebook's
        matrix; with both scalings at 1 the Hamiltonian is bit-identical to it.

    NOTE on the single-atom terms.  The notebook propagates the two |01>/|10> amplitudes with
    two DIFFERENT two-level Hamiltonians -- one keeping only r1, the other only r2 (its H01_1
    and H01_2) -- which is what single_atom="notebook" reproduces.  For a single-species gate a
    lone atom in |1> is driven to BOTH Rydberg levels, so the physically consistent choice is
    the three-level propagator (as LeakageHamiltonians.H01 in this file already does); that is
    single_atom="three_level".  The default is the faithful port.
    """

    def __init__(self,
                 Omega_Rabi1,
                 Omega_Rabi2,
                 blockade_inf: bool,
                 blockade_11,
                 blockade_12,
                 blockade_21,
                 blockade_22,
                 r_lifetime,
                 r_lifetime2,
                 Delta1,
                 Delta2,
                 pulse_time,
                 resolution,
                 single_atom: str = "notebook",
                 ):
        # Set before super().__init__: it calls init_parameters(), which needs these.
        self.Omega_Rabi2 = Omega_Rabi2
        self.blockade_11 = blockade_11
        self.blockade_12 = blockade_12
        self.blockade_21 = blockade_21
        self.blockade_22 = blockade_22
        self.Delta2 = Delta2
        if single_atom not in ("notebook", "three_level"):
            raise ValueError("single_atom must be 'notebook' or 'three_level'")
        self.single_atom = single_atom
        super().__init__(
            Omega_Rabi1=Omega_Rabi1,
            blockade_inf=blockade_inf,
            blockade=blockade_11,       # keeps the base-class attribute meaningful
            r_lifetime=r_lifetime,
            r_lifetime2=r_lifetime2,
            Delta1=Delta1,
            Stark1=0,
            Stark2=0,
            pulse_time=pulse_time,
            resolution=resolution,
        )

    def init_parameters(self):
        assert self.blockade_inf == 0, (
            "FourCosineHamiltonian only supports finite blockade; the notebook's "
            "blockade_inf == 1 branch is incomplete (it references initial_psi01_1)."
        )
        self.normalized_Omega = self.Omega_Rabi2 / self.Omega_Rabi1
        self.normalized_blockade_11 = self.blockade_11 / self.Omega_Rabi1
        self.normalized_blockade_12 = self.blockade_12 / self.Omega_Rabi1
        self.normalized_blockade_21 = self.blockade_21 / self.Omega_Rabi1
        self.normalized_blockade_22 = self.blockade_22 / self.Omega_Rabi1
        self.normalized_blockade = self.normalized_blockade_11
        self.initial_psi01 = np.array([1, 0], dtype=complex)
        self.initial_psi01_3 = np.array([1, 0, 0], dtype=complex)
        self.initial_psi11 = np.zeros(9, dtype=complex)
        self.initial_psi11[0] = 1
        self.decay_rate = (1 / self.r_lifetime) / self.Omega_Rabi1
        self.decay_rate2 = (1 / self.r_lifetime2) / self.Omega_Rabi1

    def H11(self, phase_i, omega1_scale: float = 1.0, omega2_scale: float = 1.0):
        """Two-atom Hamiltonian; omega1/omega2_scale scale atom A's / atom B's drive."""
        e = np.exp(1j * phase_i) / 2
        # Per-atom scalings (motional Rabi inhomogeneity), per level r1 / r2.
        A1 = omega1_scale * e                                  # excite atom A to r1
        A2 = omega1_scale * self.normalized_Omega * e          # excite atom A to r2
        B1 = omega2_scale * e                                  # excite atom B to r1
        B2 = omega2_scale * self.normalized_Omega * e          # excite atom B to r2
        Delta1 = self.Delta1 / self.Omega_Rabi1
        Delta2 = self.Delta2 / self.Omega_Rabi1
        B_11 = self.normalized_blockade_11
        B_12 = self.normalized_blockade_12
        B_21 = self.normalized_blockade_21
        B_22 = self.normalized_blockade_22

        H = np.zeros((9, 9), dtype=complex)
        # |11> -> single excitations
        H[0, 1] = A1;  H[0, 2] = B1;  H[0, 3] = A2;  H[0, 4] = B2
        # single -> double excitations
        H[1, 5] = B1;  H[1, 7] = B2          # A:r1 -> +B:r1 / +B:r2
        H[2, 5] = A1;  H[2, 6] = A2          # B:r1 -> +A:r1 / +A:r2
        H[3, 6] = B1;  H[3, 8] = B2          # A:r2 -> +B:r1 / +B:r2
        H[4, 7] = A1;  H[4, 8] = A2          # B:r2 -> +A:r1 / +A:r2
        H += H.conj().T                      # Hermitian completion (diagonal still zero)
        np.fill_diagonal(H, [0, Delta1, Delta1, Delta2 - Delta1, Delta2 - Delta1,
                             2 * Delta1 + B_11, Delta2 + B_12, Delta2 + B_21,
                             2 * (Delta2 - Delta1) + B_22])

        d1, d2 = self.decay_rate, self.decay_rate2      # per ATOM, as in the notebook
        decay_matrix = np.diag([0, d1, d2, d1, d2, d1 + d2, d1 + d2, d1 + d2, d1 + d2])
        H += (-1j * decay_matrix / 2)
        return H

    def H01(self, phase_i, omega_scale: float = 1.0):
        """Single atom driven on r1 only (the notebook's H01_1)."""
        Omega1 = omega_scale * np.exp(1j * phase_i) / 2
        Delta1 = self.Delta1 / self.Omega_Rabi1
        H = np.array([
            [0, Omega1],
            [np.conj(Omega1), Delta1],
        ], complex)
        return H + np.diag([0, -1j * self.decay_rate / 2])

    def H01_2(self, phase_i, omega_scale: float = 1.0):
        """Single atom driven on r2 only (the notebook's H01_2)."""
        Omega2 = omega_scale * self.normalized_Omega * np.exp(1j * phase_i) / 2
        Delta2 = self.Delta2 / self.Omega_Rabi1
        H = np.array([
            [0, Omega2],
            [np.conj(Omega2), Delta2],
        ], complex)
        return H + np.diag([0, -1j * self.decay_rate / 2])

    def H01_3level(self, phase_i, omega_scale: float = 1.0, decay_rate=None):
        """Single atom driven to BOTH Rydberg levels: basis |1>, r1, r2."""
        e = np.exp(1j * phase_i) / 2
        Omega1 = omega_scale * e
        Omega2 = omega_scale * self.normalized_Omega * e
        Delta1 = self.Delta1 / self.Omega_Rabi1
        Delta2 = self.Delta2 / self.Omega_Rabi1
        g = self.decay_rate if decay_rate is None else decay_rate
        H = np.array([
            [0, Omega1, Omega2],
            [np.conj(Omega1), Delta1, 0],
            [np.conj(Omega2), 0, Delta2],
        ], complex)
        return H + np.diag([0, -1j * g / 2, -1j * g / 2])

    def asym_return_fidel(self, phases=None, dt=None, omega1_scale=1, omega2_scale=1):
        if self.single_atom == "notebook":
            psiA = self.initial_psi01.copy()
            psiB = self.initial_psi01.copy()
        else:
            psiA = self.initial_psi01_3.copy()
            psiB = self.initial_psi01_3.copy()
        psi11 = self.initial_psi11.copy()
        for phi in phases:
            if self.single_atom == "notebook":
                UA = scipy.linalg.expm(-1j * self.H01(phi, omega_scale=omega1_scale) * dt)
                UB = scipy.linalg.expm(-1j * self.H01_2(phi, omega_scale=omega2_scale) * dt)
            else:
                UA = scipy.linalg.expm(-1j * self.H01_3level(
                    phi, omega_scale=omega1_scale, decay_rate=self.decay_rate) * dt)
                UB = scipy.linalg.expm(-1j * self.H01_3level(
                    phi, omega_scale=omega2_scale, decay_rate=self.decay_rate2) * dt)
            U11 = scipy.linalg.expm(-1j * self.H11(phi, omega1_scale=omega1_scale,
                                                   omega2_scale=omega2_scale) * dt)
            psiA = UA @ psiA
            psiB = UB @ psiB
            psi11 = U11 @ psi11
        gpA = psiA[0] / np.abs(psiA[0])
        gpB = psiB[0] / np.abs(psiB[0])
        psiA /= gpA
        psiB /= gpB
        psi11 /= (gpA * gpB)
        return self.bell_state_fidelity(psiA, psiB, psi11), (gpA, gpB)

    def return_fidel(self, phases=None, dt=None, omega_scale=1):
        return self.asym_return_fidel(phases=phases, dt=dt,
                                      omega1_scale=omega_scale, omega2_scale=omega_scale)


def fid_optimize(param, fid_gen):
    time, phase, dt = phase_cosine_generate(*param, fid_gen.pulse_time, fid_gen.resolution)
    # print(phase)
    # print(dt)
    fid, global_phi = fid_gen.return_fidel(phases=phase, dt=dt)
    return 1 - fid


def phase_cosine_generate(A, w, phi, gamma, pulse_time, resolution):
    times = np.linspace(0, pulse_time, resolution)
    dt = times[1] - times[0]
    phases = A * np.cos(w * times - phi) + gamma * times
    return times, phases, dt


def phase_four_cosine_generate(pulse_time, drive_detuning,
                               A1, f1, o1, A2, f2, o2, A3, f3, o3, A4, f4, o4,
                               resolution):
    """Four-cosine (CRAB) phase profile.

        phi(t) = drive_detuning * t + sum_k A_k cos(t f_k - o_k),   t in [0, pulse_time]

    Frequencies and the drive detuning are in units of Omega_Rabi1, the same convention as
    phase_cosine_generate's `w` and `gamma`, so nothing here needs the Hamiltonian.  With
    A2 = A3 = A4 = 0 this is exactly
        phase_cosine_generate(A1, f1, o1, drive_detuning, pulse_time, resolution).

    Parameter vector (the pulse duration is part of it, since it is optimized over):
        [pulse_time, drive_detuning, A1, f1, o1, A2, f2, o2, A3, f3, o3, A4, f4, o4]

    To reuse a vector fitted in the Rydberg Simulations notebook, convert it with
    four_cosine_from_notebook(): that ansatz uses absolute frequencies (rad/us) and centres
    time on the pulse midpoint, so both the frequencies and the offsets have to move.
    """
    if not pulse_time > 0:
        raise ValueError(
            f"pulse_time must be positive, got {pulse_time!r}. The parameter order is "
            "(pulse_time, drive_detuning, A1, f1, o1, ... , A4, f4, o4, resolution) -- a "
            "zero or negative value here usually means the vector is in a different order."
        )
    times = np.linspace(0, pulse_time, resolution)
    dt = times[1] - times[0]
    phases = drive_detuning * times
    for A, f, o in ((A1, f1, o1), (A2, f2, o2), (A3, f3, o3), (A4, f4, o4)):
        phases = phases + A * np.cos(times * f - o)
    return times, phases, dt


def four_cosine_from_notebook(params, Omega_Rabi1):
    """Convert a notebook-convention four-cosine vector to this one.

    The notebook's CosineAnsatz uses absolute frequencies and centres time on the midpoint,
        A cos((t - T/2) f/Omega - o),
    whereas this module uses normalised frequencies and time from zero,
        A cos(t f' - o'),   f' = f/Omega,   o' = o + (T/2) f/Omega.
    The drive detuning is likewise normalised.  Amplitudes and the pulse time are unchanged.
    Returns a new list; the input is not modified.
    """
    p = [float(v) for v in params]
    half_T = p[0] / 2.0
    p[1] = p[1] / Omega_Rabi1                       # drive detuning
    for k in range(4):
        f = p[3 + 3 * k] / Omega_Rabi1              # frequency
        p[3 + 3 * k] = f
        p[4 + 3 * k] = p[4 + 3 * k] + half_T * f    # offset
    return p


def fid_optimize_four_cosine(param, fid_gen):
    """Objective for the four-cosine ansatz; `param` is the 14-vector described above."""
    times, phase, dt = phase_four_cosine_generate(*param, fid_gen.resolution)
    fid, global_phi = fid_gen.return_fidel(phases=phase, dt=dt)
    return 1 - fid


def sample_pair_distances(
        n_samples=1000,
        sigma_r=0.0849,
        sigma_z=0.425,
        x_offset=2.5,
        rng=None
):
    """
    Monte Carlo distances between two point particles drawn from Gaussian clouds.

    Geometry:
      - Particle A: (x, y, z) ~ N( (0, 0, 0), diag([sigma_r^2, sigma_r^2, sigma_z^2]) )
      - Particle B: (x, y, z) ~ N( (x_offset, 0, 0), diag([sigma_r^2, sigma_r^2, sigma_z^2]) )

    Parameters
    ----------
    n_samples : int
        Number of particle pairs to simulate.
    sigma_r : float
        Standard deviation of the transverse (x,y) Gaussian for each cloud.
    sigma_z : float
        Standard deviation of the longitudinal z Gaussian for each cloud.
    x_offset : float
        Separation between the two cloud centers along +x (both have z0=0).
    rng : np.random.Generator or None
        Optional NumPy random generator for reproducibility.

    Returns
    -------
    distances : np.ndarray, shape (n_samples,)
        Euclidean separation distances for each pair.
    coords_a : dict
        Sampled coordinates for particle A: {'x','y','z'} each (n_samples,)
    coords_b : dict
        Sampled coordinates for particle B: {'x','y','z'} each (n_samples,)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Particle A
    ax = rng.normal(loc=0.0, scale=sigma_r, size=n_samples)
    ay = rng.normal(loc=0.0, scale=sigma_r, size=n_samples)
    az = rng.normal(loc=0.0, scale=sigma_z, size=n_samples)

    # Particle B (shifted by x_offset along x; same z0=0)
    bx = rng.normal(loc=x_offset, scale=sigma_r, size=n_samples)
    by = rng.normal(loc=0.0, scale=sigma_r, size=n_samples)
    bz = rng.normal(loc=0.0, scale=sigma_z, size=n_samples)

    # Distances
    dx = ax - bx
    dy = ay - by
    dz = az - bz
    distances = np.sqrt(dx * dx + dy * dy + dz * dz)

    coords_a = {"x": ax, "y": ay, "z": az}
    coords_b = {"x": bx, "y": by, "z": bz}
    return distances, coords_a, coords_b


def sigma_r_um(atom_T_uK, U_trap_max_uK, w0_um):
    # Harmonic expansion of U0*exp(-2r^2/w0^2) with equipartition: sigma_r = (w0/2)*sqrt(T/U0)
    return 0.5 * w0_um * np.sqrt(atom_T_uK / U_trap_max_uK)


def sigma_z_um(atom_T_uK, U_trap_max_uK, w0_um, wavelength_um):
    zR = np.pi * w0_um ** 2 / wavelength_um
    return zR * np.sqrt(atom_T_uK / (2 * U_trap_max_uK))


def sample_gaussian(std, rng=None):
    """
    Draw a single value from a Gaussian distribution with mean 0
    and standard deviation `std`.

    Parameters
    ----------
    std : float
        Standard deviation of the Gaussian distribution.
    rng : np.random.Generator or None
        Optional NumPy random generator for reproducibility.

    Returns
    -------
    float
        A single random value from N(0, std^2).
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.normal(loc=0.0, scale=std)


def relative_gaussian_beam_intensity(x, y, z, w0, wavelength):
    """
    Relative intensity I(x,y,z) / I(0,0,0) for a Gaussian beam.

    Parameters
    ----------
    x, y, z : float or array-like
        Position coordinates (meters). Beam propagates along +z.
    w0 : float
        Beam waist radius at z=0 (meters), defined at 1/e^2 intensity.
    wavelength : float
        Beam wavelength (meters).

    Returns
    -------
    rel_I : float or np.ndarray
        Relative intensity normalized to the on-axis waist-center intensity.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)

    zr = np.pi * w0**2 / wavelength             # Rayleigh range
    w_z = w0 * np.sqrt(1.0 + (z / zr)**2)       # beam radius vs z

    r2 = x**2 + y**2
    rel_I = (w0 / w_z)**2 * np.exp(-2.0 * r2 / (w_z**2))
    return rel_I


def db_to_w(db):
    # Convert from db to Watt
    return 10**(db/10)


def w_to_db(db):
    # Convert from watt to db
    return 10*np.log10(db)


def plot_error_budget(
    components,          # dict: {"Decay": val, "Frequency": val, ...} in absolute infidelity units (e.g. 1e-3)
    component_err=None,  # dict: {"Decay": std, ...} same units; optional
    experiment=None,     # float, experimental infidelity (same units); optional
    experiment_label=None,  # str label in the plot; optional
    omega_label=r"$\Omega = 2\pi \times 7.7~\mathrm{MHz}$",
    title=None,
    savepath=None,
):
    """
    Creates an error budget bar plot similar to your example.

    Notes:
    - Values should be absolute infidelity numbers (e.g. 1.0e-3, 2.5e-4, ...).
    - "Total" will be computed and appended if not provided.
    - component_err can be omitted; if provided, error bars are shown.
    """

    # Order (match your example)
    # order = ["Decay", "Frequency", "Intensity", "Motional"]
    # Add any extra keys (optional)
    extras = [k for k in components.keys()]
    labels = extras

    # Build totals if missing
    total = components.get("Total", sum(components.get(k, 0.0) for k in labels))
    components_plot = {**components, "Total": total}

    labels = labels + ["Total"]
    y = np.array([components_plot.get(k, 0.0) for k in labels], dtype=float)

    # Error bars
    if component_err is None:
        yerr = None
    else:
        # If Total error not given, combine by quadrature (common), else use provided
        total_err = component_err.get(
            "Total",
            np.sqrt(sum((component_err.get(k, 0.0))**2 for k in labels if k != "Total"))
        )
        yerr = np.array([component_err.get(k, 0.0) for k in labels[:-1]] + [total_err], dtype=float)

    # Colors (roughly like the sample)
    colors = ["#b06ae2", "#4e63ff", "#ff4da6", "#ff9f1a", "#ff3b30"]

    fig, ax = plt.subplots(figsize=(4.2, 3.4), dpi=150)

    x = np.arange(len(labels))
    bar_kwargs = dict(width=0.72, edgecolor="black", linewidth=0.8, alpha=0.65)
    ax.bar(x, y, color=colors[:len(labels)], **bar_kwargs)

    if yerr is not None:
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.0, capsize=3)

    # Experimental reference line
    if experiment is not None:
        ax.axhline(experiment, linestyle="--", linewidth=1.3, color="#1f77b4")
        if experiment_label is None:
            experiment_label = rf"Experiment {experiment:.2g}"
        ax.text(
            0.05, 0.93, experiment_label,
            transform=ax.transAxes, ha="left", va="top",
            color="#1f77b4", fontsize=9, fontweight="bold"
        )

    # Omega label inside the axes
    if omega_label:
        ax.text(
            0.05, 0.78, omega_label,
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color="black"
        )

    # Axis formatting (show ×10^-3 style)
    ax.set_ylabel("Infidelity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.tick_params(axis="both", which="major", labelsize=9)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3), useMathText=True)  # force ×10^-3 if in that ballpark
    ax.set_yscale('log')
    # Limits & grid
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    if title:
        ax.set_title(title, fontsize=10)

    fig.tight_layout()

    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
    return fig, ax


def plot_budget_delta_hatched(
        optimized: dict,
        baseline: dict,
        order,
        omega_label=None,
        title=None,
        savepath=None,
):
    labels = list(order)
    y_opt = np.array([optimized.get(k, np.nan) for k in labels], float)
    y_base = np.array([baseline.get(k, np.nan) for k in labels], float)
    y_base_bottom = []
    for k in labels:
        if optimized.get(k, np.nan) == baseline.get(k, np.nan):
            y_base_bottom.append(optimized.get(k, np.nan))
        else:
            y_base_bottom.append(optimized.get(k, np.nan) * 1.1)
    # For log plots: require strictly positive heights
    # If something is truly zero, decide a floor or omit it. Here we floor tiny values.
    eps = 1e-30
    y_opt = np.where(np.isfinite(y_opt) & (y_opt > 0), y_opt, eps)
    y_base = np.where(np.isfinite(y_base) & (y_base > 0), y_base, eps)

    # Cap only where baseline > optimized
    cap = np.clip(y_base - y_opt, 0, None)

    # Colors per category (same as your earlier palette vibe)
    colors = ["#b06ae2", "#4e63ff", "#ff4da6", "#ff9f1a",
              "#2ecc71", "#7f8c8d", "#4e63ff"][:len(labels)]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)

    # Optimized: solid filled bars
    ax.bar(
        x, y_opt,
        width=0.65,
        color=colors,
        alpha=0.75,
        edgecolor="black",
        linewidth=0.9,
        label="Optimized",
        zorder=2
    )

    # Baseline cap: hatched + dotted outline, starts at top of optimized
    ax.bar(
        x, cap,
        bottom=y_base_bottom,
        width=0.65,
        facecolor=colors,
        alpha=0.1,
        edgecolor="black",
        linewidth=1.2,
        hatch="///",
        label="Baseline",
        zorder=3
    )

    # Axes formatting (log)
    ax.set_yscale("log")
    ymin = min(np.min(y_opt[y_opt > 0]), np.min(y_base[y_base > 0])) / 2
    ymax = max(np.max(y_opt), np.max(y_base)) * 2
    ax.set_ylim(ymin, ymax)

    ax.set_ylabel("Infidelity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")

    # ax.grid(axis="y", which="both", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    if omega_label:
        ax.text(0.05, 0.88, omega_label, transform=ax.transAxes,
                ha="left", va="top", fontsize=9)

    if title:
        ax.set_title(title, fontsize=10)

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
    return fig, ax

if __name__ == "__main__":
    outdirs ='results'
    os.makedirs(outdirs, exist_ok=True)

    ## configuration ##
    atom_name = 'Cs'
    n = 50
    l = 1
    j = 3 / 2
    mj = 3 / 2

    atom_d = 2.5  # um
    Omega_Rabi = 1.5 * 2 * np.pi
    pulse_time = 7.65
    resolution = 100  # number of phase steps in the pulse

    T_atom = 15  # uK
    trap_depth = 300  # uK
    lambda_trap = 1.064  # um
    w0_trap = 1.2  # um

    num_samples = 100

    phase_noise_csv = "638-narrower-scan_28-7-2025.csv"
    RIN_csv_path = 'UV_Intensity_Nov25.csv'
    intensity_DC_V = 10.105

    ## configuration ##


    if atom_name == "Rb":
        atom = Rubidium()
    elif atom_name == "Cs":
        atom = Caesium()
    blockade_mrad = find_blockade_Mrad(atom_name, n, atom_d)
    R_lifetime = atom.getStateLifetime(n=n,l=l,j=j,temperature=300, includeLevelsUpTo=n+20,s=0.5)*1e6
    m_atom = atom.mass

    #Find optimized phase
    H_gen = Hamiltonians(Omega_Rabi1=Omega_Rabi, blockade_inf=False, blockade=blockade_mrad, r_lifetime=R_lifetime,
                         Delta1=0,
                         Stark1=0, Stark2=0, resolution=resolution, r_lifetime2=R_lifetime, pulse_time=pulse_time)
    PhaseGuess = [2 * np.pi * 0.1122, 1.0431, -0.7318, 0]
    time, phase_guess, dt = phase_cosine_generate(*PhaseGuess, H_gen.pulse_time, H_gen.resolution)
    # fid_optimize(PhaseGuess, H_gen)
    # H_gen.return_fidel
    fid, global_phi = H_gen.return_fidel(phases=phase_guess, dt=dt)
    print('Infidelity before optimizer:', 1 - fid)
    opt_out = opt.minimize(fun=fid_optimize, x0=PhaseGuess, args=(H_gen))
    phase_params = opt_out.x
    # print(phase_params)
    infid = opt_out.fun
    print('Infidelity after optimizer:', infid)
    print('phase parameter', phase_params)
    ##%%
    time, phase, dt = phase_cosine_generate(*phase_params, H_gen.pulse_time,H_gen.resolution)
    fid, global_phi = H_gen.return_fidel(phases=phase, dt=dt)
    fig, ax = plt.subplots()
    ax.plot(time, phase)
    ax.set_xlabel('time $(\Omega T)$')
    ax.set_ylabel('phase (rad)')
    fig.savefig(os.path.join(outdirs,'phases.pdf'))

    #shot-to-shot detuning
    deltas = np.linspace(0, 0.1, 100)
    deltas *= Omega_Rabi
    infids_mean_detuning = []
    infids_std_detuing = []
    for delta in deltas:
        infids_s = []
        for i in range(num_samples):
            d = sample_gaussian(delta)
            H_gen = Hamiltonians(Omega_Rabi1=Omega_Rabi, blockade_inf=False, blockade=blockade_mrad,
                                 r_lifetime=R_lifetime, Delta1=d,
                                 Stark1=0, Stark2=0, resolution=resolution, r_lifetime2=R_lifetime,
                                 pulse_time=pulse_time)
            fid, global_phi = H_gen.return_fidel(phases=phase, dt=dt)
            infids_s.append(1 - fid)
        infids_s = np.asarray(infids_s)
        infids_mean_detuning.append(np.mean(infids_s))
        infids_std_detuing.append(infids_s.std(ddof=1))

    infids_mean_detuning = np.asarray(infids_mean_detuning)
    infids_std_detuing  = np.asarray(infids_std_detuing)
    sem_detuning = infids_std_detuing / np.sqrt(num_samples)
    fractional_delta = deltas/Omega_Rabi
    fig2, ax2 = plt.subplots(ncols=3, figsize=(12, 4))
    ax2[0].plot(fractional_delta, infids_mean_detuning, label="mean(1 - fid)")
    ax2[0].fill_between(
        fractional_delta,
        infids_mean_detuning - sem_detuning,
        infids_mean_detuning + sem_detuning,
        alpha=0.25,
        label="±1 std"
    )
    ax2[0].set_xlabel(r"$\delta \Delta_{DC}/ \Omega $", fontsize=20)
    ax2[0].set_ylabel("$1 - \mathcal{F}$", fontsize=20)
    ax2[0].set_title('Shot-to-shot detuning')


    # shot-to-shot Blockade
    infids_mean_blockade = []
    infids_std_blockade = []
    T_atoms = np.linspace(5, 20, 100)
    for T_atom in T_atoms:
        infids_s = []
        sigma_r = sigma_r_um(T_atom, trap_depth, w0_trap)
        sigma_z = sigma_z_um(T_atom, trap_depth, w0_trap, lambda_trap)
        distances = sample_pair_distances(
            n_samples=num_samples,
            sigma_r=sigma_r,
            sigma_z=sigma_z,
            x_offset=atom_d,
            rng=None
        )[0]
        for d in distances:
            blockade = find_blockade_Mrad(atom_name, n, d)
            H_gen = Hamiltonians(Omega_Rabi1=Omega_Rabi, blockade_inf=False, blockade=blockade, r_lifetime=R_lifetime,
                                 Delta1=0,
                                 Stark1=0, Stark2=0, resolution=resolution, r_lifetime2=R_lifetime,
                                 pulse_time=pulse_time)
            fid, global_phi = H_gen.return_fidel(phases=phase, dt=dt)
            infids_s.append(1 - fid)
        infids_s = np.asarray(infids_s)
        infids_mean_blockade.append(np.mean(infids_s))
        infids_std_blockade.append(infids_s.std(ddof=1))
    infids_mean_blockade = np.asarray(infids_mean_blockade)
    infids_std_blockade = np.asarray(infids_std_blockade)
    sem_blockade = infids_std_blockade / np.sqrt(num_samples)

    ax2[1].plot(T_atoms, infids_mean_blockade, label="mean(1 - fid)")
    ax2[1].fill_between(
        T_atoms,
        infids_mean_blockade - sem_blockade,
        infids_mean_blockade + sem_blockade,
        alpha=0.25,
        label="±1 std"
    )
    ax2[1].set_xlabel(r"$T(\mu K)$", fontsize=20)
    ax2[1].set_ylabel("$1 - \mathcal{F}$", fontsize=20)
    ax2[1].set_title('Shot-to-shot Bloackade')

    #shot-to-shot Rabi
    delta_omegas = np.linspace(0, 0.1, 100)
    infids_mean_omega = []
    infids_std_omega = []
    for delta_omega in delta_omegas:
        infids_s = []
        for i in range(num_samples):
            omega_scaled = sample_gaussian(delta_omega)
            H_gen = Hamiltonians(Omega_Rabi1=Omega_Rabi, blockade_inf=False, blockade=blockade_mrad,
                                 r_lifetime=R_lifetime, Delta1=0,
                                 Stark1=0, Stark2=0, resolution=resolution, r_lifetime2=R_lifetime,
                                 pulse_time=pulse_time)
            fid, global_phi = H_gen.return_fidel(phases=phase, dt=dt, omega_scale=(1 - omega_scaled))
            infids_s.append(1 - fid)
        infids_s = np.asarray(infids_s)
        infids_mean_omega.append(np.mean(infids_s))
        infids_std_omega.append(infids_s.std(ddof=1))
    infids_mean_omega = np.asarray(infids_mean_omega)
    infids_std_omega = np.asarray(infids_std_omega)
    sem_omega = infids_std_omega / np.sqrt(num_samples)
    ax2[2].plot(delta_omegas, infids_mean_omega, label="mean(1 - fid)")
    ax2[2].fill_between(
        delta_omegas,
        infids_mean_omega - sem_omega,
        infids_mean_omega + sem_omega,
        alpha=0.25,
        label="±1 std"
    )
    ax2[2].set_xlabel(r"$\delta \Omega_{DC}/ \Omega $", fontsize=20)
    ax2[2].set_ylabel("$1 - \mathcal{F}$", fontsize=20)
    ax2[2].set_title('Shot-to-shot Rabi')

    fig2.savefig(os.path.join(outdirs,'shot-to-shot_calculation.pdf'))

    config = {
        "atom_name": atom_name,
        "n": n, "l": l, "j": float(j), "mj": float(mj),
        "atom_d_um": atom_d,
        "Omega_Rabi_rad_per_us": Omega_Rabi,
        "pulse_time_OmegaT": pulse_time,
        "resolution": resolution,
        "T_atom_uK": T_atom,
        "trap_depth_uK": trap_depth,
        "lambda_trap_um": lambda_trap,
        "w0_trap_um": w0_trap,
        "num_samples": num_samples,
        "blockade_mrad": float(blockade_mrad),
        "R_lifetime_us": float(R_lifetime),
        "PhaseGuess": [float(x) for x in PhaseGuess],
        "phase_params_opt": [float(x) for x in phase_params],
        "infid_before_opt": float(1 - fid),  # fid computed just before optimizer in your code
        "infid_after_opt": float(infid),
    }

    # Save config JSON
    config_path = os.path.join(outdirs, f"run_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # Save raw x/y used in fig2 (lossless)
    raw_npz_path = os.path.join(outdirs,f"infid_raw.npz")
    np.savez(
        raw_npz_path,
        x_detuning=fractional_delta, y_detuning=infids_mean_detuning, sem_detuning=sem_detuning,
        T_blockade=T_atoms, infid_blockade=infids_mean_blockade, sem_blockade=sem_blockade,
        x_rabi=delta_omegas, y_rabi=infids_mean_omega, sem_rabi=sem_omega,
    )


    print(f"Saved: {config_path}")
    print(f"Saved: {raw_npz_path}")