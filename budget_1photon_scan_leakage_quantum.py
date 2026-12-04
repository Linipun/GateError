"""budget_1photon_scan.py with the mj=1/2 level in the loop everywhere.

Same input and same output as budget_1photon_scan.py:

    python budget_1photon_scan_leakage.py "70, 3.0"        # n, atom_d [um]

writes result/scan_1photon_leakage_n<n>_config_and_raw.json with the same
config / raw_fig2 structure and the same channel keys, plus the same figure.
Drop it into the notebook's transform_result() unchanged.

The difference is that LeakageHamiltonians (9 levels: both atoms with |1>, r and the mj=1/2
level r') is used for EVERY channel, not only for the leakage one:

  * the pulse phases are optimized against the 9-level Hamiltonian, so the gate is designed
    knowing the leak level exists;
  * the motional (blockade, Rabi) and quasi-static detuning channels are evaluated in the
    9-level model and baselined against the 9-level gate error.

The two reported channels keep their original meanings, so TO + leakage is the 9-level gate
error and the channels still sum to the total:

    TO      = the pulse's error in the 4-level model (intrinsic finite-blockade error)
    leakage = what the mj=1/2 level adds on top of it

Measured at the budget optimum (n=99, d=1.73 um, Omega/2pi=23.5 MHz, 2 GHz dressing), running
9-level throughout leaves the motional and detuning channels unchanged to four significant
figures -- they are differences against a baseline, so the leak level cancels -- and the whole
gain comes from the pulse optimization: total 8.61e-5 -> 8.28e-5.  Near resonance
(splitting/Omega ~ 1) that cancellation fails and this script is the only correct one.

Not 9-level: RIN and vnoise come from linear_response, whose basis has no r', so those two
channels are identical to the 4-level scan.  Given leakage ~ Omega^2/(6 Delta^2), the
correction to them is second order, but it is not computed here.

Runtime is dominated by the Monte-Carlo channels: ~45 min at num_samples = 10000 on 8 threads,
comparable to budget_1photon_scan.py itself (the 9-level propagation is ~4x heavier per
sample, but it is batched here rather than looped).
"""

from budget_monte_carlo import *
import phase_noise
from linear_response import build_Oseq, response_G13, isometry_haar_full
try:
    from linear_response import response_G13_spectrum   # fast kernel-reuse spectral response
except ImportError:                                     # older linear_response.py (e.g. a stale cluster copy)
    def response_G13_spectrum(Oseq, S, omegas, dt):     # fallback: loop the single-omega response (slow)
        import numpy as _np
        return _np.array([response_G13(Oseq, S, float(w), dt) for w in _np.atleast_1d(omegas)])
from budget_1photon_optimize import batch_infidelity_9
from gate_propagation import centered_quadratic_stark_shift
from thermal_motion import harmonic_trap_state, sampling_generators, validate_motion_model
import numpy as np
import matplotlib.pyplot as plt
from arc import *
import json
import scipy.optimize as opt

import pandas as pd
import sys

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


result = 'result'
os.makedirs(result,exist_ok=True)


#### config #######
atom_name = 'Cs'
arg = eval('['+sys.argv[1]+']')
# Gate model (2nd CLI arg, optional) controls ONLY how the pulse is OPTIMIZED:
#   "leak"   (default) optimizes against the 9-level LeakageHamiltonian (leak-aware CRAB).
#   "noleak"           optimizes against the plain 4-level Hamiltonian (LEAK_SCALE=0) -- the
#                      realistic design that ignores the mj=1/2 level.
# The gate is then ALWAYS EVALUATED in the full 9-level system (EVAL_LEAK_SCALE=1): base fidelity,
# leak_population, decay, motion and detuning all see the leak.  So "noleak" = "simulate running
# the Hamiltonian-designed gate, quantify the leakage it actually suffers with the Leakage
# Hamiltonian" -- it is NOT leak-free (leak_population > 0).
GATE_MODEL = (sys.argv[2].strip().lower() if len(sys.argv) > 2 else "leak")
assert GATE_MODEL in ("leak", "noleak"), f"gate_model must be 'leak' or 'noleak', got {GATE_MODEL!r}"
LEAK_SCALE = 0.0 if GATE_MODEL == "noleak" else 1.0   # OPTIMIZATION only (H_gen1 / phase design)
EVAL_LEAK_SCALE = 1.0                                  # EVALUATION always 9-level (real leaky gate)

# Measured laser noise: use the fitted/processed PSDs in measured_psd.npz for the frequency-noise
# (v) and intensity-noise (RIN) channels instead of the flat f_hz_hz2 / rin_strength.  Each then
# becomes a spectral integral of the measured PSD against the gate's G13 frequency response.
#   fdv/Sdv319: 319 nm frequency-noise PSD [Hz^2/Hz] (638 nm self-het white_Si fit x4 for SHG)
#   frin/Srin : fractional intensity-noise PSD [1/Hz] (319 nm trace, bg-subtracted, 0.5% RMS)
MEASURED_NOISE = os.environ.get("BUDGET_MEASURED_NOISE", "1").strip().lower() not in ("0", "false", "no", "off")
if MEASURED_NOISE and os.path.exists('measured_psd.npz'):
    _mp = np.load('measured_psd.npz')
    _fdv, _Sdv319, _frin, _Srin = _mp['fdv'], _mp['Sdv319'], _mp['frin'], _mp['Srin']
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))   # numpy>=2 renamed trapz
else:
    MEASURED_NOISE = False
l = 1
j = 3/2
mj = 3/2
pulse_time= 7.65 #Omega_Rabi
resolution = 200 # number of phase steps in the pulse
lambda_rydberg = 0.319 #um
# Effective detuning of the nP3/2 mj=1/2 leakage state from the mj=3/2 gate state, in rad/us.
# Not a hyperfine splitting: a pi-polarised microwave resonantly dresses mj=1/2 with (n+1)S1/2
# mj=1/2 (mj=3/2 is untouched -- S1/2 has no mj=3/2 sublevel) and pushes it out of resonance.
# NOTE this must be the effective detuning Delta_eff = [sum_k |<P|k>|^2 / delta_k^2]^(-1/2)
# over the *dressed* branches k, NOT Omega_mw/2: nP3/2 sits midway between nS and (n+1)S
# (delta_S - delta_P = 0.49), so the microwave is only ~184 MHz from the P->nS transition and
# the dressing is three-level.  Delta_eff = 2pi*1.5 GHz already needs Omega_mw/2pi ~ 2.8 GHz.
# Set to None for the undressed (no-microwave) limit, i.e. bare Zeeman splitting only.
# NOTE with this script that limit is meaningful: the gate is designed in the 9-level model,
# so it does not fall apart the way the 4-level scan does when the splitting approaches Omega.
HF_split = 466*2*np.pi # rad/us (466 MHz)
# HF_split = None

alpha_dc = 700 #MHz (V/cm)^-2
alpha_dc = None

T_atom = 1 #uK
lambda_trap = 1.064 #um
w0_trap = 1.064 #um
edc_fluc = 1e-3 #V/cm
edc_zero = 0 #V/m

bdc_fluc = 1e-3 #G

num_samples =10000
rin_strength = float(os.environ.get("BUDGET_RIN_STRENGTH", 2.5e-5))   # <(dI/I)^2>; (0.005)^2 = 0.5% RMS (flat-noise model)

f_hz_hz2 = float(os.environ.get("BUDGET_F_HZ_HZ2", 220))   # flat frequency-noise PSD [Hz^2/Hz] (flat-noise model)
f_range = 1e5 # Hz

efield_fluc_on = False   # add a FLUCTUATING (broadband, no-DC-bias) E-field channel?
edc_fluc_fast  = 12.5e-3   # V/cm, RMS of the broadband E-field noise
efield_range   = 2e6    # Hz, bandwidth of the E-field noise; quadratic Stark -> detuning noise up to 2*efield_range
#### config #######


### parameters ####
n =  int(arg[0])
atom_d = arg[1] #um
# --- optional extra CLI args: "n, d, N_cosines, HF_MHz, num_samples, pulse_time" ---
# N_cosines: 1 (default), 2/3/.. phase-profile cosines.  HF_MHz: leak splitting override
# (0 -> None = bare mj Zeeman).  pulse_time: dimensionless Omega*T_gate (default 7.65).
# Results go to a tagged dir so runs do not clobber.
N_COSINES = int(arg[2]) if len(arg) > 2 else 1
if len(arg) > 3:
    HF_split = None if arg[3] == 0 else arg[3] * 2 * np.pi
if len(arg) > 4:
    num_samples = int(arg[4])
if len(arg) > 5:
    pulse_time = arg[5]
# Single-Omega (cluster) mode: arg[6] = one f_Rabi [MHz].  The scan then does just that point
# and writes a compact per-point JSON (point_O<f>.json) instead of the full sweep + PDF.
_single_f_rabi = float(arg[6]) if len(arg) > 6 else None
# === QUANTUM-THERMAL VARIANT (byte-copy of budget_1photon_scan_leakage.py, one line changed) ===
# Defaults BUDGET_MOTION_MODEL to quantum_thermal: quantum harmonic-oscillator thermal position/
# velocity widths (zero-point + Bose occupation; thermal_motion.py; Robicheaux/Graham/Saffman
# PRA 103, 022424 App C). Set BUDGET_MOTION_MODEL=classical to recover the classical Gaussian.
# Everything else is identical to the main scan -- keep the two in sync.
MOTION_MODEL = validate_motion_model(os.environ.get("BUDGET_MOTION_MODEL", "quantum_thermal"))
_motion_seed_env = os.environ.get("BUDGET_MC_SEED")
MC_SEED = None if _motion_seed_env is None else int(_motion_seed_env)
rng_position, rng = sampling_generators(MC_SEED)
if len(arg) > 2:
    _hftag = 'none' if (len(arg) > 3 and arg[3] == 0) else (str(int(arg[3])) if len(arg) > 3 else 'cfg')
    result = f'result_cos{N_COSINES}_hf{_hftag}_d{atom_d:g}_T{pulse_time:g}'
    if GATE_MODEL == "noleak":
        result += '_noleak'
    result += os.environ.get("BUDGET_RESULT_SUFFIX", "")   # optional dir suffix for study runs
    os.makedirs(result, exist_ok=True)
if MOTION_MODEL != "classical":
    # Quantum runs must not replace an existing classical result by default.
    result += '_quantum_thermal'
    os.makedirs(result, exist_ok=True)
Omega_Rabi= 10*2*np.pi  #MHz
Bz = 10 #G
w0_rydberg = 7.5 #um
trap_depth = 1000 #uK
# --- optional per-run env overrides (unset -> the defaults above; running jobs are unaffected) ---
T_atom     = float(os.environ.get("BUDGET_T_ATOM_UK",    T_atom))      # atom temperature [uK]
trap_depth = float(os.environ.get("BUDGET_TRAP_DEPTH_UK", trap_depth)) # trap depth [uK]
edc_fluc   = float(os.environ.get("BUDGET_EDC_FLUC_VCM",  edc_fluc))   # quasi-static E-field RMS [V/cm]
w0_rydberg = float(os.environ.get("BUDGET_W0_RYDBERG_UM", w0_rydberg)) # UV (319nm) excitation beam waist [um]
w0_trap    = float(os.environ.get("BUDGET_W0_TRAP_UM",    w0_trap))    # optical trap beam waist [um]
### parameters ####


# Omega/2pi sweep [MHz].  BUDGET_FRABI_RANGE="start,stop,num" narrows it (study knob); default full.
_fr_env = os.environ.get("BUDGET_FRABI_RANGE")
if _single_f_rabi is not None:
    f_Rabis = np.array([_single_f_rabi])          # single-Omega (cluster) mode
elif _fr_env:
    _s = _fr_env.split(",")
    f_Rabis = np.linspace(float(_s[0]), float(_s[1]), int(_s[2]))
else:
    f_Rabis = np.linspace(2, 40, 20)
# f_Rabis = np.array([1.5])


if atom_name == "Rb":
    atom = Rubidium()
elif atom_name == "Cs":
    atom = Caesium()
blockade_mrad = find_blockade_Mrad(atom_name, n, atom_d)
print('Blockade:', blockade_mrad/2/np.pi , 'MHz')

# --- mj-pair blockades for the 9-level leakage model, from the uploaded dictionary
#     blockade_12_32.pkl. Structure: {f'n{n}': {(m1,m2): {theta_deg: {'r':um, 'B':GHz, ...}}}}.
#     B(3/2,1/2) -> blockade_31 (states |gate,leak>), B(1/2,1/2) -> blockade_11 (|leak,leak>).
#     Same GHz units and theta=0 geometry as find_blockade_Mrad (verified to match the cluster
#     (3/2,1/2) run to ~0.2%). Falls back to the (3/2,3/2) value outside the file's n40..80.
import pickle as _pickle
from pathlib import Path as _Path
with open(_Path(__file__).resolve().parent / 'blockade_12_32.pkl', 'rb') as _bf:
    _mj_blockade = _pickle.load(_bf)

def find_blockade_mj_Mrad(nn, d_um, m1, m2, theta=0.0, fallback=None):
    """Blockade [Mrad/s] for the (m1,m2) mj pair at separation d_um (theta in deg)."""
    rec = _mj_blockade.get(f'n{int(nn)}', {}).get((m1, m2), {}).get(theta)
    if rec is None:
        if fallback is not None:
            print(f'[warn] blockade_12_32.pkl has no n={int(nn)} mj=({m1},{m2}); using (3/2,3/2) fallback')
            return fallback
        raise KeyError(f'blockade_12_32.pkl missing n={int(nn)} mj=({m1},{m2}) theta={theta}'
                       f'; available n = {sorted(int(k[1:]) for k in _mj_blockade)}')
    return np.interp(d_um, np.asarray(rec['r']), np.asarray(rec['B'])) * 1e3 * 2 * np.pi  # GHz -> Mrad/s

blockade_31_mrad = find_blockade_mj_Mrad(n, atom_d, 0.5, 1.5, fallback=blockade_mrad)
blockade_11_mrad = find_blockade_mj_Mrad(n, atom_d, 0.5, 0.5, fallback=blockade_mrad)
print(f'  mj-pair blockades: (3/2,1/2)={blockade_31_mrad/2/np.pi:.2f} MHz '
      f'({blockade_31_mrad/blockade_mrad:.3f} x B33), '
      f'(1/2,1/2)={blockade_11_mrad/2/np.pi:.2f} MHz ({blockade_11_mrad/blockade_mrad:.3f} x B33)')
R_lifetime = atom.getStateLifetime(n=n,l=l,j=j,temperature=300, includeLevelsUpTo=n+20,s=0.5)*1e6
m_atom = atom.mass
if HF_split is None:
    # The leak (mj=1/2) sits BELOW the gate/target (mj=3/2) for g_j>0, so its detuning relative
    # to the gate is E(1/2) - E(3/2) < 0 (shifted DOWN). The Hamiltonian places the leak at
    # Delta1 + mj12_split, so mj12_split must be NEGATIVE here; the old order gave +gap (leak
    # above the target), the wrong side of resonance.
    HF_split = (atom.getZeemanEnergyShift(l=1, j=3/2, mj=1/2, magneticFieldBz=Bz/10000)-
                atom.getZeemanEnergyShift(l=1, j=3/2, mj=3/2, magneticFieldBz=Bz/10000))/hbar/1e6
print('mj=1/2 splitting:', HF_split/2/np.pi, 'MHz')
if alpha_dc is None:
    calc = StarkMap(atom)
    calc.defineBasis(n=n, l=1, j=1.5, mj=1.5, nMin=n - 20, nMax=n + 30, maxL=5, Bz=Bz / 10000)
    calc.diagonalise(np.linspace(0, 60, 600))
    alpha_dc = calc.getPolarizability(debugOutput=True)


## Linear Response ####
S_haar = isometry_haar_full()  # D=4

TO_1 = []
v_1photon = []
RIN_1photon = []
E_1photon = []
B_1photon = []
doppler_1photon = []
detuning_1photon = []
decay_1photon = []
infids_motion_blockade1 = []
infids_motion_rabi1 = []
infids_motion_joint1 = []
leakage1 = []
scattering1 = []
efield_fluc_1photon = []
pulse_records = []   # per-Omega optimized phase profile (time series) + cosine params

Omega_Rabis = 2 * np.pi * f_Rabis
motion_state = harmonic_trap_state(T_atom, trap_depth, w0_trap, lambda_trap,
                                   m_atom, model=MOTION_MODEL)
sigma_r = motion_state.sigma_position_um[0]
sigma_z = motion_state.sigma_position_um[2]
ds, c1, c2, = sample_pair_distances(
    n_samples=num_samples,
    sigma_r=sigma_r,
    sigma_z=sigma_z,
    x_offset=atom_d,
    rng=rng_position
)
x1 = c1['x']
y1 = c1['y']
z1 = c1['z']
x2 = c2['x']
y2 = c2['y']
z2 = c2['z']
rabi = np.sqrt(relative_gaussian_beam_intensity(0, 0, 0-atom_d/2, w0_rydberg, lambda_rydberg))
rabis1 = np.sqrt(relative_gaussian_beam_intensity(x1, z1, y1-atom_d/2, w0_rydberg, lambda_rydberg))/rabi
rabis2 = np.sqrt(relative_gaussian_beam_intensity(x2-atom_d, z2, y2+atom_d/2, w0_rydberg, lambda_rydberg))/rabi
blockades = find_blockade_Mrad(atom_name, n, ds)   # B(3/2,3/2) gate blockade, sampled (np.interp)
# The mj-pair (leak) blockades B(3/2,1/2) and B(1/2,1/2) scale with the same interatomic distance
# (all ~C6/r^6), so the thermal sample ds fluctuates them too -- sample them on the same ds instead
# of pinning them at the nominal atom_d.  BUDGET_SAMPLE_MJ_BLOCKADE=0 restores the fixed-nominal.
_SAMPLE_MJ_BL = os.environ.get("BUDGET_SAMPLE_MJ_BLOCKADE", "1").strip().lower() not in ("0", "false", "no", "off")
blockades_31 = (find_blockade_mj_Mrad(n, ds, 0.5, 1.5, fallback=blockade_31_mrad)
                if _SAMPLE_MJ_BL else blockade_31_mrad)   # B(3/2,1/2), per-sample
blockades_11 = (find_blockade_mj_Mrad(n, ds, 0.5, 0.5, fallback=blockade_11_mrad)
                if _SAMPLE_MJ_BL else blockade_11_mrad)   # B(1/2,1/2), per-sample

# Geometry above uses the UV propagation coordinate y, radial to the trap axis z.
# Keep this direction explicit: quantum thermal velocity widths are anisotropic.
UV_DIRECTION_TRAP_AXES = (0., 1., 0.)
doppler_rms = motion_state.doppler_rms_rad_per_us(lambda_rydberg, UV_DIRECTION_TRAP_AXES)
print(f'Motion: {MOTION_MODEL}; position RMS [um]={motion_state.sigma_position_um}; '
      f'velocity RMS [m/s]={motion_state.sigma_velocity_m_s}; MC seed={MC_SEED}')

# Linearize the gate transition's Zeeman shift about Bz: Rydberg nP3/2 mj=3/2 minus the
# ground clock state (upper hyperfine, m_F = 0).  Slope in rad/us per Gauss.
b_step_G = 0.01
ground_hz, f_ground, mf_ground = atom.breitRabi(
    atom.groundStateN, 0, 0.5, (Bz + np.array([-b_step_G, b_step_G])) * 1e-4)
clock_level = (f_ground == atom.I + 0.5) & (mf_ground == 0)
ground_slope = np.diff(ground_hz[:, clock_level], axis=0).item() / (2 * b_step_G)
rydberg_slope = atom.getZeemanEnergyShift(l=l, j=j, mj=mj, magneticFieldBz=1e-4) / h
zeeman_slope = (rydberg_slope - ground_slope) * 2 * np.pi / 1e6


def _optimize_phase_ncos(H_gen, N, rng, seed_x=None, nstart=None):
    """Optimize an N-cosine (CRAB) phase profile against H_gen (haar; decay off when H_gen's
    r_lifetime is set to ~inf, which the scan now does so the objective is the coherent error).

    phi(t) = gamma*t + sum_{k=1..N} A_k cos(f_k t - o_k).  N=1 reduces to the single cosine.
    Guesses: the previous Omega's solution (warm start), the canonical 1-cosine, and nstart
    random restarts -- robust against the local-minimum jaggedness of the single BFGS start.
    Returns (best_params, phase_array, dt).
    """
    if nstart is None:                                     # BUDGET_NSTART: study speed knob
        nstart = int(os.environ.get("BUDGET_NSTART", 4))   # default 4 random restarts (robust)
    pt, res = H_gen.pulse_time, H_gen.resolution

    def to_phase(p):
        # Same CRAB profile as phase_four_cosine_generate (linspace(0,pt,res) grid,
        # phi = gamma*t + sum_k A_k cos(t f_k - o_k)) but for ARBITRARY N -- the 4-cosine
        # helper silently caps N at 4 (IndexError for N>=5).  Identical math -> bit-compatible
        # with the old N<=4 path.
        times = np.linspace(0, pt, res)
        dt = times[1] - times[0]
        ph = p[0] * times
        for k in range(N):
            ph = ph + p[1 + 3 * k] * np.cos(times * p[2 + 3 * k] - p[3 + 3 * k])
        return ph, dt

    def objective(p):
        ph, dt = to_phase(p)
        return 1.0 - H_gen.return_fidel(phases=ph, dt=dt)[0]

    guesses = []
    if seed_x is not None and len(seed_x) == 1 + 3 * N:
        guesses.append(np.asarray(seed_x, float))
    guesses.append(np.array(([0.0, 2 * np.pi * 0.1122, 1.0431, -0.7318]
                             + [0.0, 1.0, 0.0] * (N - 1))[:1 + 3 * N]))
    for _ in range(nstart):
        g = [rng.uniform(-0.15, 0.15)]
        for _ in range(N):
            g += [rng.uniform(-1.2, 1.2), rng.uniform(0.4, 2.5), rng.uniform(-np.pi, np.pi)]
        guesses.append(np.array(g))
    best = None
    _mit = int(os.environ.get("BUDGET_OPT_MAXITER", "0")) or None     # cap BFGS iters (study speed knob)
    _opts = {"maxiter": _mit} if _mit else None
    for g in guesses:
        r = opt.minimize(objective, g, method="BFGS", options=_opts)
        if best is None or r.fun < best.fun:
            best = r
    ph, dt = to_phase(best.x)
    return best.x, ph, dt


rng_opt = np.random.default_rng(12345)   # deterministic phase-optimizer restarts
_prev_phase_x = None

for Omega_Rabi in Omega_Rabis:
    print('Omega:', Omega_Rabi / 2 / np.pi)
    # --- pulse phases optimized against the 9-LEVEL Hamiltonian, DECAY OFF (r_lifetime=10e9):
    # the profile minimizes the COHERENT gate error only.  Rydberg decay is a fixed ~gamma*t
    # loss the pulse cannot shape, so leaving it out of the objective (a) gives the cleanest
    # coherent pulse and (b) makes the optimization objective match the decay-off baseline
    # (H_gen_9) the gate is actually scored against; decay is added back as its own channel.
    H_gen1 = LeakageHamiltonians(Omega_Rabi1=Omega_Rabi, blockade_inf=False,
                                 leak_scale=LEAK_SCALE, fidelity_metric="haar",
                                 blockade=blockade_mrad, blockade_31=blockade_31_mrad,
                                 blockade_11=blockade_11_mrad, r_lifetime=10e9,
                                 r_lifetime2=10e9, Delta1=0, Stark1=0, Stark2=0,
                                 resolution=resolution, pulse_time=pulse_time,
                                 mj12_split=HF_split)
    phase_params1, phase, dt = _optimize_phase_ncos(H_gen1, N_COSINES, rng_opt,
                                                    seed_x=_prev_phase_x)
    _prev_phase_x = phase_params1

    # --- 9-level nominal gate: the baseline every other channel is measured against
    H_gen_9 = LeakageHamiltonians(Omega_Rabi1=Omega_Rabi, blockade_inf=False,
                                  leak_scale=EVAL_LEAK_SCALE, fidelity_metric="haar",
                                  blockade=blockade_mrad, blockade_31=blockade_31_mrad,
                                  blockade_11=blockade_11_mrad, r_lifetime=10e9, r_lifetime2=10e9,
                                  Delta1=0, Stark1=0, Stark2=0, resolution=resolution,
                                  pulse_time=pulse_time, mj12_split=HF_split)
    fid_with_leak, global_phi = H_gen_9.return_fidel(phases=phase, dt=dt)
    infid_base9 = 1 - fid_with_leak
    nominal_phase_9 = global_phi   # fixed calibration for every 9-level noise channel below
    # Leakage = physical population left in the mj=1/2 (r') states at the end of the gate (>= 0).
    # The old definition, infid_base9 - infid_4level, went NEGATIVE in the strong-mixing regime
    # because the 9-level-optimized pulse makes the 4-level baseline worse; the leaked population
    # does not.  TO is then the coherent finite-blockade error (what stays in the computational +
    # gate-Rydberg manifold), and TO + leakage = infid_base9 is preserved so the total is unchanged.
    leakage_mj = H_gen_9.leak_population(phases=phase, dt=dt)
    infid_TO1 = infid_base9 - leakage_mj
    TO_1.append(infid_TO1)
    leakage1.append(leakage_mj)

    o_f = build_Oseq(phases=phase, dt=dt, B=blockade_mrad/Omega_Rabi, is_intensity=False)
    o_I = build_Oseq(phases=phase, dt=dt, B=blockade_mrad/Omega_Rabi, is_intensity=True)

    if MEASURED_NOISE:
        # intensity noise: integral of the measured fractional RIN PSD [1/Hz] against I(w).
        omg_r = 2 * np.pi * _frin / 1e6 / Omega_Rabi
        I_r = response_G13_spectrum(o_I, S_haar, omg_r, dt=dt)
        RIN_contribution = float(_trapz(I_r * _Srin, _frin))
    else:
        Ii = response_G13(o_I, S_haar, 0, dt=dt)
        RIN_contribution = Ii * rin_strength     # flat: I(0) * <(dI/I)^2>
    RIN_1photon.append(RIN_contribution)

    if MEASURED_NOISE:
        # laser frequency noise = detuning noise: integral of S_dv [Hz^2/Hz, 319 nm] against I(w)/Omega^2
        omg_v = 2 * np.pi * _fdv / 1e6 / Omega_Rabi
        I_v = response_G13_spectrum(o_f, S_haar, omg_v, dt=dt) / Omega_Rabi ** 2
        v_contribution = float(_trapz(I_v * _Sdv319, _fdv)) / 1e6 / 1e6
    else:
        If_1 = response_G13(o_f, S_haar, 0, dt=dt) / Omega_Rabi ** 2
        v_contribution = If_1 * f_hz_hz2 * f_range / 1e6 / 1e6   # flat: I(0) * 220 Hz^2/Hz * bandwidth
    v_1photon.append(v_contribution)

    # Fluctuating BROADBAND E-field, NO DC bias -> quadratic Stark: delta(t) = 1/2 alpha E(t)^2.
    if efield_fluc_on:
        dnu_rms = 0.5 * alpha_dc * edc_fluc_fast ** 2 * 1e6
        f_hi = 2.0 * efield_range
        fs_E = np.linspace(f_hi / 40, f_hi, 40)
        S_delta = dnu_rms ** 2 / f_hi
        dfE = fs_E[1] - fs_E[0]
        efield_fluc_contribution = 0.0
        for fE in fs_E:
            omg = 2 * np.pi * fE / 1e6 / Omega_Rabi
            I_w = response_G13(o_f, S_haar, omg, dt=dt) / Omega_Rabi ** 2
            efield_fluc_contribution += I_w * S_delta * dfE / 1e6 / 1e6
    else:
        efield_fluc_contribution = 0.0
    efield_fluc_1photon.append(efield_fluc_contribution)

    # Rydberg decay: propagate the nominal pulse with finite lifetime (9-level) and take the
    # fidelity drop from the decay-free baseline, calibrated against the same nominal phase.
    H_decay_9 = LeakageHamiltonians(Omega_Rabi1=Omega_Rabi, fidelity_metric="haar",
                                    leak_scale=EVAL_LEAK_SCALE,
                                    blockade_inf=False, blockade=blockade_mrad,
                                    blockade_31=blockade_31_mrad, blockade_11=blockade_11_mrad,
                                    r_lifetime=R_lifetime, r_lifetime2=R_lifetime,
                                    Delta1=0, Stark1=0, Stark2=0, resolution=resolution,
                                    pulse_time=pulse_time, mj12_split=HF_split)
    decay_fid9, _ = H_decay_9.return_fidel(phases=phase, dt=dt, phase_corrections=nominal_phase_9)
    infids_decay = fid_with_leak - decay_fid9
    decay_1photon.append(infids_decay)

    # --- quasi-static detuning, 9-level, each noise source sampled independently.
    # The E (quadratic Stark) and B (linearized Zeeman) shifts are common to both atoms; the
    # Doppler shift is per-atom (independent velocities).  Every sample is evaluated against the
    # fixed nominal phase, so the mean is a clean fidelity drop from the 9-level baseline.  The
    # leak level's detuning is Delta + mj12_split, handled inside batch_infidelity_9.
    electric_shift = centered_quadratic_stark_shift(
        rng.normal(0, edc_fluc, num_samples), edc_zero, edc_fluc, alpha_dc)
    magnetic_shift = zeeman_slope * rng.normal(0, bdc_fluc, num_samples)
    doppler1, doppler2 = rng.normal(0, doppler_rms, size=(2, num_samples))
    common_shift = electric_shift + magnetic_shift
    detuning_cases = {
        "efield": (electric_shift, None),
        "bfield": (magnetic_shift, None),
        "doppler": (doppler1, doppler2),
        "joint": (common_shift + doppler1, common_shift + doppler2),
    }
    detuning_drop = {
        name: batch_infidelity_9(phase, dt, Omega_Rabi, blockade_mrad, s1, 1.0, 1.0,
                                 HF_split, 10e9, 10e9, blockade_31=blockade_31_mrad,
                                 blockade_11=blockade_11_mrad, metric="haar",
                                 delta2=s2, phase_corrections=nominal_phase_9,
                                 leak_scale=EVAL_LEAK_SCALE) - infid_base9
        for name, (s1, s2) in detuning_cases.items()
    }
    infids_detuning = detuning_drop["joint"].mean()
    infids_detiuning_std = detuning_drop["joint"].std(ddof=1)
    detuning_1photon.append(infids_detuning)
    E_1photon.append(detuning_drop["efield"].mean())
    B_1photon.append(detuning_drop["bfield"].mean())
    doppler_1photon.append(detuning_drop["doppler"].mean())

    # --- motion, 9-level.  The same position sample sets both the blockade (dV) and the Rabi
    # scalings (dOmega), so the TOTAL uses the joint channel; dV and dOmega are reported
    # separately only for the breakdown.  Fixed nominal-phase calibration throughout.
    def _motion(bl, b31, b11, r1, r2):
        return batch_infidelity_9(phase, dt, Omega_Rabi, bl, 0.0, r1, r2, HF_split, 10e9, 10e9,
                                  blockade_31=b31, blockade_11=b11,
                                  metric="haar", phase_corrections=nominal_phase_9,
                                  leak_scale=EVAL_LEAK_SCALE)
    # joint and blockade-only sample ALL blockades (B33 + both mj-pairs) from the same ds; rabi-only
    # pins every blockade at nominal to isolate the beam-intensity (Rabi) fluctuation.
    infids_motion = np.mean(_motion(blockades, blockades_31, blockades_11, rabis1, rabis2)) - infid_base9
    infids_motion_blockade = np.mean(_motion(blockades, blockades_31, blockades_11, 1.0, 1.0)) - infid_base9
    infids_motion_rabi = np.mean(_motion(blockade_mrad, blockade_31_mrad, blockade_11_mrad, rabis1, rabis2)) - infid_base9
    infids_motion_joint1.append(infids_motion)
    infids_motion_blockade1.append(infids_motion_blockade)
    infids_motion_rabi1.append(infids_motion_rabi)

    # Off-resonant / photoionization scattering is NOT modelled; placeholder, not a bound.
    scattering1.append(np.nan)
    total = (infid_TO1 + leakage_mj + infids_motion
             + infids_detuning + v_contribution + RIN_contribution + infids_decay
             + efield_fluc_contribution)
    pulse_records.append(dict(omega_MHz=float(Omega_Rabi / 2 / np.pi),
                              cosine_params=[float(p) for p in phase_params1],
                              total=float(total),
                              phases_rad=[float(p) for p in phase]))
    print('  gate error (9-level):', infid_base9, ' of which leakage:', leakage_mj)
    print('  total error:', total)

v_1photon = np.array(v_1photon)
RIN_1photon = np.array(RIN_1photon)
infids_motion_blockade1 = np.array(infids_motion_blockade1)
infids_motion_rabi1 = np.array(infids_motion_rabi1)
infids_motion_joint1 = np.array(infids_motion_joint1)
E_1photon = np.array(E_1photon)
B_1photon = np.array(B_1photon)
doppler_1photon = np.array(doppler_1photon)
detuning_1photon = np.array(detuning_1photon)
decay_1photon = np.array(decay_1photon)
leakage1 = np.array(leakage1)
TO_1 = np.array(TO_1)
efield_fluc_1photon = np.array(efield_fluc_1photon)

# TO_1 + leakage1 is the 9-level gate error, the baseline subtracted from every other channel,
# so both must be added back here.  The total uses the JOINT motion and JOINT detuning channels
# (dV/dOmega and E/B/doppler are correlated within each group, so they are sampled together, not
# summed); the separated channels are kept only for the breakdown.  Scattering is excluded.
sum_1photon = (TO_1 + leakage1 + v_1photon + RIN_1photon + infids_motion_joint1
               + decay_1photon + detuning_1photon + efield_fluc_1photon)
print('min infid:', min(sum_1photon), '(scattering not included)')

# Time-series phase profile of the OPTIMUM operating point (min-total Omega), kept so the pulse
# shape can be plotted/replayed.  times are dimensionless Omega*t; phases in rad.
_best = int(np.argmin([r['total'] for r in pulse_records]))
optimum_pulse = dict(
    omega_over_2pi_MHz=pulse_records[_best]['omega_MHz'],
    total=pulse_records[_best]['total'],
    pulse_time_OmegaT=float(pulse_time),
    n_cosines=int(N_COSINES),
    times_OmegaT=[float(t) for t in np.linspace(0, pulse_time, resolution)],
    phases_rad=pulse_records[_best]['phases_rad'],
    cosine_params=pulse_records[_best]['cosine_params'],
)
print(f'optimum pulse: Omega/2pi={optimum_pulse["omega_over_2pi_MHz"]:.1f}MHz, '
      f'{resolution}-pt phase profile saved')

fig, ax = plt.subplots(figsize=(7,5))
ax.plot(f_Rabis, v_1photon, c="#4e63ff", linewidth=2, label="$v$")
ax.plot(f_Rabis, RIN_1photon, c="#ff4da6", linewidth=2, label="RIN")
ax.plot(f_Rabis, infids_motion_blockade1, c="#2ecc71", linewidth=2, label="$\delta V$")
ax.plot(f_Rabis, infids_motion_rabi1, linewidth=2, label='$\delta \Omega$')
ax.plot(f_Rabis, decay_1photon, c="#7f8c8d", linewidth=2, label='$\gamma$')
ax.plot(f_Rabis, TO_1, c="#b06ae2", linewidth=2, label='TO')
ax.plot(f_Rabis, sum_1photon, c="k", linewidth=4, label='$\Sigma$')
ax.plot(f_Rabis, leakage1, linewidth=2, label='leakage')
ax.plot(f_Rabis, E_1photon, linewidth=2, label='E')
ax.plot(f_Rabis, efield_fluc_1photon, linewidth=2, linestyle='--', label='E-fluc')
ax.plot(f_Rabis, B_1photon, linewidth=2, label='B')
ax.plot(f_Rabis, doppler_1photon, linewidth=2, label='doppler')
ax.axhline(1e-3, c='k', linestyle=":")
ax.set_ylabel("Infidelity", fontsize=14)
ax.set_xlabel("$\Omega/ 2\pi$ [MHz] ", fontsize=14)
ax.tick_params(labelsize=12)
ax.set_yscale('log')
ax.set_title('$1 \gamma$ gate, 9-level', fontsize=16)
ax.set_ylim([1e-9, 1e-3])
ax.legend(fontsize=14)
if _single_f_rabi is None:
    fig.savefig(os.path.join(result, 'Error_vs_rabi_leakage.pdf'), bbox_inches='tight')


# -----------------------------
# Save config + raw scan data
# -----------------------------
def _to_jsonable(x):
    """Convert numpy/pandas types to JSON-serializable python types."""
    try:
        import numpy as _np
        if isinstance(x, (_np.integer,)):
            return int(x)
        if isinstance(x, (_np.floating,)):
            return float(x)
        if isinstance(x, (_np.ndarray,)):
            return x.tolist()
    except Exception:
        pass
    try:
        import pandas as _pd
        if isinstance(x, (_pd.Timestamp,)):
            return x.isoformat()
    except Exception:
        pass
    return x

config = dict(
    atom_name=atom_name,
    model=('9-level (LeakageHamiltonians) throughout: pulse optimization, motion and detuning'
           if GATE_MODEL == 'leak' else
           '4-level (Hamiltonians, leak decoupled via leak_scale=0): no leakage channel, '
           'HF_split irrelevant'),
    gate_model=GATE_MODEL,
    leak_scale=float(LEAK_SCALE),               # OPTIMIZATION leak scale (0=Hamiltonian design)
    eval_leak_scale=float(EVAL_LEAK_SCALE),     # EVALUATION leak scale (always 1 -> 9-level gate)
    measured_noise=bool(MEASURED_NOISE),        # v & RIN = spectral integral of measured_psd.npz (else flat)
    num_cosines=int(N_COSINES),
    n=int(n), l=l, j=float(j), mj=float(mj),
    atom_d_um=float(atom_d),
    Bz_G=float(Bz),
    pulse_time=float(pulse_time),
    resolution=int(resolution),
    w0_rydberg_um=float(w0_rydberg),
    lambda_rydberg_um=float(lambda_rydberg),
    mj_leak_split_MHz=float(HF_split) / (2 * np.pi) if HF_split is not None else None,
    alpha_dc_MHz_per_Vcm2=float(alpha_dc) if alpha_dc is not None else None,
    T_atom_uK=float(T_atom),
    trap_depth_uK=float(trap_depth),
    lambda_trap_um=float(lambda_trap),
    w0_trap_um=float(w0_trap),
    motion_model=MOTION_MODEL,
    mc_seed=MC_SEED,
    motion_sampling=dict(**motion_state.metadata(),
                         uv_direction_trap_axes=list(UV_DIRECTION_TRAP_AXES),
                         doppler_rms_rad_per_us=float(doppler_rms)),
    sample_mj_blockade=bool(_SAMPLE_MJ_BL),   # mj-pair blockades B31/B11 sampled with ds vs fixed nominal
    edc_fluc_V_per_cm=float(edc_fluc),
    edc_fluc_fast_V_per_cm=float(edc_fluc_fast),
    efield_range_Hz=float(efield_range),
    efield_fluc_on=bool(efield_fluc_on),
    edc_zero_V_per_m=float(edc_zero),
    bdc_fluc_G=float(bdc_fluc),
    num_samples=int(num_samples),
    phase_noise_csv=f_hz_hz2,
    RIN_strength=rin_strength,
    f_Rabi_scan_MHz=dict(start=float(f_Rabis[0]), stop=float(f_Rabis[-1]), num=int(len(f_Rabis))),
    derived=dict(
        blockade_mrad=float(blockade_mrad),
        blockade_MHz=float(blockade_mrad/2/np.pi),
        R_lifetime_us=float(R_lifetime),
    ),
)

raw_fig2 = dict(
    x=dict(name="Omega_over_2pi_MHz", values=_to_jsonable(f_Rabis)),
    y=dict(
        vnoise=_to_jsonable(v_1photon),
        RIN=_to_jsonable(RIN_1photon),
        blockade=_to_jsonable(infids_motion_blockade1),
        efield=_to_jsonable(E_1photon),
        efield_fluc=_to_jsonable(efield_fluc_1photon),
        bfield=_to_jsonable(B_1photon),
        doppler=_to_jsonable(doppler_1photon),
        detuning=_to_jsonable(detuning_1photon),
        rabi=_to_jsonable(infids_motion_rabi1),
        motion_joint=_to_jsonable(infids_motion_joint1),
        decay=_to_jsonable(decay_1photon),
        leakage=_to_jsonable(np.array(leakage1)),
        TO=_to_jsonable(TO_1),
        scattering=None,  # not modelled
        total=_to_jsonable(sum_1photon),
    ),
)

out = dict(
    meta=dict(
        script=os.path.basename(__file__) if '__file__' in globals() else 'budget_1photon_scan_leakage.py',
    ),
    config={k: _to_jsonable(v) for k, v in config.items()},
    raw_fig2=raw_fig2,
    optimum_pulse=optimum_pulse,
    pulse_params_vs_omega=[dict(omega_MHz=r['omega_MHz'], total=r['total'],
                                cosine_params=r['cosine_params']) for r in pulse_records],
)

out_json = (os.path.join(result, f"point_O{_single_f_rabi:g}.json") if _single_f_rabi is not None
            else os.path.join(result, f"scan_1photon_leakage_n{int(n)}_config_and_raw.json"))
with open(out_json, "w") as f:
    json.dump(out, f, indent=2)

print(f"Saved config + raw scan data to: {out_json}")
