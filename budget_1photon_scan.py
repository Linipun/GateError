from budget_monte_carlo import *
import phase_noise #import procData, p0dict_638
from linear_response import build_Oseq, response_G13, isometry_haar_full
import numpy as np
import matplotlib.pyplot as plt
from arc import *
import json
import scipy.optimize as opt

import pandas as pd
import sys
import argparse
import hashlib
from gate_propagation import centered_quadratic_stark_shift, static_noise_fidelities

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


parser = argparse.ArgumentParser(description="Single-photon budget with nominal phase calibration")
parser.add_argument("parameters", help="n,separation_um")
parser.add_argument("--output", default="result")
parser.add_argument("--samples", type=int, default=10000)
parser.add_argument("--resolution", type=int, default=401, help="Grid nodes, including both endpoints")
parser.add_argument("--seed", type=int, default=20261030)
parser.add_argument("--rabis", nargs="+", type=float, default=None, help="Rabi frequencies in MHz")
parser.add_argument("--atomic-config", help="Reuse matching saved polarizability and lifetime")
args = parser.parse_args()
arg = [float(v.strip()) for v in args.parameters.split(',')]
if len(arg) != 2 or not arg[0].is_integer() or arg[1] <= 0:
    parser.error("parameters must be integer n,positive separation_um")
if args.samples < 2 or args.resolution < 3:
    parser.error("Need at least two samples and three time nodes")
result = args.output
os.makedirs(result, exist_ok=True)
rng = np.random.default_rng(args.seed)


#### config #######
atom_name = 'Cs'

l = 1
j = 3/2
mj = 3/2
pulse_time= 7.65 #Omega_Rabi
resolution = args.resolution # N nodes define N-1 midpoint intervals
lambda_rydberg = 0.319 #um
# Effective detuning of the nP3/2 mj=1/2 leakage state from the mj=3/2 gate state, in rad/us.
# Not a hyperfine splitting: a pi-polarised microwave resonantly dresses mj=1/2 with (n+1)S1/2
# mj=1/2 (mj=3/2 is untouched -- S1/2 has no mj=3/2 sublevel) and pushes it out of resonance.
# NOTE this must be the effective detuning Delta_eff = [sum_k |<P|k>|^2 / delta_k^2]^(-1/2)
# over the *dressed* branches k, NOT Omega_mw/2: nP3/2 sits midway between nS and (n+1)S
# (delta_S - delta_P = 0.49), so the microwave is only ~184 MHz from the P->nS transition and
# the dressing is three-level.  Delta_eff = 2pi*1.5 GHz already needs Omega_mw/2pi ~ 2.8 GHz.
# Set to None for the undressed (no-microwave) limit, i.e. bare Zeeman splitting only.
HF_split = 2000*np.pi*2 # rad/us
# HF_split = None

alpha_dc = 700 #MHz (V/cm)^-2
alpha_dc = None

T_atom = 1 #uK
lambda_trap = 1.064 #um
w0_trap = 1.064 #um
edc_fluc = 1e-3 #V/cm
edc_zero = 0 #V/m

bdc_fluc = 1e-3 #G

num_samples = args.samples
rin_strength = 2.5e-5   # <(dI/I)^2>, i.e. (0.005)^2 for 0.5% RMS intensity noise (was 1e-4 = 1%)

f_hz_hz2 = 220
f_range = 1e5 # Hz

efield_fluc_on = False   # add a FLUCTUATING (broadband, no-DC-bias) E-field channel?
edc_fluc_fast  = 12.5e-3   # V/cm, RMS of the broadband E-field noise
efield_range   = 2e6    # Hz, bandwidth of the E-field noise; quadratic Stark -> detuning noise up to 2*efield_range
#### config #######


### parameters ####
n =  int(arg[0])
atom_d = arg[1] #um
Omega_Rabi= 10*2*np.pi  #MHz
Bz = 10 #G
w0_rydberg = 7.5 #um
trap_depth = 1000 #uK
### parameters ####




# phase_noise_csv = "638_20MHz-2-2-2026.csv"
# RIN_csv_path = '319_Intensity_0.442VDC.csv'
# RIN_background_csv_path = 'UV_intensity_background.csv'
# intensity_DC_V = 0.442



f_Rabis = np.asarray(args.rabis if args.rabis is not None else np.linspace(2, 40, 20), dtype=float)
if np.any(f_Rabis <= 0):
    parser.error("Rabi frequencies must be positive")
# f_Rabis = np.array([1.5])


if atom_name == "Rb":
    atom = Rubidium()
elif atom_name == "Cs":
    atom = Caesium()
blockade_mrad = find_blockade_Mrad(atom_name, n, atom_d)
print('Blockade:', blockade_mrad/2/np.pi , 'MHz')

# mj-pair blockades for the leakage model's (3/2,1/2) and (1/2,1/2) double-excitation states.
# Without these the 9-level LeakageHamiltonians would use the (3/2,3/2) value for every pair,
# which is wrong for the asymmetric (1/2-3/2) and (1/2-1/2) branches.  Loaded from
# blockade_12_32.pkl (same as the 9-level leakage scan); falls back to (3/2,3/2) if missing.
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
print(f'  mj-pair blockades: (3/2,1/2)={blockade_31_mrad/2/np.pi:.2f} MHz, '
      f'(1/2,1/2)={blockade_11_mrad/2/np.pi:.2f} MHz')
R_lifetime = atom.getStateLifetime(n=n,l=l,j=j,temperature=300, includeLevelsUpTo=n+20,s=0.5)*1e6
m_atom = atom.mass
if HF_split is None:
    HF_split = (atom.getZeemanEnergyShift(l=1, j=3/2, mj=3/2, magneticFieldBz=Bz/10000)-
                atom.getZeemanEnergyShift(l=1, j=3/2, mj=1/2, magneticFieldBz=Bz/10000))/hbar/1e6
atomic_config_provenance = None
if args.atomic_config:
    atomic_path = Path(args.atomic_config).resolve()
    saved = json.loads(atomic_path.read_text())["config"]
    if (saved["atom_name"] != atom_name or saved["n"] != n
        or saved["Bz_G"] != Bz or saved["atom_d_um"] != atom_d
        or (saved["l"], saved["j"], saved["mj"]) != (l, j, mj)):
        raise ValueError("Saved atomic configuration does not match this operating point")
    alpha_dc = saved["alpha_dc_MHz_per_Vcm2"]
    if not np.isclose(R_lifetime, saved["derived"]["R_lifetime_us"], rtol=1e-4):
        raise ValueError("Saved lifetime does not match current ARC calculation")
    atomic_config_provenance = dict(path=str(atomic_path), sha256=hashlib.sha256(atomic_path.read_bytes()).hexdigest(), current_arc_lifetime_us=float(R_lifetime))
    R_lifetime = saved["derived"]["R_lifetime_us"]
if alpha_dc is None:
    calc = StarkMap(atom)
    calc.defineBasis(n=n, l=1, j=1.5, mj=1.5, nMin=n - 20, nMax=n + 30, maxL=5, Bz=Bz / 10000)
    calc.diagonalise(np.linspace(0, 60, 600))
    alpha_dc = calc.getPolarizability(debugOutput=True)

# phase_noise_data = phase_noise.procData(phase_noise_csv, True, "638nm", range=20e6, p0=phase_noise.p0dict_638)
# label = phase_noise_data[1][1]
# vnoise_data = phase_noise_data[1][0]
# vnoise_fs = []
# vnoise_W = []
# for d in vnoise_data:
#     if d[0] >= 0:
#         vnoise_fs.append(d[0] / 1e6)
#         vnoise_W.append(d[1] * d[0] ** 2)
#
# print('fitted frequency noise')
# vnoise_fs = np.array(vnoise_fs)
# # vnoise_W = np.array(vnoise_W)

# intensity_noise_csv = pd.read_csv(RIN_csv_path, header=None)
# background_noise_csv = pd.read_csv(RIN_background_csv_path, header=None)
# fs_intensity = intensity_noise_csv[0]
# RIN_db = intensity_noise_csv[1]
# fs_background = background_noise_csv[0]
# bg_db = background_noise_csv[1]
# rbw = fs_intensity[1] - fs_intensity[0]
# carrier_p = (intensity_DC_V ** 2 / 50 * 1e3)  # dBm
#
# bg_w = db_to_w(bg_db)
# raw_RIN_w = db_to_w(RIN_db)
# RIN_db_c = w_to_db(np.where((raw_RIN_w - bg_w) < 0, 1e-99, raw_RIN_w - bg_w))
# RIN_dbc = (RIN_db_c - w_to_db(carrier_p) - w_to_db(
#     rbw))  # convert to dBc/Hz= db(W_RIN/W_carrier/Hz) = db(W_RIN)-db(W_carrier)-db(Hz)
#
# RIN_W = db_to_w(RIN_dbc)
# fs_intensity = np.array(fs_intensity)
# RIN_W = np.array(RIN_W)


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
leakage1 = []
scattering1 = []
rabi_1photon = []
efield_fluc_1photon = []
infids_motion_joint1 = []
mc_statistics = []
pulse_records = []

Omega_Rabis = 2 * np.pi * f_Rabis
sigma_r = sigma_r_um(T_atom, trap_depth, w0_trap)
sigma_z = sigma_z_um(T_atom, trap_depth, w0_trap, lambda_trap)
ds, c1, c2, = sample_pair_distances(
    n_samples=num_samples,
    sigma_r=sigma_r,
    sigma_z=sigma_z,
    x_offset=atom_d,
    rng=rng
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
# Doppler width in rad/us for the component along the excitation beam.
doppler_rms = (2 * np.pi / (lambda_rydberg * 1e-6)
               * np.sqrt(kb * (T_atom * 1e-6) / m_atom) / 1e6)

# Linearize the transition's Zeeman shift about Bz. The ground clock state
# is the upper hyperfine level with m_F=0.
b_step_G = 0.01
ground_hz, f_ground, mf_ground = atom.breitRabi(
    atom.groundStateN, 0, 0.5, (Bz + np.array([-b_step_G, b_step_G])) * 1e-4,
)
clock_level = (f_ground == atom.I + 0.5) & (mf_ground == 0)
ground_slope = np.diff(ground_hz[:, clock_level], axis=0).item() / (2 * b_step_G)
rydberg_slope = atom.getZeemanEnergyShift(l=l, j=j, mj=mj, magneticFieldBz=1e-4) / h
zeeman_slope = (rydberg_slope - ground_slope) * 2 * np.pi / 1e6

for Omega_Rabi in Omega_Rabis:
    print('Omega:', Omega_Rabi / 2 / np.pi)
    H_gen1 = Hamiltonians(Omega_Rabi1=Omega_Rabi, fidelity_metric="haar", blockade_inf=False, blockade=blockade_mrad, r_lifetime=R_lifetime,
                          Delta1=0,
                          Stark1=0, Stark2=0, resolution=resolution, r_lifetime2=R_lifetime, pulse_time=pulse_time)
    PhaseGuess = [2 * np.pi * 0.1122, 1.0431, -0.7318, 0]
    time, phase_guess, dt = phase_cosine_generate(*PhaseGuess, H_gen1.pulse_time, H_gen1.resolution)
    # fid_optimize(PhaseGuess, H_gen)
    # H_gen.return_fidel
    fid1, global_phi = H_gen1.return_fidel(phases=phase_guess, dt=dt)
    # print('Infidelity before optimizer:', 1-fid1)
    opt_out = opt.minimize(fun=fid_optimize, x0=PhaseGuess, args=(H_gen1))
    phase_params1 = opt_out.x
    # print(phase_params)
    infid_TO_theory = opt_out.fun
    # print('Infidelity after optimizer:', infid_TO_theory)
    # print('phase parameter', phase_params1)
    H_gen1 = Hamiltonians(Omega_Rabi1=Omega_Rabi, fidelity_metric="haar", blockade_inf=False, blockade=blockade_mrad, r_lifetime=np.inf, Delta1=0,
                          Stark1=0, Stark2=0, resolution=resolution, r_lifetime2=np.inf, pulse_time=pulse_time)
    time, phase, dt = phase_cosine_generate(*phase_params1, H_gen1.pulse_time, H_gen1.resolution)
    fid1, global_phi = H_gen1.return_fidel(phases=phase, dt=dt)
    infid_TO1 = 1 - fid1
    # print(infid_TO1)
    TO_1.append(infid_TO1)
    nominal_phase = global_phi
    pulse_records.append(dict(omega_MHz=float(Omega_Rabi / (2*np.pi)),
                              parameters=phase_params1.tolist(),
                              nominal_phase_correction=[float(nominal_phase.real), float(nominal_phase.imag)],
                              optimizer_success=bool(opt_out.success),
                              optimizer_message=str(opt_out.message),
                              grid_nodes=resolution, intervals=resolution-1,
                              duration_us=float((resolution-1)*dt/Omega_Rabi)))

    o_f = build_Oseq(phases=phase, dt=dt, B=blockade_mrad/Omega_Rabi, is_intensity=False)
    o_I = build_Oseq(phases=phase, dt=dt, B=blockade_mrad/Omega_Rabi, is_intensity=True)
    # vnoise1_contribution = []
    # for i in range(len(vnoise_fs) - 1):
    #     deltaf = vnoise_fs[i + 1] - vnoise_fs[i]
    #     #
    #     If_1 = response_G13(o_f, S_haar, vnoise_fs[i] * 2 * np.pi / Omega_Rabi, dt=dt) / Omega_Rabi ** 2
    #     vnoise1_contribution.append(If_1 * vnoise_W[i] * deltaf / 1e6)
    # v_contribution = np.sum(vnoise1_contribution)
    # v_1photon.append(v_contribution)
    #
    # Inoise1_contribution = []
    # for i in range(len(fs_intensity) - 2):
    #     deltaf = fs_intensity[i + 2] - fs_intensity[i + 1]
    #     Ii = response_G13(o_I, S_haar, fs_intensity[i + 2] * 2 * np.pi / 1e6 / Omega_Rabi, dt=dt)
    #     Inoise1_contribution.append(Ii * RIN_W[i + 2] * deltaf)
    # RIN_contribution = np.sum(Inoise1_contribution)
    # RIN_1photon.append(RIN_contribution)

    # intensity_w = db_to_w(intensity_dbc)
    Ii = response_G13(o_I, S_haar, 0, dt=dt)
    RIN_contribution = Ii * rin_strength
    RIN_1photon.append(RIN_contribution)

    If_1 = response_G13(o_f, S_haar, 0, dt=dt) / Omega_Rabi ** 2
    v_contribution = If_1 * f_hz_hz2 * f_range / 1e6 / 1e6
    v_1photon.append(v_contribution)

    # Fluctuating BROADBAND E-field, NO DC bias -> quadratic Stark: delta(t) = 1/2 alpha E(t)^2.
    # A broadband field (flat up to efield_range) gives a broadband DETUNING noise (up to ~2*efield_range
    # from the frequency doubling). Integrate the detuning response I(omega) over the band, so the result
    # does NOT hinge on a single tone landing on a resonance of I(omega/Omega). Couples through the same
    # detuning operator o_f as the laser frequency noise (both shift the |1>-|r> detuning).
    if efield_fluc_on:
        dnu_rms = 0.5 * alpha_dc * edc_fluc_fast ** 2 * 1e6          # RMS Stark detuning [Hz] from edc_fluc_fast
        f_hi = 2.0 * efield_range                                    # detuning spectrum extends to ~2*bandwidth
        fs_E = np.linspace(f_hi / 40, f_hi, 40)                      # Hz, detuning-frequency grid
        S_delta = dnu_rms ** 2 / f_hi                               # flat detuning PSD [Hz^2/Hz]
        dfE = fs_E[1] - fs_E[0]
        efield_fluc_contribution = 0.0
        for fE in fs_E:
            omg = 2 * np.pi * fE / 1e6 / Omega_Rabi                 # normalized detuning freq  omega/Omega
            I_w = response_G13(o_f, S_haar, omg, dt=dt) / Omega_Rabi ** 2
            efield_fluc_contribution += I_w * S_delta * dfE / 1e6 / 1e6
    else:
        efield_fluc_contribution = 0.0
    efield_fluc_1photon.append(efield_fluc_contribution)


    H_decay = Hamiltonians(Omega_Rabi1=Omega_Rabi, fidelity_metric="haar", blockade_inf=False,
                           blockade=blockade_mrad, r_lifetime=R_lifetime, r_lifetime2=R_lifetime,
                           Delta1=0, Stark1=0, Stark2=0, resolution=resolution, pulse_time=pulse_time)
    decay_fidelity, _ = H_decay.return_fidel(phases=phase, dt=dt, phase_corrections=nominal_phase)
    infids_decay = fid1 - decay_fidelity
    decay_1photon.append(infids_decay)


    electric_shift = centered_quadratic_stark_shift(
        rng.normal(0, edc_fluc, num_samples), edc_zero, edc_fluc, alpha_dc,
    )
    magnetic_shift = zeeman_slope * rng.normal(0, bdc_fluc, num_samples)
    doppler1, doppler2 = rng.normal(0, doppler_rms, size=(2, num_samples))
    common_shift = electric_shift + magnetic_shift
    detuning_cases = {
        "efield": (electric_shift, None),
        "bfield": (magnetic_shift, None),
        "doppler": (doppler1, doppler2),
        "joint": (common_shift + doppler1, common_shift + doppler2),
    }
    detuning_samples = {
        name: fid1 - static_noise_fidelities(
            Omega_Rabi, blockade_mrad, shift1, 1, 1,
            phase, dt, nominal_phase, metric="haar", detuning2=shift2,
        )
        for name, (shift1, shift2) in detuning_cases.items()
    }
    infids_detuning = detuning_samples["joint"].mean()
    detuning_std = detuning_samples["joint"].std(ddof=1)
    detuning_1photon.append(infids_detuning)
    E_1photon.append(detuning_samples["efield"].mean())
    B_1photon.append(detuning_samples["bfield"].mean())
    doppler_1photon.append(detuning_samples["doppler"].mean())

    sampled_blockades = find_blockade_Mrad(atom_name, n, ds)
    infids_s1 = 1 - static_noise_fidelities(
        Omega_Rabi, sampled_blockades, 0, rabis1, rabis2,
        phase, dt, nominal_phase, metric="haar")
    infids_blockade = 1 - static_noise_fidelities(
        Omega_Rabi, sampled_blockades, 0, 1, 1,
        phase, dt, nominal_phase, metric="haar")
    infids_rabi = 1 - static_noise_fidelities(
        Omega_Rabi, blockade_mrad, 0, rabis1, rabis2,
        phase, dt, nominal_phase, metric="haar")
    infids_s1 = np.asarray(infids_s1)
    infids_motion = np.mean(infids_s1) - infid_TO1
    infids_motion_std = infids_s1.std(ddof=1)

    infids_blockade = np.asarray(infids_blockade)
    infids_motion_blockade = np.mean(infids_blockade) - infid_TO1
    infids_motion_blockade_std = infids_blockade.std(ddof=1)

    infids_rabi = np.asarray(infids_rabi)
    infids_motion_rabi = np.mean(infids_rabi) - infid_TO1
    infids_motion_rabi_std = infids_rabi.std(ddof=1)

    infids_motion_joint1.append(infids_motion)
    mc_statistics.append(dict(detuning_sem=float(detuning_std / np.sqrt(num_samples)),
                              motion_joint_sem=float(infids_motion_std / np.sqrt(num_samples)),
                              total_sem=float(np.hypot(detuning_std, infids_motion_std) / np.sqrt(num_samples))))
    infids_motion_rabi1.append(infids_motion_rabi)
    infids_motion_blockade1.append(infids_motion_blockade)
    H_gen1 = LeakageHamiltonians(Omega_Rabi1=Omega_Rabi, fidelity_metric="haar", blockade_inf=False,
    blockade=blockade_mrad, blockade_31=blockade_31_mrad, blockade_11=blockade_11_mrad,
    r_lifetime=np.inf,
                                 Delta1=0,
                                 Stark1=0, Stark2=0, resolution=resolution, r_lifetime2=np.inf,
                                 pulse_time=pulse_time,
                                 mj12_split=HF_split)
    fid_with_leak, global_phi = H_gen1.return_fidel(phases=phase, dt=dt, phase_corrections=nominal_phase)
    leakage_mj = (1 - fid_with_leak) - infid_TO1
    leakage1.append(leakage_mj)

    # Off-resonant / photoionization scattering is NOT modelled; this is a placeholder, not a computed bound.
    scattering1.append(np.nan)
    total = infid_TO1+infids_motion+leakage_mj+infids_detuning+v_contribution+RIN_contribution+infids_decay+efield_fluc_contribution
    print('total error:', total)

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

# TO_1 is the intrinsic finite-blockade error; it is the baseline subtracted from every other
# channel, so it must be added back here. Scattering is not modelled and is excluded.
# efield_fluc_1photon is 0 when efield_fluc_on is False, so it is safe to always include here.
sum_1photon = (TO_1 + v_1photon + RIN_1photon + infids_motion_joint1 + decay_1photon
               + leakage1 + detuning_1photon + efield_fluc_1photon)
print('min infid:', min(sum_1photon), '(scattering not included)')

fig, (ax, bars) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained",
                              gridspec_kw={"width_ratios": [1.25, 1]})
components = {
    "Nominal gate": TO_1, "Frequency noise": v_1photon,
    "Intensity noise": RIN_1photon, "Static detuning": detuning_1photon,
    "Position noise (joint)": infids_motion_joint1, "Decay": decay_1photon,
    "Unwanted-state coupling": leakage1,
}
if efield_fluc_on:
    components["Fast electric field"] = efield_fluc_1photon
colors = plt.get_cmap("tab10").colors
best = int(np.argmin(sum_1photon))
for (label, values), color in zip(components.items(), colors):
    ax.plot(f_Rabis, np.where(values > 0, values, np.nan), label=label, color=color, lw=1.5)
ax.plot(f_Rabis, sum_1photon, label="Modeled total", color="black", lw=2.5)
ax.scatter(f_Rabis[best], sum_1photon[best], color="black", s=28, zorder=5)
ax.axhline(1e-3, color="0.5", ls=":", lw=1)
ax.set(xlabel=r"Rabi frequency $\Omega/2\pi$ (MHz)", ylabel="Average gate infidelity", yscale="log")
ax.grid(alpha=.18, which="both")
ax.legend(fontsize=8, loc="best", frameon=False)
labels = list(components)+["Modeled total"]
values = [float(v[best]) for v in components.values()]+[float(sum_1photon[best])]
bars.barh(labels[::-1], values[::-1], color=[*colors[:len(components)], "black"][::-1])
bars.set(xscale="log", xlabel="Infidelity contribution",
         title=f"Best sampled point: {f_Rabis[best]:g} MHz")
bars.grid(axis="x", alpha=.18, which="both")
fig.suptitle(f"Cs {n}p3/2 | separation {atom_d:g} um | assumed leakage detuning {HF_split/(2*np.pi*1000):g} GHz", fontsize=12)
fig.savefig(os.path.join(result, "n60_gate_budget.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(result, "n60_gate_budget.png"), dpi=180, bbox_inches="tight")
plt.close(fig)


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
    # pandas scalars
    try:
        import pandas as _pd
        if isinstance(x, (_pd.Timestamp,)):
            return x.isoformat()
    except Exception:
        pass
    return x

config = dict(
    atom_name=atom_name,
    n=int(n), l=l, j=float(j), mj=float(mj),
    atom_d_um=float(atom_d),
    Bz_G=float(Bz),
    pulse_time=float(pulse_time),
    resolution=int(resolution),
    w0_rydberg_um=float(w0_rydberg),
    lambda_rydberg_um=float(lambda_rydberg),
    mj_leak_split_MHz=float(HF_split) / (2 * np.pi) if HF_split is not None else None,  # HF_split is rad/us
    alpha_dc_MHz_per_Vcm2=float(alpha_dc) if alpha_dc is not None else None,
    T_atom_uK=float(T_atom),
    trap_depth_uK=float(trap_depth),
    lambda_trap_um=float(lambda_trap),
    w0_trap_um=float(w0_trap),
    edc_fluc_V_per_cm=float(edc_fluc),
    edc_fluc_fast_V_per_cm=float(edc_fluc_fast),
    efield_range_Hz=float(efield_range),
    efield_fluc_on=bool(efield_fluc_on),
    edc_zero_V_per_m=float(edc_zero),
    bdc_fluc_G=float(bdc_fluc),
    num_samples=int(num_samples),
    phase_noise_csv=f_hz_hz2,#str(phase_noise_csv),
    # RIN_csv_path=intensity_dbc,#str(RIN_csv_path),
    # RIN_background_csv_path=intensity_range,#str(RIN_background_csv_path),
    # intensity_DC_V=float(intensity_DC_V),
    RIN_strength=rin_strength,
    RIN_strength_convention="fractional intensity variance",
    frequency_noise_PSD_Hz2_per_Hz=f_hz_hz2,
    frequency_noise_bandwidth_Hz=f_range,
    random_seed=args.seed,
    fidelity_metric="full two-qubit Haar, unconditioned on survival",
    phase_correction="fixed to the nominal no-loss gate at each Rabi frequency",
    phase_convention="upper off-diagonal exp(+i*phase)",
    time_grid="endpoint phase nodes, midpoint Hamiltonians, N-1 intervals",
    response_quadrature="tensor-product trapezoid rule",
    motion_total="joint Rabi and blockade fluctuations",
    static_detuning_model=("shared Gaussian electric and magnetic fields, mean-compensated "
                           "quadratic Stark shift, and independent Doppler shifts"),
    detuning_total="joint propagation with isolated efield, bfield, and doppler diagnostics",
    decay_model="non-Hermitian population loss along the optimized pulse",
    reused_atomic_config=atomic_config_provenance,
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
        script=os.path.basename(__file__) if '__file__' in globals() else 'budget_1photon_scan.py',
    ),
    config={k: _to_jsonable(v) for k, v in config.items()},
    raw_fig2=raw_fig2,
    pulse_records=pulse_records,
    monte_carlo_statistics=mc_statistics,
    total_channels=["TO", "vnoise", "RIN", "motion_joint", "decay", "leakage", "detuning", "efield_fluc"],
    limitations=["Quasi-static field noise assumes one shared electric-field component and a linearized magnetic shift",
                 "Scalar blockade and a single effective leakage level; no full microwave-dressed pair calculation",
                 "Photoionization and trap release not modeled; weak-channel sum, not a combined-noise simulation"],
    source_sha256={name: hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
                   for name in ["budget_1photon_scan.py", "budget_monte_carlo.py", "linear_response.py", "gate_propagation.py"]},
)

out_json = os.path.join(result,f"scan_1photon_n{int(n)}_config_and_raw.json")
with open(out_json, "w") as f:
    json.dump(out, f, indent=2)

print(f"Saved config + raw scan data to: {out_json}")
