"""Generate params.txt for the n=60, d=2.2 FOUR-CASE cluster run.

Full error budget with FLAT ("ideal") laser noise: RIN = 0.5% (<(dI/I)^2>=2.5e-5) and frequency
noise = 1000 Hz^2/Hz (set via the environment in run.sub, NOT the measured PSDs).

The four cases.  gate_model controls only how the PULSE is OPTIMIZED; the gate is ALWAYS
EVALUATED in the full 9-level LeakageHamiltonian, so leakage is quantified in every case:
  noleak = optimize with the plain 4-level Hamiltonian  -> "4-level design, leakage quantified"
  leak   = optimize leak-aware vs the 9-level Leakage H  -> "9-level"
crossed with {shiftout HF=470 MHz, no-shiftout HF=None (bare -18.7 MHz mj Zeeman)}:

  1. noleak, HF=0    : 4-level design, NO shiftout
  2. noleak, HF=470  : 4-level design, shiftout
  3. leak,   HF=470  : 9-level,        shiftout
  4. leak,   HF=0    : 9-level,        NO shiftout

noleak optimizes the SAME pulse regardless of HF (the leak is decoupled during optimization);
only the 9-level EVALUATION sees HF, so cases 1 and 2 differ only in the quantified leakage.

Each line:  GATE_MODEL  N_cosines  HF_MHz  pulse_time  f_Rabi_MHz   (HF_MHz=0 -> no shiftout)
"""
import os
import numpy as np

CASES = [                       # (gate_model, N_cosines, HF_MHz, pulse_time)
    ("noleak", 1, 0,   7.65),   # 4-level design (1-cosine, T=7.65), no shiftout
    ("noleak", 1, 470, 7.65),   # 4-level design, shiftout
    ("leak",   4, 470, 9.17),   # 9-level leak-aware (N=4), shiftout  (T* from the T-scan)
    ("leak",   4, 0,   12.2),   # 9-level leak-aware, no shiftout     (T* from the T-scan)
]
F_RABIS = np.linspace(2, 40, 20)   # Omega/2pi [MHz]

_here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_here, "params.txt"), "w") as f:
    for gm, N, HF, T in CASES:
        for fr in F_RABIS:
            f.write(f"{gm} {N} {HF} {T:g} {fr:g}\n")
print(f"wrote {os.path.join(_here, 'params.txt')}: "
      f"{len(CASES)} cases x {len(F_RABIS)} Rabi = {len(CASES) * len(F_RABIS)} jobs")
