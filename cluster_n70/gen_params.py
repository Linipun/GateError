"""Generate params.txt for the n=70, d=2.4 FOUR-CASE cluster run.

Full error budget with FLAT ("ideal") laser noise: RIN = 0.5% (<(dI/I)^2>=2.5e-5) and frequency
noise = 1000 Hz^2/Hz (set via the environment in run.sub, NOT the measured PSDs).

The four cases.  gate_model controls only how the PULSE is OPTIMIZED; the gate is ALWAYS
EVALUATED in the full 9-level LeakageHamiltonian, so leakage is quantified in every case:
  noleak = optimize with the plain 4-level Hamiltonian  -> "4-level design, leakage quantified"
  leak   = optimize leak-aware vs the 9-level Leakage H  -> "9-level"
crossed with {shiftout HF=200 MHz, no-shiftout HF=None (bare -18.7 MHz mj Zeeman)}:

  1. noleak, HF=0    : 4-level design, NO shiftout
  2. noleak, HF=200  : 4-level design, shiftout
  3. leak,   HF=200  : 9-level,        shiftout
  4. leak,   HF=0    : 9-level,        NO shiftout

noleak optimizes the SAME pulse regardless of HF (the leak is decoupled during optimization);
only the 9-level EVALUATION sees HF, so cases 1 and 2 differ only in the quantified leakage.

Each line:  GATE_MODEL  N_cosines  HF_MHz  pulse_time  f_Rabi_MHz   (HF_MHz=0 -> no shiftout)
"""
import os
import numpy as np

CASES = [                       # (gate_model, N_cosines, HF_MHz, pulse_time)
    ("noleak", 1, 0,   7.65),   # 4-level design (1-cosine, T=7.65), no shiftout
    ("noleak", 1, 200, 7.65),   # 4-level design, shiftout
    ("leak",   6, 200, 9),      # 9-level leak-aware (N=6), shiftout    (n70 d2.4 scan: formed T>7.75; total ~2.4e-4 @ O~18)
    ("leak",   6, 0,   9),      # 9-level leak-aware (N=6), no shiftout (n70 d2.4 scan: formed T>7.75; total ~2.5e-4 @ O~14)
]
F_RABIS = np.linspace(2, 30, 20)            # Omega/2pi [MHz]; n70 d2.4 usable plateau ~10-22 (B=238), total-opt Omega~14-18
# The 4-level (noleak) design WITHOUT shiftout is only viable at LOW Rabi: the leak mj=1/2 state
# sits at the bare -18.7 MHz Zeeman splitting, so the drive must stay well below it or it crosses
# the leak resonance.  Scan that one case over 0.5-2.0 MHz instead.
F_RABIS_4LVL_NOSHIFT = np.linspace(0.5, 2.0, 20)

def _rabi_range(gm, HF):
    return F_RABIS_4LVL_NOSHIFT if (gm == "noleak" and HF == 0) else F_RABIS

_here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_here, "params.txt"), "w") as f:
    for gm, N, HF, T in CASES:
        for fr in _rabi_range(gm, HF):
            f.write(f"{gm} {N} {HF} {T:g} {fr:g}\n")
_total = sum(len(_rabi_range(gm, HF)) for gm, N, HF, T in CASES)
print(f"wrote {os.path.join(_here, 'params.txt')}: {len(CASES)} cases, {_total} jobs "
      f"(4-level no-shiftout Rabi {F_RABIS_4LVL_NOSHIFT[0]:g}-{F_RABIS_4LVL_NOSHIFT[-1]:g} MHz; "
      f"others {F_RABIS[0]:g}-{F_RABIS[-1]:g} MHz)")
