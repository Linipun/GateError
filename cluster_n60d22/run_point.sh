#!/bin/bash
# One (case, Rabi) point of the n=60 d=2.2 four-case flat-noise run.
#   $1 = scan argv string:  "60, 2.2, N, HF_MHz, num_samples, pulse_time, f_Rabi_MHz"
#   $2 = gate_model:        "noleak" (4-level design) or "leak" (9-level leak-aware)
# Flat laser noise is passed through the environment by run.sub:
#   BUDGET_MEASURED_NOISE=0  (use flat f_hz_hz2/rin, NOT measured_psd.npz)
#   BUDGET_F_HZ_HZ2=1000     (frequency-noise PSD, Hz^2/Hz)
#   BUDGET_RIN_STRENGTH=2.5e-5   (<(dI/I)^2> = 0.5% RMS)
# The scan writes  result_cos<N>_hf<tag>_d2.2_T<T>[_noleak]/point_O<f_Rabi>.json .
#
# A 0-30 s random startup delay desyncs ARC's SQLite access when many jobs launch together
# (belt-and-suspenders on top of the one-time pre-warm in the README).
set -e
sleep $(( RANDOM % 30 ))
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "${LEAKAGE_REPO:-$PWD}"
exec python3 budget_1photon_scan_leakage.py "$1" "$2"
