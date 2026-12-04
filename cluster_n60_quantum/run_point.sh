#!/bin/bash
# One (case, Rabi) point of the n=60 d=2.5 four-case flat-noise QUANTUM-THERMAL run.
#
# Args are passed as SEPARATE tokens (NOT a comma-string: HTCondor mangles commas/quotes):
#   $1 = gate_model  ("noleak" = 4-level design, or "leak" = 9-level leak-aware)
#   $2 = N_cosines   $3 = HF_MHz   $4 = pulse_time   $5 = f_Rabi_MHz   $6 = num_samples
# The wrapper assembles the scan's single comma argv string "n, d, N, HF, SAMPLES, T, f_Rabi"
# and passes gate_model as the 2nd CLI arg.
#
# Flat laser noise is set by run.sub's environment:
#   BUDGET_MEASURED_NOISE=0  BUDGET_F_HZ_HZ2=1000  BUDGET_RIN_STRENGTH=2.5e-5  BUDGET_MOTION_MODEL=quantum_thermal
# The scan writes  result_cos<N>_hf<tag>_d2.5_T<T>[_noleak]_quantum_thermal/point_O<f_Rabi>.json .
#
# A 0-30 s random startup delay desyncs ARC's SQLite access when many jobs launch together.
set -e
sleep $(( RANDOM % 30 ))
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "${LEAKAGE_REPO:-$PWD}"
exec python3 budget_1photon_scan_leakage_quantum.py "60, 2.5, $2, $3, $6, $4, $5" "$1"
