# Cluster: Cs n=60, d=2.5 µm — four cases, flat noise, QUANTUM-THERMAL motion

The `cluster_n60d22` run (n=60, d=2.5 µm, flat laser noise, 4 cases × 20 Ω = 80 jobs) **with the
atomic motion drawn from the quantum thermal harmonic-oscillator distribution** instead of the
classical Gaussian. This is the *only* change from `cluster_n60d22` — same cases, pulses, blockade
sampling, laser noise — so the two merged JSONs are a clean classical-vs-quantum comparison.

## What "quantum thermal" means here

Per-axis the trap is a harmonic oscillator (ω_r² = 4U₀/m w₀², ω_z² = 2U₀/m z_R²). The classical
model sets the mean energy per mode to k_BT; the quantum thermal model uses
**E = (ħω/2)·coth(ħω/2k_BT)** — the Bose occupation *plus zero-point motion* — and keeps the
position/velocity marginals Gaussian (the positive thermal Wigner width). It is an initial-state
**width** correction (Robicheaux/Graham/Saffman, PRA 103, 022424, App. C), not full quantum
motional propagation. The correction is largest when ħω ≳ k_BT, i.e. at **low temperature**.

This run uses the scan default **T_atom = 1 µK** (as `cluster_n60d22` did), where the zero-point
term matters most. Override with `BUDGET_T_ATOM_UK` if you want a different temperature.

## Scan file

Jobs call **`budget_1photon_scan_leakage_quantum.py`** — a copy of `budget_1photon_scan_leakage.py`
whose only change is that `BUDGET_MOTION_MODEL` defaults to `quantum_thermal` (the width machinery
lives in `thermal_motion.py`, shared with the main scan). `run.sub` also sets
`BUDGET_MOTION_MODEL=quantum_thermal` explicitly and a fixed **`BUDGET_MC_SEED=20261203`** so the
motion/detuning draws are reproducible and paired across Ω. Every quantum run auto-appends
`_quantum_thermal` to its result dir, so it can never silently overwrite a classical result.

## The four cases (same as cluster_n60d22)

| label | gate_model | HF | result dir |
|---|---|---|---|
| `4level_noshiftout` | noleak | None | `result_cos1_hfnone_d2.5_T7.65_noleak_quantum_thermal` |
| `4level_shiftout`   | noleak | 470  | `result_cos1_hf470_d2.5_T7.65_noleak_quantum_thermal` |
| `9level_shiftout`   | leak   | 470  | `result_cos6_hf470_d2.5_T9_quantum_thermal` |
| `9level_noshiftout` | leak   | None | `result_cos6_hfnone_d2.5_T9_quantum_thermal` |

noleak = 1-cosine T=7.65; leak = 6-cosine T=9. Ω sweep 2–20 MHz (4-level no-shift at 0.5–2.0).

## Run it

```bash
cd <repo>                                    # GateErrorSim root (shared FS, ARC importable)
python cluster_n60_quantum/gen_params.py     # -> cluster_n60_quantum/params.txt (80 lines)
mkdir -p cluster_n60_quantum/logs

# EDIT run.sub: set initialdir and the LEAKAGE_REPO path (two /ABSOLUTE/PATH lines).

# PRE-WARM the ARC cache ONCE (populates the dipole-DB so the 80 jobs only READ it):
python budget_1photon_scan_leakage_quantum.py "60, 2.5, 1, 0, 1000, 7.65, 20" noleak
rm -rf result_cos1_hfnone_d2.5_T7.65_noleak_quantum_thermal/point_O20.json

condor_submit cluster_n60_quantum/run.sub    # 80 jobs
# ... wait (condor_q) ...
python cluster_n60_quantum/merge_points.py   # -> noisy_budget_n60d25_quantum_thermal.json
```

**`params.txt` is generated and untracked** — re-run `gen_params.py` after any CASES edit, or the
submit uses a stale file.

## Notes

- Compare to `noisy_budget_n60d25_flatnoise.json` (the classical `cluster_n60d22` merge) to isolate
  the quantum-motion effect — identical in every other respect.
- `thermal_motion.py` must be importable at the repo root (it is), alongside the quantum scan copy.
- The saved config records `motion_model`, `mc_seed`, and `motion_sampling` (trap frequencies,
  directional effective temperatures, position/velocity RMS widths, UV direction, Doppler RMS).
- Keep `budget_1photon_scan_leakage_quantum.py` in sync with the main scan — it is a one-line copy
  (motion-model default) and does not track later edits to the original automatically.
