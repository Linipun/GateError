# Cluster: Cs n=60, d=2.2 µm — four cases, flat laser noise

Full error budget with **flat ("ideal") laser noise** — RIN = 0.5 % and frequency noise =
**1000 Hz²/Hz** (set per job via the environment, *not* the measured `measured_psd.npz` PSDs).
**Four cases × 20 Rabi points = 80 HTCondor jobs.**

## The four cases

`gate_model` controls only how the **pulse is optimized**; the gate is **always evaluated in the
full 9-level LeakageHamiltonian**, so leakage is quantified in every case.

| label | gate_model | HF | meaning |
|---|---|---|---|
| `4level_noshiftout` | noleak | None | optimize 4-level Hamiltonian, no shiftout (bare −18.7 MHz leak), leakage quantified |
| `4level_shiftout`   | noleak | 470  | optimize 4-level Hamiltonian, leak dressed to 470 MHz |
| `9level_shiftout`   | leak   | 470  | leak-aware 9-level CRAB, shiftout |
| `9level_noshiftout` | leak   | None | leak-aware 9-level CRAB, no shiftout |

noleak optimizes the **same** pulse regardless of HF (leak decoupled during optimization); only
the 9-level evaluation sees HF, so cases 1 and 2 differ only in the quantified leakage.

Pulse: noleak = 1-cosine, T = 7.65; leak = 4-cosine, T = 9.17 (shiftout) / 12.2 (no-shiftout),
the converged pulse times from the T-scan.

## Run it

```bash
cd <repo>                                    # GateErrorSim root (shared FS, ARC importable)
python cluster_n60d22/gen_params.py          # -> cluster_n60d22/params.txt (80 lines)
mkdir -p cluster_n60d22/logs

# EDIT run.sub: set initialdir and the LEAKAGE_REPO path (two /ABSOLUTE/PATH lines).

# PRE-WARM the ARC cache ONCE (populates the dipole-DB so the 80 jobs only READ it):
python budget_1photon_scan_leakage.py "60, 2.2, 1, 0, 1000, 7.65, 20" noleak
rm -rf result_cos1_hfnone_d2.2_T7.65_noleak/point_O20.json

condor_submit cluster_n60d22/run.sub         # 80 jobs
# ... wait for all to finish (condor_q) ...
python cluster_n60d22/merge_points.py        # -> noisy_budget_n60d22_flatnoise.json
```

## Flat laser noise (how it's set)

`run.sub` passes three env vars that `budget_1photon_scan_leakage.py` reads:
- `BUDGET_MEASURED_NOISE=0` — use the flat `f_hz_hz2` / `rin_strength`, **not** `measured_psd.npz`.
- `BUDGET_F_HZ_HZ2=1000` — flat frequency-noise PSD [Hz²/Hz].
- `BUDGET_RIN_STRENGTH=2.5e-5` — ⟨(δI/I)²⟩ = (0.5 %)².

Change these in `run.sub`'s `environment` line to sweep the laser-noise level.

## Resources per job

- **Memory:** ≈ 1.5–2 GB (100 k-sample propagation chunk); `request_memory = 3 GB` for headroom.
- **CPU:** 1 core (thread-pinned via OMP/OPENBLAS/MKL=1 in `run_point.sh`).
- **Samples:** 1e6 per point (edit the `1000000` in `run.sub`'s `arguments`; ~1.9 h/pt at res 200,
  SEM ~1e-7 — far below every channel). Bump to 1e7 only if you need SEM 3e-8.

## Notes

- Each job writes `result_cos<N>_hf<tag>_d2.2_T<T>[_noleak]/point_O<f_Rabi>.json`.
- The four cases land in four distinct result dirs (two `_noleak`, two not), so they do not clobber.
- `max_retries = 3` auto-requeues a job that trips a transient ARC SQLite lock despite the pre-warm.
- `getenv = true` assumes the repo + ARC are on the execute nodes. If jobs are isolated, add
  `transfer_input_files` for the repo `.py` modules + `*.pkl` + `measured_psd.npz` + the ARC data.
