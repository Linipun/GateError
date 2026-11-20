# Cluster: Cs n=70, d=2.4 µm — four cases, flat laser noise

Full error budget with **flat ("ideal") laser noise** — RIN = 0.5 % and frequency noise =
**1000 Hz²/Hz** (set per job via the environment, *not* the measured `measured_psd.npz` PSDs).
**Four cases × 20 Rabi points = 80 HTCondor jobs.**

n=70 analogue of `cluster_n60d22`. Shiftout is **200 MHz** here (the microwave-dressed leak split
achievable at n=70), vs 470 MHz at n=60.

## Why d = 2.4 µm

n=70 Cs nP₃/₂ is Förster-dense in 2–3.5 µm: the gate blockade has sharp dips at **d=2.5 µm**
(99 MHz) and **2.8 µm** (27 MHz), and the leak pairs dip at 2.2 / 3.0 µm. d = 2.4 µm is the
strongest point clear of a resonance — **gate B ≈ 238 MHz** (4× the n=60 d=2.5 study), leak pairs
B(3/2,1/2) ≈ 413 MHz, B(1/2,1/2) ≈ 407 MHz. The slope is steep there (~40 % blockade swing over
±1σ atom motion, with the 2.5 µm dip ~1σ out), which the **blockade position sampling** captures.
See `n70_blockade_vs_d.png`. Note: the pair-interaction table may be basis-unconverged below
~3.5 µm, so exact dip positions could shift on a converged recompute.

## The four cases

`gate_model` controls only how the **pulse is optimized**; the gate is **always evaluated in the
full 9-level LeakageHamiltonian**, so leakage is quantified in every case.

| label | gate_model | HF | meaning |
|---|---|---|---|
| `4level_noshiftout` | noleak | None | optimize 4-level Hamiltonian, no shiftout (bare −18.7 MHz leak), leakage quantified |
| `4level_shiftout`   | noleak | 200  | optimize 4-level Hamiltonian, leak dressed to 200 MHz |
| `9level_shiftout`   | leak   | 200  | leak-aware 9-level CRAB, shiftout |
| `9level_noshiftout` | leak   | None | leak-aware 9-level CRAB, no shiftout |

noleak optimizes the **same** pulse regardless of HF (leak decoupled during optimization); only
the 9-level evaluation sees HF, so cases 1 and 2 differ only in the quantified leakage.

Pulse: noleak = 1-cosine, T = 7.65. **leak = N=6, T=9** — set from the n=70 d=2.4 (N,T) scan: the
gate forms at T≈7.75 (coherent scan), and the no-decay floor is shallow across N=4–6 / T=8–10 (all
~7–9e-5, **motion + detuning limited; leakage negligible** at this strong blockade). True total-min
over Ω ≈ 2.4–2.5e-4 at the optimum Ω≈14–18 — a clean minimum, unlike the n=60 blockade-violation case.

## Run it

```bash
cd <repo>                                    # GateErrorSim root (shared FS, ARC importable)
python cluster_n70/gen_params.py             # -> cluster_n70/params.txt (80 lines)
mkdir -p cluster_n70/logs

# EDIT run.sub: set initialdir and the LEAKAGE_REPO path (two /ABSOLUTE/PATH lines).

# PRE-WARM the ARC cache ONCE (populates the dipole-DB so the 80 jobs only READ it):
python budget_1photon_scan_leakage.py "70, 2.4, 1, 0, 1000, 7.65, 20" noleak
rm -rf result_cos1_hfnone_d2.4_T7.65_noleak/point_O20.json

condor_submit cluster_n70/run.sub            # 80 jobs
# ... wait for all to finish (condor_q) ...
python cluster_n70/merge_points.py           # -> noisy_budget_n70d24_flatnoise.json
```

**`params.txt` is generated and untracked** — always re-run `gen_params.py` after editing CASES,
or the submit uses a stale file (this is exactly how the n=60 run went out with the wrong N/T).

## Flat laser noise (how it's set)

`run.sub` passes three env vars that `budget_1photon_scan_leakage.py` reads:
- `BUDGET_MEASURED_NOISE=0` — use the flat `f_hz_hz2` / `rin_strength`, **not** `measured_psd.npz`.
- `BUDGET_F_HZ_HZ2=1000` — flat frequency-noise PSD [Hz²/Hz].
- `BUDGET_RIN_STRENGTH=2.5e-5` — ⟨(δI/I)²⟩ = (0.5 %)².
- `BUDGET_SAMPLE_MJ_BLOCKADE=1` — sample the mj-pair leak blockades with the thermal distance.

## Resources per job

- **Memory:** ≈ 1.5–2 GB (propagation chunk); `request_memory = 3 GB` for headroom.
- **CPU:** 1 core (thread-pinned via OMP/OPENBLAS/MKL=1 in `run_point.sh`).
- **Samples:** 1e6 per point (the `1000000` in `run.sub`'s `arguments`).

## Notes

- Each job writes `result_cos<N>_hf<tag>_d2.4_T<T>[_noleak]/point_O<f_Rabi>.json`.
- The four cases land in four distinct result dirs (two `_noleak`, two not), so they do not clobber.
- `max_retries = 3` auto-requeues a job that trips a transient ARC SQLite lock despite the pre-warm.
- The strong blockade (238 MHz, 4× n=60) lets Ω run to ~14–18 (vs ~6 at n=60) — `F_RABIS` = 2–30 MHz
  spans the usable plateau (~10–22, total ~2.5e-4) and the blockade-violation rise above ~22. Note the
  HF=0 leak case is further capped near Ω≈18 where the drive crosses the bare −18.7 MHz leak.
