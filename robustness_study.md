# Robustness of microwave "shiftout" vs bare Zeeman for the Cs nP₃/₂ CZ gate

*Cs n=60, d = 2.2 µm, single-photon (319 nm) Rydberg CZ gate, 9-level leakage model. 2026-11-12.*

## Motivation

The gate drives the clock qubit to the Rydberg **gate state** nP₃/₂ mⱼ=3/2. The nearby
nP₃/₂ mⱼ=1/2 **leak state** is also weakly driven (Clebsch–Gordan ratio Ω/√3) and sits, in a
10 G field, at the bare Zeeman offset **−18.7 MHz below** the gate state (gⱼ = 4/3 > 0, so
mⱼ=1/2 is lower). This is *near-resonant* with the gate Rabi frequency (Ω/2π ≈ 16 MHz).

A π-polarised microwave can dress mⱼ=1/2 with (n+1)S₁/₂ and push it **far off-resonance**
(~470 MHz, the "shiftout"). The question: does shiftout actually improve the gate, and if so
**how** — a lower error floor, or better robustness?

A straightforward budget comparison (correct leak sign, decay-off pulse optimization) gave
no-shiftout ≈ 5.3e-4 vs shiftout ≈ 3.4e-4 (≈1.6× worse). But that used an under-optimized
no-shiftout pulse. Re-optimizing (N=6 cosines, short T) pulled no-shiftout down to **3.5e-4**,
matching shiftout — so the 1.6× is **not** a fixed floor. That raised the real question, tested
here: is no-shiftout *reliably* that good, or only for a lucky pulse?

## Test

For each case — **shiftout** (leak detuning mⱼ₁₂ = +470 MHz) and **no-shiftout** (mⱼ₁₂ =
−18.7 MHz, the correct bare-Zeeman sign) — at a single fixed operating point:

- **Phase ansatz:** 6-cosine CRAB, φ(t) = γt + Σₖ Aₖ cos(t fₖ − oₖ) (19 parameters).
- **Pulse time** T = Ω·T_gate = 9.17, **Ω/2π = 16 MHz**, resolution 200.
- **30 random initializations** of the 19 parameters (same distribution as the budget scan's
  optimizer restarts), each optimized by BFGS against the **decay-off coherent infidelity**
  (the nominal gate — decay is a fixed γ·t loss the pulse cannot shape, so it is excluded from
  the objective and added back as a channel).
- An init is **"valid"** if it converges to a real CZ (coherent base infidelity < 1×10⁻⁴).
- For every valid gate, evaluate the budget at that operating point: **motion** channel
  (blockade δV + Rabi δΩ over 3000 atom-position samples), **decay**, and
  **total = base + motion + decay**.

Everything is identical between the two cases **except the leak detuning**, so any difference in
the spread is attributable to where the leak sits relative to Ω.

## Results

| metric | shiftout (+470 MHz) | no-shiftout (−18.7 MHz) |
|---|---|---|
| random inits → **valid CZ** | **28 / 30 (93 %)** | **7 / 30 (23 %)** |
| total infidelity — best | 2.92e-4 | 3.18e-4 |
| total infidelity — **median** | **3.65e-4** | **5.89e-4** |
| total infidelity — max | 1.18e-3 | 6.49e-4 |
| motion channel — median | 1.18e-4 | 3.76e-4 |

Additionally, sweeping the operating point Ω/2π while holding the (warm-started) pulse: the
**shiftout** total is a smooth bowl (minimum 3.36e-4), whereas **no-shiftout** is erratic —
only Ω/2π = 14–16 MHz give ~3.5–4.6e-4, while Ω = 12/18/20 blow up to 1.5–3.0×10⁻³ (the pulse
fails to null the near-resonant leak there).

Reference points (warm-started full sweeps, 5000 samples): shiftout **3.36e-4**, best optimized
no-shiftout **3.53e-4**, no-leak ideal **3.12e-4**.

## Interpretation

- **Same best-case floor (~3.4e-4).** With the right pulse, the undressed gate matches the
  dressed one. The earlier 1.6× "penalty" was under-optimization, not physics.
- **No-shiftout is fragile on two independent counts:**
  1. **Hostile optimization landscape** — only 23 % of random starts find *any* valid gate
     (vs 93 % dressed). Nulling a near-resonant leak is a narrow target.
  2. **Pulse-dependent motion** — even among valid gates, the blockade-fluctuation sensitivity
     (motion channel) is ~3× higher on average, and varies widely. Near the leak resonance the
     gate is intrinsically blockade-sensitive, and the nominal-infidelity optimizer does not
     control that sensitivity, so you get a low-motion pulse only by luck.
- **Shiftout removes both.** With the leak at 470 MHz ≫ Ω it is barely populated regardless of
  the pulse, so almost any pulse is near-optimal, over a wide Ω range.

## Conclusion

**The value of microwave shiftout is robustness, not a lower error floor.** The dressed and
undressed gates share the same ~3.4e-4 best case, but the dressed gate reaches it with almost
any pulse and over a broad operating window, while the undressed gate reaches it only by landing
on exactly the right pulse *and* operating point — a needle in a haystack (23 % vs 93 % of
random inits, median 5.9e-4 vs 3.6e-4). In a real device with pulse-calibration drift and
operating-point uncertainty, the dressed gate is far more dependable.

## Files

- `robustness_histograms.png` — distributions of total and motion for the two cases.
- `robustness_raw_data.csv` — every valid-gate init (case, total, motion, base, decay).
- `robustness_data.npz` — the same raw arrays (numpy).
- `robustness_study.py` — the script that produced the data.
