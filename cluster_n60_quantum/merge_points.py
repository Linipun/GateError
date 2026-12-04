"""Merge the per-point cluster outputs (result_*/point_O*.json) for the n=60 d=2.5 four-case QUANTUM-THERMAL
flat-noise run into one JSON: channels-vs-Omega + best operating point + the optimum pulse
profile, per case.  Run from the repo root after all HTCondor jobs finish:
    python cluster_n60d22/merge_points.py
"""
import json, glob, os, math
import numpy as np

CASES = {   # label -> result dir (matches gen_params.py CASES + the scan's auto-tag)
    "4level_noshiftout": "result_cos1_hfnone_d2.5_T7.65_noleak_quantum_thermal",   # noleak, HF=0
    "4level_shiftout":   "result_cos1_hf470_d2.5_T7.65_noleak_quantum_thermal",    # noleak, HF=470
    "9level_shiftout":   "result_cos6_hf470_d2.5_T9_quantum_thermal",              # leak,   HF=470  (N6 T9)
    "9level_noshiftout": "result_cos6_hfnone_d2.5_T9_quantum_thermal",             # leak,   HF=0    (N6 T9)
}
CH = ["TO", "leakage", "blockade", "rabi", "motion_joint", "detuning", "efield", "bfield",
      "doppler", "efield_fluc", "vnoise", "RIN", "decay", "total"]
OUT = "noisy_budget_n60d25_quantum_thermal.json"


def sig(x, n=4):
    if x is None:
        return None
    x = float(x)
    if x == 0 or not np.isfinite(x):
        return 0.0 if x == 0 else None
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


out_cases, omega_axis = {}, None
for label, d in CASES.items():
    pts = sorted(glob.glob(os.path.join(d, "point_O*.json")))
    if not pts:
        print(f"[warn] no points for {label} ({d}/)"); continue
    rows = []
    for p in pts:
        j = json.load(open(p))
        y = j["raw_fig2"]["y"]
        om = float(j["raw_fig2"]["x"]["values"][0])
        rows.append((om, {k: (np.asarray(y[k], float)[0] if (k in y and y[k] is not None) else None)
                          for k in CH}, j.get("optimum_pulse"), j["config"]))
    rows.sort(key=lambda r: r[0])
    omg = [r[0] for r in rows]
    if omega_axis is None:
        omega_axis = omg
    tot = np.array([r[1]["total"] for r in rows], float)
    ib = int(np.nanargmin(tot))
    cfg = rows[0][3]
    out_cases[label] = {
        "dir": d,
        "gate_model": cfg.get("gate_model"),
        "leak_scale_opt": cfg.get("leak_scale"),
        "eval_leak_scale": cfg.get("eval_leak_scale"),
        "measured_noise": cfg.get("measured_noise"),
        "n_cosines": cfg.get("num_cosines"),
        "pulse_time": cfg.get("pulse_time"),
        "leak_splitting_MHz": cfg.get("mj_leak_split_MHz"),
        "f_hz_hz2_flat": cfg.get("phase_noise_csv"),
        "RIN_strength": cfg.get("RIN_strength"),
        "blockade_MHz": round(cfg["derived"]["blockade_MHz"], 1),
        "num_samples": cfg.get("num_samples"),
        "n_points": len(rows),
        "best_operating_point": {"Omega_over_2pi_MHz": omg[ib], "total": sig(tot[ib]),
                                 "channels": {k: sig(rows[ib][1][k]) for k in CH if k != "total"}},
        "channels_vs_Omega": {k: [sig(r[1][k]) for r in rows] for k in CH},
        "optimum_pulse": rows[ib][2],
    }
    print(f"{label:20} {len(rows)} pts | best {tot[ib]:.3e} @ Omega={omg[ib]:.0f} "
          f"(gate_model={cfg.get('gate_model')}, HF={cfg.get('mj_leak_split_MHz')})")

json.dump({
    "description": ("Cs n=60 CZ, d=2.5um, haar, blockade position sampling ON, FULL budget with FLAT laser noise and QUANTUM-THERMAL motion "
                    "(RIN 0.5%, frequency 1000 Hz^2/Hz). Four cases: {4-level design / 9-level "
                    "leak-aware} x {shiftout HF=470 / no-shiftout HF=None}. noleak = optimize "
                    "4-level Hamiltonian, evaluate+quantify leakage 9-level."),
    "Omega_over_2pi_MHz": omega_axis,
    "cases": out_cases,
}, open(OUT, "w"), indent=2)
print("wrote", OUT)
