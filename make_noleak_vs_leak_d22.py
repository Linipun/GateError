"""Combine the three d=2.2 noisy budgets — Hamiltonian (no-leak) vs LeakageHamiltonian (leak)
w/ & w/o shiftout — into one comparison JSON + a total-vs-Omega plot.

Each case is a full-sweep run of budget_1photon_scan_leakage.py:
  noleak       : gate_model=noleak (leak_scale=0), 1-cosine, T=7.65   (HF-independent)
  leak_shiftout: gate_model=leak,  HF=470, N-cosine, T=T_opt(470)
  leak_noshift : gate_model=leak,  HF=None, N-cosine, T=T_opt(None)

Usage:  python make_noleak_vs_leak_d22.py <noleak_dir> <leak470_dir> <leakNone_dir>
(falls back to the expected directory names if no args are given).
"""
import json, os, sys, re, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCAN = "scan_1photon_leakage_n60_config_and_raw.json"
CH = ["TO", "leakage", "blockade", "rabi", "motion_joint", "detuning", "efield",
      "bfield", "doppler", "efield_fluc", "vnoise", "RIN", "decay", "total"]
OUT = "noisy_budget_noleak_vs_leak_d2.2.json"

def _sig(x, n=4):
    if x is None: return None
    x = float(x)
    if x == 0 or not np.isfinite(x): return 0.0 if x == 0 else None
    import math
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))

def load(d):
    j = json.load(open(os.path.join(d, SCAN)))
    y = j["raw_fig2"]["y"]; om = np.asarray(j["raw_fig2"]["x"]["values"], float)
    ch = {k: (np.asarray(y[k], float) if (k in y and y[k] is not None) else None) for k in CH}
    ib = int(np.nanargmin(ch["total"]))
    cfg = j["config"]
    return dict(dir=d, omega=om, ch=ch, ib=ib, cfg=cfg, opt=j.get("optimum_pulse"))

def main(dirs, labels):
    cases = {}
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"noleak": "#777777", "leak_shiftout": "#2a9d8f", "leak_noshift": "#e76f51"}
    for lab, d in zip(labels, dirs):
        if not os.path.exists(os.path.join(d, SCAN)):
            print(f"[warn] missing {d}/{SCAN}"); continue
        r = load(d); om, ch, ib, cfg = r["omega"], r["ch"], r["ib"], r["cfg"]
        m = re.search(r"_cos(\d+)_", d)
        ncos = cfg.get("num_cosines") if cfg.get("num_cosines") is not None else (int(m.group(1)) if m else None)
        ax.plot(om, ch["total"], lw=2, color=colors.get(lab), label=f"{lab} (best {ch['total'][ib]:.2e})")
        ax.plot(om[ib], ch["total"][ib], 'o', color=colors.get(lab))
        cases[lab] = dict(
            dir=d, gate_model=cfg.get("gate_model"), n_cosines=ncos,
            pulse_time=cfg.get("pulse_time"),
            leak_split_MHz=cfg.get("mj_leak_split_MHz"),
            blockade_MHz=round(cfg["derived"]["blockade_MHz"], 1),
            num_samples=cfg.get("num_samples"),
            best_operating_point=dict(
                Omega_over_2pi_MHz=float(om[ib]), total=_sig(ch["total"][ib]),
                channels={k: _sig(ch[k][ib]) for k in CH if k != "total" and ch[k] is not None}),
            channels_vs_Omega={k: ([_sig(v) for v in ch[k]] if ch[k] is not None else None) for k in CH},
            optimum_pulse=r["opt"],
        )
        print(f"{lab:16} {d}")
        print(f"   best total {ch['total'][ib]:.3e} @ Omega/2pi={om[ib]:.1f} MHz  "
              f"(N={ncos}, T={cfg.get('pulse_time')}, "
              f"leak_split={cfg.get('mj_leak_split_MHz')})")
    ax.set_xlabel(r"$\Omega/2\pi$ [MHz]"); ax.set_ylabel("Gate infidelity (haar)")
    ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title("Cs n=60, d=2.2 um: no-leak Hamiltonian vs leak LeakageHamiltonian")
    fig.tight_layout(); fig.savefig("noisy_budget_noleak_vs_leak_d2.2.png", dpi=150)
    json.dump(dict(
        description=("Cs n=60 CZ, d=2.2um, haar, 0.5% RIN, 4-level intensity noise. Three cases: "
                     "Hamiltonian (no-leak, leak_scale=0, 1-cos, T=7.65) vs LeakageHamiltonian "
                     "(leak) w/ shiftout (HF=470) and w/o (HF=None). Same channel code throughout; "
                     "noleak vs leak differ ONLY by the mj=1/2 leak coupling."),
        cases=cases), open(OUT, "w"), indent=2)
    print("wrote", OUT, "and noisy_budget_noleak_vs_leak_d2.2.png")

if __name__ == "__main__":
    if len(sys.argv) >= 4:
        dirs = sys.argv[1:4]
    else:
        dirs = ["result_cos1_hfnone_d2.2_T7.65_noleak",
                "result_cos4_hf470_d2.2_T9.17",
                "result_cos4_hfnone_d2.2_T12.2"]
    main(dirs, ["noleak", "leak_shiftout", "leak_noshift"])
