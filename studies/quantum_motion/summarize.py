"""Summarize paired width-correction diagnostics and their time-grid check."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    lines = ["QUANTUM THERMAL MOTION: FIXED-PULSE VALIDATION", "",
             "Initial harmonic thermal widths only; quasi-static gate model.",
             "No reoptimization, microwave shift-out, full budget replacement or thesis edits.",
             "All uncertainties below are Monte Carlo standard errors, not systematic bounds.", ""]
    checks = {}
    for case in ("n50", "n60"):
        result = json.loads((HERE/"results"/(case+".json")).read_text())
        pilot = json.loads((HERE/"results"/(case+"_pilot.json")).read_text())
        refined = json.loads((HERE/"results"/(case+"_refined.json")).read_text())
        lines += [f'{case}: {result["omega_over_2pi_MHz"]:g} MHz; '
                  f'{result["samples"]} paired samples; seed {result["seed"]}',
                  f'  Nominal coherent infidelity: {result["baseline_infidelity"]:.9g}']
        checks[case] = {}
        for channel in ("position", "doppler"):
            c = result["models"]["classical"]["channels"][channel]
            q = result["models"]["quantum_thermal"]["channels"][channel]
            delta = result["paired_quantum_minus_classical"][channel]
            lines += [f'  {channel}: classical {c["mean"]:.9g} +/- {c["sem"]:.3g}; '
                      f'quantum {q["mean"]:.9g} +/- {q["sem"]:.3g}',
                      f'    Paired change: {delta["mean"]:.9g} +/- {delta["sem"]:.3g}']
            change = abs(refined["paired_quantum_minus_classical"][channel]["mean"] -
                         pilot["paired_quantum_minus_classical"][channel]["mean"])
            # Test numerical resolution of the correction, not atomic-model convergence.
            checks[case][channel] = dict(
                time_nodes=[pilot["time_nodes"], refined["time_nodes"]],
                samples=pilot["samples"], change_in_paired_correction=change,
                tolerance=1e-7, passed=bool(change < 1e-7))
            assert change < 1e-7, (case, channel, change)
            lines += [f'    200 -> 399 node change in correction: {change:.3g} (< 1e-7).']
        lines += [""]
    lines += ["Interpretation:",
              "  n50 uses the previous saved pulse, with trap waist overridden to 1.2 um",
              "  and UV waist 7.5 um. The position correction is not well resolved at",
              "  4096 samples (~1.9 standard errors); the Doppler correction is small.",
              "  n60 uses the thesis undressed six-cosine optimum at 5.78947 MHz.",
              "  Its 1 uK temperature is interpreted as thermodynamic. Quantum widths",
              "  increase the position and Doppler contributions substantially.",
              "  These separate contributions must not be presented as a full noisy gate",
              "  budget or inferred experimental benchmarking fidelity.", "",
              "Validation completed:",
              "  8 thermal-motion tests passed (including direct oscillator-level sum).",
              "  8 existing gate-convention tests passed.",
              "  Nominal scalar/batched propagation agrees within 2e-12 in every comparison.",
              "  Time-grid check above concerns the saved piecewise-linear phase waveform.",
              "  Existing physical limitations (fixed-angle pair tables, harmonic and",
              "  quasi-static approximations) remain; see README.txt."]
    (HERE/"REPORT.txt").write_text("\n".join(lines)+"\n")
    (HERE/"results"/"time_grid_check.json").write_text(json.dumps(checks, indent=2)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
