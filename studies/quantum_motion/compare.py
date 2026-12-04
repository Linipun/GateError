"""Paired classical/quantum thermal comparison of an existing, fixed CZ pulse.

Only position-induced blockade/Rabi noise and Doppler noise are propagated here.
This is a diagnostic, not a replacement total error budget. No pulse optimization,
microwave dressing, or changes to experimental fits are performed.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import sitecustomize  # ARC/SciPy compatibility in the existing repository
import numpy as np
from budget_monte_carlo import (LeakageHamiltonians, blockade_dict,
                                relative_gaussian_beam_intensity, sample_pair_distances)
from budget_1photon_optimize import batch_infidelity_9
from thermal_motion import harmonic_trap_state, sampling_generators

MASS_CS = 132.90545196 * 1.66053906660e-27


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    return dict(mean=float(np.mean(values)), sem=float(np.std(values, ddof=1)/np.sqrt(len(values))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="saved scan/point JSON containing config and optimum_pulse")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--samples", type=int, default=2048)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--trap-waist-um", type=float)
    p.add_argument("--uv-waist-um", type=float)
    p.add_argument("--time-refinement", type=int, default=1)
    args = p.parse_args()
    if args.samples < 2 or args.time_refinement < 1:
        p.error("samples must be at least 2 and time-refinement at least 1")
    source = json.loads(args.input.read_text())
    config = dict(source["config"])
    if config["atom_name"] != "Cs":
        p.error("this validation driver currently supports Cs only")
    overrides = {}
    for key, value in [("w0_trap_um", args.trap_waist_um), ("w0_rydberg_um", args.uv_waist_um)]:
        if value is not None:
            overrides[key] = dict(original=config[key], used=value)
            config[key] = value
    pulse = source["optimum_pulse"]
    omega = 2*np.pi*pulse["omega_over_2pi_MHz"]
    times = np.asarray(pulse["times_OmegaT"], float)
    phases = np.asarray(pulse["phases_rad"], float)
    if (times.ndim != 1 or len(times) < 2 or times.shape != phases.shape
            or not np.all(np.isfinite(times)) or not np.all(np.isfinite(phases))
            or not np.isclose(times[0], 0)
            or not np.allclose(np.diff(times), np.diff(times)[0], rtol=1e-10, atol=1e-12)
            or np.diff(times)[0] <= 0
            or not np.isclose(times[-1], config["pulse_time"])):
        raise ValueError("fixed pulse must have finite phases on a uniform time grid spanning Omega*T")
    if args.time_refinement > 1:
        refined = np.linspace(times[0], times[-1], (len(times)-1)*args.time_refinement+1)
        phases = np.interp(refined, times, phases)
        times = refined
    dt = float(times[1]-times[0])
    n, distance = config["n"], config["atom_d_um"]
    split = 2*np.pi*config["mj_leak_split_MHz"]
    if split >= 0:
        p.error("use an undressed pulse (negative bare Zeeman offset); microwave work is deferred")
    with (ROOT/"blockade_12_32.pkl").open("rb") as f:
        mj = pickle.load(f)
    gate_grid = np.asarray(blockade_dict[config["atom_name"]][str(n)], float)
    pair_grids = [gate_grid]
    for pair in [(.5, 1.5), (.5, .5)]:
        record = mj[f"n{n}"][pair][0.0]
        pair_grids.append(np.column_stack([record["r"], record["B"]]))
    for grid in pair_grids:
        if np.any(np.diff(grid[:, 0]) <= 0):
            raise ValueError("blockade distance grid must be strictly increasing")

    def interactions(ds):
        return [np.interp(ds, grid[:, 0], grid[:, 1])*1e3*2*np.pi for grid in pair_grids]

    bl, b31, b11 = interactions(distance)
    np.testing.assert_allclose(bl, config["derived"]["blockade_mrad"], rtol=1e-10)
    eval_scale = config.get("eval_leak_scale", 1.0)
    H = LeakageHamiltonians(Omega_Rabi1=omega, blockade_inf=False, blockade=bl,
                            blockade_31=b31, blockade_11=b11, r_lifetime=1e10,
                            r_lifetime2=1e10, Delta1=0, Stark1=0, Stark2=0,
                            resolution=len(times), pulse_time=times[-1], mj12_split=split,
                            fidelity_metric="haar", leak_scale=eval_scale)
    fid, calibration = H.return_fidel(phases, dt)
    baseline = 1-fid

    def propagate(B=bl, B31=b31, B11=b11, d1=0., d2=0., w1=1., w2=1.):
        return batch_infidelity_9(phases, dt, omega, B, d1, w1, w2, split, 1e10, 1e10,
                                  blockade_31=B31, blockade_11=B11, metric="haar",
                                  delta2=d2, phase_corrections=calibration,
                                  leak_scale=eval_scale) - baseline

    # Independent nominal scalar-vs-batch check before attributing small differences.
    np.testing.assert_allclose(propagate(), 0, atol=2e-12, rtol=0)
    started = time.monotonic()
    arrays, models = {}, {}
    for mode in ("classical", "quantum_thermal"):
        state = harmonic_trap_state(config["T_atom_uK"], config["trap_depth_uK"],
                                    config["w0_trap_um"], config["lambda_trap_um"],
                                    MASS_CS, model=mode)
        rng_position, rng_detuning = sampling_generators(args.seed)
        ds, a, b = sample_pair_distances(args.samples, state.sigma_position_um[0],
                                         state.sigma_position_um[2], distance, rng_position)
        outside = [int(np.count_nonzero((ds < grid[0, 0]) | (ds > grid[-1, 0])))
                   for grid in pair_grids]
        if any(outside):
            raise ValueError(f"{mode}: {outside} sampled separations outside blockade grids; refusing clamping")
        B, B31, B11 = interactions(ds)
        if not config.get("sample_mj_blockade", True):
            B31, B11 = b31, b11
        w_uv, lambda_uv = config["w0_rydberg_um"], config["lambda_rydberg_um"]
        # Preserve the scan's current beam geometry exactly, including its normalization.
        norm = np.sqrt(relative_gaussian_beam_intensity(0, 0, -distance/2, w_uv, lambda_uv))
        w1 = np.sqrt(relative_gaussian_beam_intensity(a["x"], a["z"], a["y"]-distance/2,
                                                      w_uv, lambda_uv))/norm
        w2 = np.sqrt(relative_gaussian_beam_intensity(b["x"]-distance, b["z"], b["y"]+distance/2,
                                                      w_uv, lambda_uv))/norm
        doppler = state.doppler_rms_rad_per_us(lambda_uv, (0, 1, 0))
        d1, d2 = rng_detuning.normal(0, doppler, size=(2, args.samples))
        print(f'{mode}: propagating {args.samples} paired samples, {len(times)} time nodes', flush=True)
        arrays[mode] = dict(position=propagate(B=B, B31=B31, B11=B11, w1=w1, w2=w2),
                            doppler=propagate(d1=d1, d2=d2))
        models[mode] = dict(sampling=state.metadata(),
                            doppler_rms_rad_per_us=doppler,
                            channels={k: stats(v) for k, v in arrays[mode].items()},
                            sampled_distance_range_um=[float(ds.min()), float(ds.max())])
        print(models[mode]["channels"], flush=True)
    paired = {key: stats(arrays["quantum_thermal"][key]-arrays["classical"][key])
              for key in arrays["classical"]}
    out = dict(
        description="Fixed-pulse quantum thermal width correction; not a total gate budget",
        input_file=str(args.input.resolve()), input_sha256=sha256(args.input),
        config_used=config, parameter_overrides=overrides,
        omega_over_2pi_MHz=omega/(2*np.pi), time_nodes=len(times),
        time_refinement=args.time_refinement, time_refinement_method="linear interpolation of saved phase nodes",
        pulse_optimized=False, baseline_infidelity=baseline, samples=args.samples, seed=args.seed,
        models=models, paired_quantum_minus_classical=paired,
        limitations=["quasi-static initial thermal harmonic Wigner widths, no motional wavefunction propagation",
                     "UV along radial y; original intensity geometry and fixed-angle blockade tables retained",
                     "position and Doppler channels evaluated separately, no total-error claim",
                     "temperature treated as thermodynamic in quantum mode"],
        elapsed_seconds=time.monotonic()-started,
        source_sha256={name: sha256(ROOT/name) for name in
                       ["thermal_motion.py", "budget_monte_carlo.py", "budget_1photon_optimize.py",
                        "gate_propagation.py", "blockades_symmetric_p.pkl", "blockade_12_32.pkl",
                        "studies/quantum_motion/compare.py"]},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(args.output.with_suffix(".npz"),
                        **{mode+"_"+k: v for mode, channels in arrays.items() for k, v in channels.items()})
    print(json.dumps(paired, indent=2), flush=True)
    print(f'Saved {args.output}; elapsed {out["elapsed_seconds"]:.1f} s', flush=True)


if __name__ == "__main__":
    main()
