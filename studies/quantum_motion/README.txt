QUANTUM THERMAL MOTION (2026-12-03)

Scope
-----
thermal_motion.py computes classical or quantum thermal harmonic-oscillator
position and velocity widths. budget_1photon_scan_leakage.py uses these widths
for position-dependent Rabi/blockade fluctuations and Doppler detunings.
The default remains classical. Existing notebook and optimizer entry points
have not been switched. No existing result JSON or thesis figure is replaced.

In trap coordinates x,y are radial and z is axial. The existing scan's UV
propagation coordinate is y, so its Doppler sampling uses a radial velocity
width. Pair centers remain separated along x. The existing beam-intensity
geometry and fixed-angle blockade interpolation are preserved. The reusable
state.projected_velocity_rms(direction) supports other directions; a change
of physical geometry must update intensity and interaction geometry too.

For each axis j:
  omega_r^2 = 4 U0 / (m w0^2); omega_z^2 = 2 U0 / (m zR^2)
  zR = pi w0^2 / lambda_trap
  E_j = kB T                                    [classical]
  E_j = (hbar omega_j/2) coth(hbar omega_j/2kB T) [quantum_thermal]
  Var(x_j) = E_j / (m omega_j^2); Var(v_j) = E_j / m
At T=0 the quantum expression is evaluated analytically. The position and
velocity marginal distributions are Gaussian and initially uncorrelated.
This is the positive thermal harmonic Wigner distribution. It includes
zero-point motion once, without adding a separate zero-point noise channel.

IMPORTANT: quantum_thermal interprets T_atom_uK as thermodynamic temperature.
Do not use a release-energy-derived effective temperature containing quantum
energy and then apply this correction again. Directional measured occupations
are not currently accepted as a separate input; they require conversion or an
extension. The 1 uK quantum example is conditional on this interpretation.

Enable in the existing scan
---------------------------
Run from the GateErrorSim repository, in the usual Python environment:

  BUDGET_MOTION_MODEL=quantum_thermal BUDGET_MC_SEED=20261203 \
  BUDGET_T_ATOM_UK=15 BUDGET_TRAP_DEPTH_UK=300 BUDGET_EDC_FLUC_VCM=0.006 \
  BUDGET_W0_TRAP_UM=1.2 BUDGET_W0_RYDBERG_UM=7.5 \
  BUDGET_RESULT_SUFFIX=_w7.5t1.2 \
  python3 budget_1photon_scan_leakage.py "50, 2.5, 1, 0, 100000, 7.65, 1.5" noleak

This produces:
  result_cos1_hfnone_d2.5_T7.65_noleak_w7.5t1.2_quantum_thermal/point_O1.5.json

Omit BUDGET_MOTION_MODEL (or set it to classical) for the original classical
distribution. A quantum run automatically appends _quantum_thermal to its
output directory, so it cannot silently replace the corresponding classical
run. Use BUDGET_RESULT_SUFFIX to separate repeated runs within either mode.
With BUDGET_MC_SEED set, position and detuning have independent reproducible
streams. The same seed and sample count give the same underlying normal draws
in both models. The existing phase optimizer is unchanged.

Saved config includes motion_model, mc_seed and motion_sampling, with trap
frequencies, directional effective temperatures, position/velocity RMS widths,
temperature interpretation, UV direction and Doppler RMS in rad/us.

Fixed-pulse comparisons (NO reoptimization)
------------------------------------------
compare.py loads an existing saved optimum_pulse and retains its phase nodes,
Rabi frequency and nominal local-phase calibration. It evaluates position-only
and Doppler-only infidelity increments in the existing nine-level propagator.
Classical and quantum runs share normal draws. The uncertainty of the paired
difference is reported directly, rather than treating the two means as
independent. Results include per-sample NPZ arrays and source/input hashes.

  python3 studies/quantum_motion/compare.py \
    studies/quantum_motion/inputs/n50_reference.json \
    --trap-waist-um 1.2 --uv-waist-um 7.5 --samples 4096 \
    --output studies/quantum_motion/results/n50.json

  python3 studies/quantum_motion/compare.py \
    studies/quantum_motion/inputs/n60_bare_optimum.json --samples 4096 \
    --output studies/quantum_motion/results/n60.json

The n50 input is the previous saved 1.5 MHz, Omega*T=7.65 pulse. Its original
trap waist was 1.064 um; the comparison explicitly overrides it to 1.2 um and
keeps UV waist 7.5 um. This does not use or replace the user's pending rerun.
The n60 pulse is the undressed six-cosine thesis point at 5.78947 MHz and
Omega*T=9, extracted from the archived combined_results.json. Its source and
hash are in inputs/n60_bare_optimum.json. Microwave shift-out is excluded.

--time-refinement 2 subdivides each saved phase interval by linear interpolation
and recomputes the same nominal calibration convention on that grid. This is
a quadrature check for the saved piecewise-linear waveform, not a pulse change
or an optimization. The driver refuses sampled distances outside blockade grids.

Validation
----------
  python3 -m unittest discover -s tests -p 'test_thermal_motion.py' -v
  python3 -m unittest discover -s tests -p 'test_single_photon_conventions.py' -v

Checks include agreement with a direct harmonic-oscillator occupation sum,
the T=0 uncertainty product, the high-temperature classical limit, the previous
classical position/Doppler formulas, directional projection, input validation,
and paired random samples. Existing gate-propagation convention tests are also
run. Fixed-pulse comparisons verify nominal scalar/batched propagation agreement.

Limitations
-----------
This is an initial-state width correction within the harmonic and quasi-static
approximations, not full quantum motional propagation. It does not add explicit
recoil dynamics, state-dependent trap evolution, trap-release/recapture evolution,
anharmonicity, motional-state coherence or angular pair interactions. Position
and Doppler contributions in compare.py are separate diagnostics, not a full
combined noisy gate calculation or a replacement total error budget. In
particular, a width ratio must not be used to multiply the total gate error.

Reference: Robicheaux, Graham and Saffman, Phys. Rev. A 103, 022424 (2021),
Appendix C. https://doi.org/10.1103/PhysRevA.103.022424
