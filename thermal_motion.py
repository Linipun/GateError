"""Classical or quantum thermal motion in a harmonic Gaussian optical trap.

The quantum_thermal mode samples the positive Gaussian Wigner distribution of
an equilibrium harmonic oscillator. It changes initial position/velocity widths;
it does not propagate motional wavefunctions or add recoil/state-dependent forces.
Temperature is thermodynamic, not a release-energy temperature already containing
zero-point motion. Axes x,y are radial; z is the trapping beam axis.

Reference: Robicheaux, Graham and Saffman, Phys. Rev. A 103, 022424 (2021),
Appendix C, https://doi.org/10.1103/PhysRevA.103.022424.
"""
from dataclasses import dataclass

import numpy as np

KB = 1.380649e-23
HBAR = 6.62607015e-34 / (2 * np.pi)
MOTION_MODELS = ("classical", "quantum_thermal")


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def validate_motion_model(model):
    if model not in MOTION_MODELS:
        raise ValueError(f"motion model must be one of {MOTION_MODELS}; got {model!r}")
    return model


def sampling_generators(seed=None):
    """Separate reproducible position/detuning streams, shared across model modes."""
    if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("sampling seed must be a nonnegative integer or None")
    return tuple(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))


@dataclass(frozen=True)
class HarmonicTrapState:
    model: str
    temperature_uK: float
    trap_depth_uK: float
    waist_um: float
    wavelength_um: float
    mass_kg: float
    omega_rad_s: np.ndarray
    energy_per_axis_J: np.ndarray
    sigma_position_um: np.ndarray
    sigma_velocity_m_s: np.ndarray

    def projected_velocity_rms(self, direction):
        """Velocity RMS along a nonzero vector expressed in the trap axes."""
        axis = np.asarray(direction, dtype=float)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)):
            raise ValueError("direction must contain three finite components")
        length = np.linalg.norm(axis)
        if not np.isfinite(length) or length == 0:
            raise ValueError("direction must be nonzero and have finite norm")
        axis = axis / length
        return float(np.linalg.norm(axis * self.sigma_velocity_m_s))

    def doppler_rms_rad_per_us(self, wavelength_um, direction=(0, 1, 0)):
        wavelength_um = _positive(wavelength_um, "excitation wavelength")
        # k [rad/m] * v [m/s] / 1e6 -> rad/us; wavelength supplied in um.
        return 2 * np.pi * self.projected_velocity_rms(direction) / wavelength_um

    def metadata(self):
        return dict(
            model=self.model,
            temperature_uK=self.temperature_uK,
            temperature_interpretation=("thermodynamic" if self.model == "quantum_thermal"
                                        else "classical_equipartition"),
            axes=["radial_x", "radial_y", "axial_z"],
            trap_depth_uK=self.trap_depth_uK,
            trap_waist_um=self.waist_um,
            trap_wavelength_um=self.wavelength_um,
            mass_kg=self.mass_kg,
            trap_frequencies_Hz=(self.omega_rad_s / (2 * np.pi)).tolist(),
            effective_temperatures_uK=(self.energy_per_axis_J / KB * 1e6).tolist(),
            sigma_position_um=self.sigma_position_um.tolist(),
            sigma_velocity_m_s=self.sigma_velocity_m_s.tolist(),
            phase_space_distribution=("thermal_harmonic_Wigner_Gaussian"
                                      if self.model == "quantum_thermal"
                                      else "classical_harmonic_Gaussian"),
            position_velocity_covariance="zero in initial equilibrium state",
            dynamics="quasi-static internal-state propagation; no explicit motional evolution",
        )


def harmonic_trap_state(temperature_uK, trap_depth_uK, waist_um, wavelength_um,
                        mass_kg, model="classical"):
    """Widths for a red-detuned Gaussian trap with positive depth U0.

    omega_r^2=4 U0/(m w0^2), omega_z^2=2 U0/(m zR^2).
    E_j=kB*T (classical) or (hbar*omega_j/2)*coth(hbar*omega_j/(2*kB*T)).
    Var(x_j)=E_j/(m*omega_j^2); Var(v_j)=E_j/m.
    T=0 is handled analytically. No additional 'zero-point noise' is added.
    """
    model = validate_motion_model(model)
    temperature_uK = float(temperature_uK)
    if not np.isfinite(temperature_uK) or temperature_uK < 0:
        raise ValueError("temperature_uK must be finite and nonnegative")
    trap_depth_uK = _positive(trap_depth_uK, "trap_depth_uK")
    waist_um = _positive(waist_um, "waist_um")
    wavelength_um = _positive(wavelength_um, "wavelength_um")
    mass_kg = _positive(mass_kg, "mass_kg")
    depth = KB * trap_depth_uK * 1e-6
    waist = waist_um * 1e-6
    rayleigh = np.pi * waist**2 / (wavelength_um * 1e-6)
    omega_r = np.sqrt(4 * depth / (mass_kg * waist**2))
    omega_z = np.sqrt(2 * depth / (mass_kg * rayleigh**2))
    omega = np.array([omega_r, omega_r, omega_z])
    thermal_energy = KB * temperature_uK * 1e-6
    energy = np.full(3, thermal_energy)
    if model == "quantum_thermal":
        zero_point_energy = HBAR * omega / 2
        if temperature_uK == 0:
            energy = zero_point_energy
        else:
            # tanh is well behaved for both the high-T and ground-state limits.
            with np.errstate(over="ignore"):
                energy = zero_point_energy / np.tanh(zero_point_energy / thermal_energy)
    return HarmonicTrapState(
        model, temperature_uK, trap_depth_uK, waist_um, wavelength_um, mass_kg,
        omega, energy, np.sqrt(energy / mass_kg) / omega * 1e6,
        np.sqrt(energy / mass_kg),
    )
