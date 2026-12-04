"""Physical limits and sampling conventions for harmonic thermal motion."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_motion import HBAR, KB, harmonic_trap_state, sampling_generators

MASS_CS = 132.90545196 * 1.66053906660e-27


def state(T=1, model="quantum_thermal", **kwargs):
    args = dict(temperature_uK=T, trap_depth_uK=1000, waist_um=1.064,
                wavelength_um=1.064, mass_kg=MASS_CS, model=model)
    args.update(kwargs)
    return harmonic_trap_state(**args)


class ThermalMotionTests(unittest.TestCase):
    def test_classical_matches_legacy_widths_and_doppler(self):
        for T, depth, waist in [(15, 300, 1.2), (1, 1000, 1.064), (0, 1000, 1.064)]:
            s = state(T, "classical", trap_depth_uK=depth, waist_um=waist)
            radial = waist / 2 * np.sqrt(T / depth)
            axial = np.pi * waist**2 / 1.064 * np.sqrt(T / (2 * depth))
            np.testing.assert_allclose(s.sigma_position_um, [radial, radial, axial], rtol=1e-14)
            np.testing.assert_allclose(s.sigma_velocity_m_s, np.sqrt(KB * T * 1e-6 / MASS_CS))
            self.assertAlmostEqual(s.doppler_rms_rad_per_us(.319),
                                   2*np.pi/.319 * np.sqrt(KB*T*1e-6/MASS_CS), places=14)

    def test_ground_state_uncertainty_and_virial_relation(self):
        s = state(0)
        var_x = (s.sigma_position_um * 1e-6)**2
        var_p = (MASS_CS * s.sigma_velocity_m_s)**2
        np.testing.assert_allclose(var_x * var_p, HBAR**2 / 4, rtol=1e-14, atol=0)
        np.testing.assert_allclose(s.sigma_velocity_m_s,
                                   s.omega_rad_s * s.sigma_position_um * 1e-6, rtol=1e-14)
        self.assertTrue(np.all(s.sigma_position_um > 0))

    def test_finite_temperature_matches_discrete_oscillator_partition_sum(self):
        # Independent sum of harmonic oscillator energy levels and their moments.
        s = state(1)
        n = np.arange(200)
        for j, omega in enumerate(s.omega_rad_s):
            weights = np.exp(-n * HBAR * omega / (KB * 1e-6))
            weights /= weights.sum()
            x2 = np.sum(weights * (n + .5)) * HBAR / (MASS_CS * omega)
            np.testing.assert_allclose((s.sigma_position_um[j]*1e-6)**2, x2, rtol=1e-14)

    def test_high_temperature_limit(self):
        q, c = state(1000), state(1000, "classical")
        np.testing.assert_allclose(q.sigma_position_um, c.sigma_position_um, rtol=6e-7)
        np.testing.assert_allclose(q.sigma_velocity_m_s, c.sigma_velocity_m_s, rtol=6e-7)

    def test_review_operating_points(self):
        for T, depth, waist, ratios in [
            (1, 1000, 1.064, [1.8973540349, 1.8973540349, 1.0538593687]),
            (15, 300, 1.2, [1.0011262487, 1.0011262487, 1.0000448662]),
        ]:
            q = state(T, trap_depth_uK=depth, waist_um=waist)
            c = state(T, "classical", trap_depth_uK=depth, waist_um=waist)
            np.testing.assert_allclose((q.sigma_position_um/c.sigma_position_um)**2, ratios, rtol=2e-9)
            np.testing.assert_allclose((q.sigma_velocity_m_s/c.sigma_velocity_m_s)**2, ratios, rtol=2e-9)

    def test_directional_projection_and_units(self):
        s = state()
        self.assertAlmostEqual(s.projected_velocity_rms([0, 4, 0]), s.sigma_velocity_m_s[1])
        expected = np.sqrt((s.sigma_velocity_m_s[0]**2 + s.sigma_velocity_m_s[2]**2)/2)
        self.assertAlmostEqual(s.projected_velocity_rms([1, 0, 1]), expected)
        self.assertAlmostEqual(s.doppler_rms_rad_per_us(.319, [0, 0, 1]),
                               2*np.pi/(.319e-6)*s.sigma_velocity_m_s[2]/1e6)
        self.assertGreater(s.projected_velocity_rms([1, 0, 0]), s.projected_velocity_rms([0, 0, 1]))

    def test_common_random_numbers_and_independent_streams(self):
        a, b = sampling_generators(42)
        c, d = sampling_generators(42)
        normals = a.normal(size=100000)
        np.testing.assert_array_equal(normals, c.normal(size=100000))
        np.testing.assert_array_equal(b.normal(size=10), d.normal(size=10))
        self.assertAlmostEqual(normals.std(), 1, delta=.01)
        # Paired quantum/classical draws have exactly the predicted RMS ratio.
        q, classical = state(), state(model="classical")
        np.testing.assert_allclose(
            (normals*q.sigma_position_um[0])/(normals*classical.sigma_position_um[0]),
            q.sigma_position_um[0]/classical.sigma_position_um[0], rtol=1e-14)

    def test_invalid_parameters_and_temperature_semantics(self):
        for kwargs in [dict(T=-1), dict(T=np.nan), dict(trap_depth_uK=0),
                       dict(waist_um=-1), dict(wavelength_um=np.inf), dict(mass_kg=0),
                       dict(model="quantumm")]:
            with self.assertRaises(ValueError):
                state(**kwargs)
        for direction in [[0, 0, 0], [1, 2], [np.nan, 0, 1]]:
            with self.assertRaises(ValueError):
                state().projected_velocity_rms(direction)
        for seed in [-1, 1.5]:
            with self.assertRaises(ValueError):
                sampling_generators(seed)
        self.assertEqual(state().metadata()["temperature_interpretation"], "thermodynamic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
