"""
FDTD-based Waveguide Simulator
==============================

Simplified 2D FDTD simulator for calculating waveguide transmission properties.
"""

import numpy as np
from scipy import ndimage
from typing import Tuple, Dict
from .geometry import WaveguideGeometry, WaveguideParams


class WaveguideSimulator:
    """2D FDTD simulator for waveguide mode propagation.

    This is a simplified implementation for generating training data.
    For production use, consider using specialized FDTD solvers like Meep or Lumerical.
    """

    def __init__(self, geometry: WaveguideGeometry, num_steps: int = 500):
        """Initialize the simulator.

        Args:
            geometry: Waveguide geometry to simulate
            num_steps: Number of time steps for FDTD simulation
        """
        self.geometry = geometry
        self.num_steps = num_steps
        self.grid_size = geometry.grid_resolution

        # Physical constants
        self.c = 299792458  # Speed of light (m/s)
        self.epsilon_0 = 8.854187817e-12  # Vacuum permittivity

        # Grid spacing (nm)
        self.dx = geometry.params.width * 2 / self.grid_size
        self.dy = geometry.params.height * 2 / self.grid_size

        # Time step (Courant condition)
        self.dt = 0.5 * min(self.dx, self.dy) * 1e-9 / (self.c * np.sqrt(2))

    def simulate(self) -> Dict[str, np.ndarray]:
        """Run FDTD simulation.

        Returns:
            Dictionary containing:
                - 'transmission': Transmission efficiency (0-1)
                - 'mode_field': 2D mode field distribution
                - 'loss_db_cm': Propagation loss (dB/cm)
        """
        # Get refractive index distribution
        n_map = self.geometry.get_refractive_index_map()
        epsilon_r = n_map ** 2

        # Initialize fields
        Ez = np.zeros((self.grid_size, self.grid_size))
        Hx = np.zeros((self.grid_size, self.grid_size))
        Hy = np.zeros((self.grid_size, self.grid_size))

        # Source parameters
        wavelength = self.geometry.params.wavelength * 1e-9  # Convert to meters
        omega = 2 * np.pi * self.c / wavelength
        source_x = self.grid_size // 4
        gaussian_width = self.grid_size // 8

        # Absorption boundary layers (PML approximation)
        pml_width = 10
        absorption = self._create_pml_absorption(pml_width)

        # Time stepping
        mode_field_snapshots = []

        for step in range(self.num_steps):
            # Update H field
            Hx[:-1, :] += (self.dt / (self.epsilon_0 * self.dx)) * (
                Ez[1:, :] - Ez[:-1, :]
            )
            Hy[:, :-1] -= (self.dt / (self.epsilon_0 * self.dy)) * (
                Ez[:, 1:] - Ez[:, :-1]
            )

            # Apply PML absorption to H
            Hx *= absorption
            Hy *= absorption

            # Update E field
            Ez[1:, 1:] += (self.dt / (self.epsilon_0 * epsilon_r[1:, 1:])) * (
                (Hy[1:, 1:] - Hy[1:, :-1]) / self.dx -
                (Hx[1:, 1:] - Hx[:-1, 1:]) / self.dy
            )

            # Apply source (Gaussian beam)
            if step < self.num_steps // 2:
                t = step * self.dt
                source_value = np.exp(-((t - 5 * self.dt) / self.dt) ** 2) * np.sin(omega * t)

                # Gaussian beam profile
                y_coords = np.arange(self.grid_size)
                y_center = self.grid_size // 2
                gaussian_profile = np.exp(-((y_coords - y_center) / gaussian_width) ** 2)

                Ez[source_x, :] += source_value * gaussian_profile

            # Apply PML absorption to E
            Ez *= absorption

            # Store snapshots for mode analysis
            if step % (self.num_steps // 10) == 0 and step > self.num_steps // 2:
                mode_field_snapshots.append(Ez.copy())

        # Calculate results
        results = self._analyze_results(Ez, mode_field_snapshots)

        return results

    def _create_pml_absorption(self, width: int) -> np.ndarray:
        """Create PML absorption profile."""
        absorption = np.ones((self.grid_size, self.grid_size))

        # Create absorption ramp
        for i in range(width):
            factor = 1.0 - 0.05 * ((width - i) / width) ** 2

            # Apply to all boundaries
            absorption[i, :] *= factor  # Top
            absorption[-(i + 1), :] *= factor  # Bottom
            absorption[:, i] *= factor  # Left
            absorption[:, -(i + 1)] *= factor  # Right

        return absorption

    def _analyze_results(self, final_field: np.ndarray,
                        snapshots: list) -> Dict[str, np.ndarray]:
        """Analyze simulation results."""
        # Calculate steady-state mode field
        if len(snapshots) > 0:
            mode_field = np.mean(np.abs(snapshots), axis=0)
        else:
            mode_field = np.abs(final_field)

        # Normalize mode field
        if mode_field.max() > 0:
            mode_field = mode_field / mode_field.max()

        # Calculate transmission efficiency
        # Compare input power (left third) to output power (right third)
        input_region = mode_field[:, :self.grid_size // 3]
        output_region = mode_field[:, 2 * self.grid_size // 3:]

        input_power = np.sum(input_region ** 2)
        output_power = np.sum(output_region ** 2)

        if input_power > 0:
            transmission = output_power / input_power
        else:
            transmission = 0.0

        # Clamp transmission to [0, 1]
        transmission = np.clip(transmission, 0.0, 1.0)

        # Estimate propagation loss (dB/cm)
        if transmission > 1e-6:
            loss_db = -10 * np.log10(transmission)
            # Convert to dB/cm (assuming length in μm)
            length_cm = self.geometry.params.length * 1e-4
            if length_cm > 0:
                loss_db_cm = loss_db / length_cm
            else:
                loss_db_cm = 0.0
        else:
            loss_db_cm = 100.0  # High loss

        # Calculate mode quality metrics
        mode_metrics = self._calculate_mode_metrics(mode_field)

        return {
            'transmission': transmission,
            'mode_field': mode_field,
            'loss_db_cm': loss_db_cm,
            **mode_metrics
        }

    def _calculate_mode_metrics(self, mode_field: np.ndarray) -> Dict[str, float]:
        """Calculate mode quality metrics."""
        # Mode effective area
        total_power = np.sum(mode_field ** 2)
        if total_power > 0:
            max_intensity = mode_field.max() ** 2
            mode_eff_area = total_power / max_intensity
        else:
            mode_eff_area = 0.0

        # Mode ellipticity
        # Calculate second moments
        y_coords, x_coords = np.indices(mode_field.shape)
        weights = mode_field ** 2

        if weights.sum() > 0:
            x_mean = np.average(x_coords, weights=weights)
            y_mean = np.average(y_coords, weights=weights)

            xx = np.average((x_coords - x_mean) ** 2, weights=weights)
            yy = np.average((y_coords - y_mean) ** 2, weights=weights)

            if xx > 0 and yy > 0:
                ellipticity = np.sqrt(max(xx, yy) / min(xx, yy))
            else:
                ellipticity = 1.0
        else:
            ellipticity = 1.0

        return {
            'mode_eff_area': mode_eff_area,
            'mode_ellipticity': ellipticity
        }

    def calculate_mode_field_analytical(self) -> np.ndarray:
        """Calculate approximate mode field using analytical formula.

        This is a fast approximation for training data generation.
        """
        n_map = self.geometry.get_refractive_index_map()

        # Simple Gaussian mode approximation
        y_coords, x_coords = np.indices((self.grid_size, self.grid_size))
        center_x, center_y = self.grid_size // 2, self.grid_size // 2

        # Mode field diameter (Marcuse formula approximation)
        V = self._calculate_v_number()
        if V < 2.405:  # Single mode
            w0 = self.geometry.params.width * (0.65 + 1.619 / V ** 1.5 + 2.879 / V ** 6)
        else:  # Multimode - use core size
            w0 = self.geometry.params.width * 0.8

        # Gaussian mode field
        sigma = w0 / (2 * self.geometry.params.width * 2 / self.grid_size)

        mode_field = np.exp(
            -((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2) / (2 * sigma ** 2)
        )

        # Modulate by refractive index contrast
        core_mask = (n_map > (self.geometry.params.core_index + self.geometry.params.cladding_index) / 2).astype(float)
        mode_field = mode_field * (0.3 + 0.7 * core_mask)

        return mode_field / mode_field.max()

    def _calculate_v_number(self) -> float:
        """Calculate V-number for the waveguide."""
        k0 = 2 * np.pi / self.geometry.params.wavelength
        na = np.sqrt(
            self.geometry.params.core_index ** 2 -
            self.geometry.params.cladding_index ** 2
        )
        a = self.geometry.params.width / 2
        return k0 * a * na
