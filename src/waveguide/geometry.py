"""
Waveguide Geometry Definitions
==============================

Defines the geometric parameters and structures for nano-optical waveguides.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class WaveguideParams:
    """Parameters defining a waveguide structure.

    Attributes:
        width: Waveguide core width (nm)
        height: Waveguide core height (nm)
        length: Waveguide length (μm)
        core_index: Refractive index of core material
        cladding_index: Refractive index of cladding material
        wavelength: Operating wavelength (nm)
        taper_angle: Taper angle for tapered waveguides (degrees)
        roughness: Surface roughness (nm)
    """
    width: float  # nm
    height: float  # nm
    length: float  # μm
    core_index: float = 3.48  # Silicon (Si) at 1550nm
    cladding_index: float = 1.44  # SiO2
    wavelength: float = 1550.0  # nm
    taper_angle: float = 0.0  # degrees
    roughness: float = 0.0  # nm

    def validate(self) -> bool:
        """Validate physical constraints."""
        if self.width <= 0 or self.height <= 0 or self.length <= 0:
            return False
        if self.core_index <= self.cladding_index:
            return False
        if self.wavelength <= 0:
            return False
        if abs(self.taper_angle) > 45:
            return False
        if self.roughness < 0:
            return False
        return True

    def to_vector(self) -> np.ndarray:
        """Convert parameters to normalized vector for ML models."""
        return np.array([
            self.width / 1000.0,  # Normalize to μm
            self.height / 1000.0,
            self.length / 10.0,  # Normalize to 0-1 range
            self.core_index / 4.0,
            self.cladding_index / 2.0,
            self.wavelength / 2000.0,
            self.taper_angle / 45.0,
            self.roughness / 10.0
        ], dtype=np.float32)

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> 'WaveguideParams':
        """Create parameters from normalized vector."""
        return cls(
            width=float(vec[0] * 1000.0),
            height=float(vec[1] * 1000.0),
            length=float(vec[2] * 10.0),
            core_index=float(vec[3] * 4.0),
            cladding_index=float(vec[4] * 2.0),
            wavelength=float(vec[5] * 2000.0),
            taper_angle=float(vec[6] * 45.0),
            roughness=float(vec[7] * 10.0)
        )


class WaveguideGeometry:
    """Represents the complete geometry of a waveguide structure."""

    def __init__(self, params: WaveguideParams, grid_resolution: int = 64):
        """Initialize waveguide geometry.

        Args:
            params: Waveguide parameters
            grid_resolution: Resolution for discretization (pixels)
        """
        if not params.validate():
            raise ValueError("Invalid waveguide parameters")

        self.params = params
        self.grid_resolution = grid_resolution
        self._refractive_index_map = None

    def get_refractive_index_map(self) -> np.ndarray:
        """Generate 2D refractive index distribution (cross-section).

        Returns:
            2D array of refractive indices (grid_resolution x grid_resolution)
        """
        if self._refractive_index_map is not None:
            return self._refractive_index_map

        res = self.grid_resolution
        n_map = np.ones((res, res)) * self.params.cladding_index

        # Calculate core region in grid coordinates
        # Assume the view is 2x the core dimensions
        view_width = self.params.width * 2
        view_height = self.params.height * 2

        # Core boundaries in grid coordinates
        x_start = int(res * (0.5 - self.params.width / view_width / 2))
        x_end = int(res * (0.5 + self.params.width / view_width / 2))
        y_start = int(res * (0.5 - self.params.height / view_height / 2))
        y_end = int(res * (0.5 + self.params.height / view_height / 2))

        # Set core region
        n_map[y_start:y_end, x_start:x_end] = self.params.core_index

        # Add surface roughness if specified
        if self.params.roughness > 0:
            n_map = self._add_surface_roughness(n_map, x_start, x_end, y_start, y_end)

        self._refractive_index_map = n_map
        return n_map

    def _add_surface_roughness(self, n_map: np.ndarray,
                               x_start: int, x_end: int,
                               y_start: int, y_end: int) -> np.ndarray:
        """Add surface roughness to waveguide boundaries."""
        roughness_pixels = int(self.params.roughness / self.params.width * self.grid_resolution)
        if roughness_pixels < 1:
            return n_map

        # Add roughness to top and bottom surfaces
        for x in range(x_start, x_end):
            # Top surface
            offset_top = np.random.randint(-roughness_pixels, roughness_pixels + 1)
            new_y_start = max(0, y_start + offset_top)
            if offset_top > 0:
                n_map[y_start:new_y_start, x] = self.params.cladding_index
            elif offset_top < 0:
                n_map[new_y_start:y_start, x] = self.params.core_index

            # Bottom surface
            offset_bottom = np.random.randint(-roughness_pixels, roughness_pixels + 1)
            new_y_end = min(self.grid_resolution, y_end + offset_bottom)
            if offset_bottom < 0:
                n_map[new_y_end:y_end, x] = self.params.cladding_index
            elif offset_bottom > 0:
                n_map[y_end:new_y_end, x] = self.params.core_index

        return n_map

    def get_effective_area(self) -> float:
        """Calculate effective mode area (approximation)."""
        return self.params.width * self.params.height

    def get_confinement_factor(self) -> float:
        """Estimate optical confinement factor."""
        # Simplified V-parameter based estimation
        k0 = 2 * np.pi / self.params.wavelength
        na = np.sqrt(self.params.core_index**2 - self.params.cladding_index**2)
        v = k0 * self.params.width / 2 * na

        # Approximation for confinement factor
        if v < 1:
            return 0.5 * v**2
        else:
            return 1 - 0.5 / v**2
