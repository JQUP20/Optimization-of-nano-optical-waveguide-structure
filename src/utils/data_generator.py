"""
Training Data Generator
======================

Generates training data by simulating waveguides with various parameters.
"""

import numpy as np
from typing import Dict, List, Tuple
import sys
sys.path.append('..')
from waveguide.geometry import WaveguideParams, WaveguideGeometry
from waveguide.simulator import WaveguideSimulator
import pickle
from pathlib import Path
from tqdm import tqdm


class DataGenerator:
    """Generates training datasets for waveguide models."""

    def __init__(self, param_ranges: Dict[str, Tuple[float, float]] = None,
                 use_analytical: bool = True):
        """Initialize data generator.

        Args:
            param_ranges: Ranges for parameter sampling
            use_analytical: Use fast analytical approximation instead of FDTD
        """
        if param_ranges is None:
            param_ranges = {
                'width': (200, 800),  # nm
                'height': (200, 800),  # nm
                'length': (1, 10),  # μm
                'core_index': (2.8, 4.0),
                'cladding_index': (1.0, 1.8),
                'wavelength': (1200, 1800),  # nm
                'taper_angle': (0, 20),  # degrees
                'roughness': (0, 3)  # nm
            }

        self.param_ranges = param_ranges
        self.use_analytical = use_analytical

    def generate_dataset(self, num_samples: int,
                        output_path: str = None,
                        grid_resolution: int = 64) -> Dict[str, np.ndarray]:
        """Generate training dataset.

        Args:
            num_samples: Number of samples to generate
            output_path: Path to save dataset (optional)
            grid_resolution: Resolution for mode field grids

        Returns:
            Dictionary containing:
                - params: Parameter vectors (num_samples, 8)
                - transmission: Transmission efficiencies (num_samples,)
                - loss_db_cm: Propagation losses (num_samples,)
                - mode_fields: Mode field distributions (num_samples, H, W)
                - index_maps: Refractive index maps (num_samples, H, W)
        """
        print(f"Generating {num_samples} training samples...")
        print(f"Using {'analytical' if self.use_analytical else 'FDTD'} simulation")

        params_list = []
        transmission_list = []
        loss_list = []
        mode_field_list = []
        index_map_list = []
        mode_eff_area_list = []
        mode_ellipticity_list = []

        for i in tqdm(range(num_samples), desc="Generating data"):
            # Generate random parameters
            params = self._sample_random_params()

            # Create geometry
            geometry = WaveguideGeometry(params, grid_resolution=grid_resolution)

            # Simulate
            if self.use_analytical:
                results = self._simulate_analytical(geometry)
            else:
                simulator = WaveguideSimulator(geometry, num_steps=500)
                results = simulator.simulate()

            # Store results
            params_list.append(params.to_vector())
            transmission_list.append(results['transmission'])
            loss_list.append(results['loss_db_cm'])
            mode_field_list.append(results['mode_field'])
            index_map_list.append(geometry.get_refractive_index_map())
            mode_eff_area_list.append(results.get('mode_eff_area', 0))
            mode_ellipticity_list.append(results.get('mode_ellipticity', 1))

        # Convert to arrays
        dataset = {
            'params': np.array(params_list, dtype=np.float32),
            'transmission': np.array(transmission_list, dtype=np.float32),
            'loss_db_cm': np.array(loss_list, dtype=np.float32),
            'mode_eff_area': np.array(mode_eff_area_list, dtype=np.float32),
            'mode_ellipticity': np.array(mode_ellipticity_list, dtype=np.float32),
            'mode_fields': np.array(mode_field_list, dtype=np.float32),
            'index_maps': np.array(index_map_list, dtype=np.float32)
        }

        print(f"\nDataset generated successfully!")
        print(f"Params shape: {dataset['params'].shape}")
        print(f"Mode fields shape: {dataset['mode_fields'].shape}")
        print(f"Transmission range: [{dataset['transmission'].min():.3f}, {dataset['transmission'].max():.3f}]")

        # Save if output path provided
        if output_path:
            self.save_dataset(dataset, output_path)

        return dataset

    def _sample_random_params(self) -> WaveguideParams:
        """Sample random waveguide parameters."""
        params = WaveguideParams(
            width=np.random.uniform(*self.param_ranges['width']),
            height=np.random.uniform(*self.param_ranges['height']),
            length=np.random.uniform(*self.param_ranges['length']),
            core_index=np.random.uniform(*self.param_ranges['core_index']),
            cladding_index=np.random.uniform(*self.param_ranges['cladding_index']),
            wavelength=np.random.uniform(*self.param_ranges['wavelength']),
            taper_angle=np.random.uniform(*self.param_ranges['taper_angle']),
            roughness=np.random.uniform(*self.param_ranges['roughness'])
        )

        # Ensure valid parameters
        if not params.validate():
            return self._sample_random_params()

        return params

    def _simulate_analytical(self, geometry: WaveguideGeometry) -> Dict:
        """Fast analytical simulation (approximation)."""
        params = geometry.params

        # Calculate V-number
        k0 = 2 * np.pi / params.wavelength
        na = np.sqrt(params.core_index**2 - params.cladding_index**2)
        a = params.width / 2
        v_number = k0 * a * na

        # Estimate transmission efficiency
        # Higher for single-mode (V < 2.405), lower for multimode
        if v_number < 2.405:
            base_transmission = 0.85 + 0.1 * (1 - v_number / 2.405)
        else:
            base_transmission = 0.75 - 0.1 * min((v_number - 2.405) / 5, 1)

        # Loss factors
        roughness_loss = params.roughness * 0.05
        length_loss = params.length * 0.01
        taper_loss = abs(params.taper_angle) * 0.02

        transmission = base_transmission - roughness_loss - length_loss - taper_loss
        transmission = np.clip(transmission, 0.1, 0.99)

        # Estimate propagation loss (dB/cm)
        base_loss = 0.5  # Intrinsic loss
        scatter_loss = roughness_loss * 10
        loss_db_cm = base_loss + scatter_loss

        # Calculate mode field
        simulator = WaveguideSimulator(geometry, num_steps=100)
        mode_field = simulator.calculate_mode_field_analytical()

        # Calculate mode metrics
        total_power = np.sum(mode_field ** 2)
        if total_power > 0:
            max_intensity = mode_field.max() ** 2
            mode_eff_area = total_power / max_intensity
        else:
            mode_eff_area = 0.0

        # Mode ellipticity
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
            'transmission': transmission,
            'loss_db_cm': loss_db_cm,
            'mode_field': mode_field,
            'mode_eff_area': mode_eff_area,
            'mode_ellipticity': ellipticity
        }

    def save_dataset(self, dataset: Dict, output_path: str):
        """Save dataset to disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(dataset, f)

        print(f"Dataset saved to {output_path}")

    @staticmethod
    def load_dataset(dataset_path: str) -> Dict:
        """Load dataset from disk."""
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)

        print(f"Dataset loaded from {dataset_path}")
        print(f"Number of samples: {len(dataset['params'])}")

        return dataset

    def generate_test_cases(self, num_cases: int = 10) -> List[WaveguideParams]:
        """Generate interesting test cases for evaluation."""
        test_cases = []

        # Single-mode waveguide
        test_cases.append(WaveguideParams(
            width=400, height=220, length=5.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=0, roughness=0
        ))

        # Wide waveguide
        test_cases.append(WaveguideParams(
            width=600, height=400, length=3.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=0, roughness=0
        ))

        # Tapered waveguide
        test_cases.append(WaveguideParams(
            width=500, height=300, length=5.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=10, roughness=0
        ))

        # Rough surface
        test_cases.append(WaveguideParams(
            width=450, height=250, length=4.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=0, roughness=2.5
        ))

        # Fill remaining with random samples
        while len(test_cases) < num_cases:
            test_cases.append(self._sample_random_params())

        return test_cases
