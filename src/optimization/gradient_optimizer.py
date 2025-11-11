"""
Gradient-based Optimization
===========================

Uses backpropagation through the trained model to optimize waveguide parameters.
"""

import numpy as np
import torch
import torch.optim as optim
from typing import Dict, Optional, Callable, List
from dataclasses import dataclass
import sys
sys.path.append('..')
from waveguide.geometry import WaveguideParams


@dataclass
class OptimizationConfig:
    """Configuration for gradient-based optimization."""
    max_iterations: int = 1000
    learning_rate: float = 0.01
    tolerance: float = 1e-6
    patience: int = 50
    min_transmission: float = 0.8
    max_loss_db_cm: float = 5.0

    # Parameter bounds (normalized)
    param_bounds: Dict[str, tuple] = None

    def __post_init__(self):
        if self.param_bounds is None:
            # Default bounds for normalized parameters
            self.param_bounds = {
                'width': (0.2, 0.8),  # 200-800 nm
                'height': (0.2, 0.8),  # 200-800 nm
                'length': (0.1, 1.0),  # 1-10 μm
                'core_index': (0.7, 1.0),  # 2.8-4.0
                'cladding_index': (0.5, 0.9),  # 1.0-1.8
                'wavelength': (0.6, 0.9),  # 1200-1800 nm
                'taper_angle': (0.0, 0.5),  # 0-22.5 degrees
                'roughness': (0.0, 0.3)  # 0-3 nm
            }


class GradientOptimizer:
    """Gradient-based optimizer using trained neural network models.

    Optimizes waveguide parameters to maximize transmission efficiency
    while satisfying constraints on loss and other properties.
    """

    def __init__(self, transmission_model,
                 mode_model=None,
                 config: Optional[OptimizationConfig] = None):
        """Initialize optimizer.

        Args:
            transmission_model: Trained TransmissionEfficiencyModel
            mode_model: Trained ModeDistributionModel (optional)
            config: Optimization configuration
        """
        self.transmission_model = transmission_model
        self.mode_model = mode_model
        self.config = config or OptimizationConfig()

        self.transmission_model.eval()
        if self.mode_model is not None:
            self.mode_model.eval()

        self.history = []

    def optimize(self, initial_params: WaveguideParams,
                 objective: str = 'maximize_transmission',
                 constraints: Optional[Dict[str, float]] = None) -> WaveguideParams:
        """Optimize waveguide parameters.

        Args:
            initial_params: Starting parameters
            objective: Optimization objective
                - 'maximize_transmission': Maximize transmission efficiency
                - 'minimize_loss': Minimize propagation loss
                - 'custom': Use custom objective function
            constraints: Additional constraints

        Returns:
            Optimized parameters
        """
        # Convert to normalized parameter vector
        params_tensor = torch.from_numpy(
            initial_params.to_vector()
        ).float().requires_grad_(True)

        # Setup optimizer
        optimizer = optim.Adam([params_tensor], lr=self.config.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=20, factor=0.5
        )

        best_loss = float('inf')
        best_params = params_tensor.clone().detach()
        patience_counter = 0

        print(f"Starting optimization with objective: {objective}")
        print(f"Initial parameters: {initial_params}")

        for iteration in range(self.config.max_iterations):
            optimizer.zero_grad()

            # Forward pass through model
            predictions = self.transmission_model(params_tensor.unsqueeze(0))

            # Calculate objective loss
            if objective == 'maximize_transmission':
                # Minimize negative transmission
                obj_loss = -predictions['transmission'][0]
            elif objective == 'minimize_loss':
                # Minimize propagation loss
                obj_loss = predictions['loss_db_cm'][0]
            else:
                raise ValueError(f"Unknown objective: {objective}")

            # Add constraint penalties
            constraint_loss = self._calculate_constraint_penalty(
                predictions, constraints
            )

            # Add boundary penalties
            boundary_loss = self._calculate_boundary_penalty(params_tensor)

            # Total loss
            total_loss = obj_loss + constraint_loss + boundary_loss

            # Backward pass
            total_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_([params_tensor], max_norm=1.0)

            # Update parameters
            optimizer.step()

            # Project parameters to valid range
            with torch.no_grad():
                params_tensor.clamp_(0.0, 1.0)

            # Learning rate scheduling
            scheduler.step(total_loss)

            # Track best result
            if total_loss < best_loss:
                best_loss = total_loss
                best_params = params_tensor.clone().detach()
                patience_counter = 0
            else:
                patience_counter += 1

            # Log progress
            if iteration % 100 == 0:
                print(f"Iteration {iteration}: Loss = {total_loss.item():.6f}, "
                      f"Transmission = {predictions['transmission'][0].item():.4f}, "
                      f"Loss (dB/cm) = {predictions['loss_db_cm'][0].item():.4f}")

            # Store history
            self.history.append({
                'iteration': iteration,
                'loss': total_loss.item(),
                'transmission': predictions['transmission'][0].item(),
                'loss_db_cm': predictions['loss_db_cm'][0].item(),
                'params': params_tensor.detach().numpy().copy()
            })

            # Early stopping
            if patience_counter >= self.config.patience:
                print(f"Early stopping at iteration {iteration}")
                break

            # Convergence check
            if iteration > 0 and abs(total_loss.item()) < self.config.tolerance:
                print(f"Converged at iteration {iteration}")
                break

        # Convert best parameters back to WaveguideParams
        optimized_params = WaveguideParams.from_vector(
            best_params.numpy()
        )

        print(f"\nOptimization complete!")
        print(f"Optimized parameters: {optimized_params}")

        # Final evaluation
        final_predictions = self.transmission_model.predict(best_params.numpy())
        print(f"Final transmission: {final_predictions['transmission']:.4f}")
        print(f"Final loss: {final_predictions['loss_db_cm']:.4f} dB/cm")

        return optimized_params

    def _calculate_constraint_penalty(self, predictions: Dict[str, torch.Tensor],
                                     constraints: Optional[Dict[str, float]]) -> torch.Tensor:
        """Calculate penalty for constraint violations."""
        penalty = torch.tensor(0.0, requires_grad=True)

        if constraints is None:
            constraints = {}

        # Default constraints
        if 'min_transmission' in constraints:
            min_trans = constraints['min_transmission']
            trans = predictions['transmission'][0]
            if trans < min_trans:
                penalty = penalty + 10.0 * (min_trans - trans) ** 2

        if 'max_loss_db_cm' in constraints:
            max_loss = constraints['max_loss_db_cm']
            loss = predictions['loss_db_cm'][0]
            if loss > max_loss:
                penalty = penalty + 1.0 * (loss - max_loss) ** 2

        return penalty

    def _calculate_boundary_penalty(self, params: torch.Tensor) -> torch.Tensor:
        """Penalize parameters near boundaries."""
        penalty = torch.tensor(0.0, requires_grad=True)

        # Soft boundary constraints
        for i, (param_name, (lower, upper)) in enumerate(self.config.param_bounds.items()):
            if i >= len(params):
                break

            # Penalty for being too close to boundaries
            if params[i] < lower + 0.05:
                penalty = penalty + 0.5 * (lower + 0.05 - params[i]) ** 2
            if params[i] > upper - 0.05:
                penalty = penalty + 0.5 * (params[i] - (upper - 0.05)) ** 2

        return penalty

    def get_optimization_history(self) -> List[Dict]:
        """Get optimization history."""
        return self.history

    def multi_start_optimize(self, num_starts: int = 10,
                            param_ranges: Optional[Dict] = None) -> WaveguideParams:
        """Run optimization from multiple random starting points.

        Args:
            num_starts: Number of random starting points
            param_ranges: Ranges for parameter initialization

        Returns:
            Best optimized parameters across all runs
        """
        best_result = None
        best_transmission = 0.0

        for i in range(num_starts):
            print(f"\n=== Starting optimization run {i+1}/{num_starts} ===")

            # Generate random starting parameters
            initial_params = self._generate_random_params(param_ranges)

            # Run optimization
            result = self.optimize(initial_params)

            # Evaluate result
            predictions = self.transmission_model.predict(result.to_vector())
            transmission = predictions['transmission']

            if transmission > best_transmission:
                best_transmission = transmission
                best_result = result
                print(f"New best transmission: {best_transmission:.4f}")

        return best_result

    def _generate_random_params(self, param_ranges: Optional[Dict] = None) -> WaveguideParams:
        """Generate random waveguide parameters."""
        if param_ranges is None:
            param_ranges = {
                'width': (200, 800),
                'height': (200, 800),
                'length': (1, 10),
                'core_index': (2.8, 4.0),
                'cladding_index': (1.0, 1.8),
                'wavelength': (1200, 1800),
                'taper_angle': (0, 20),
                'roughness': (0, 3)
            }

        return WaveguideParams(
            width=np.random.uniform(*param_ranges['width']),
            height=np.random.uniform(*param_ranges['height']),
            length=np.random.uniform(*param_ranges['length']),
            core_index=np.random.uniform(*param_ranges['core_index']),
            cladding_index=np.random.uniform(*param_ranges['cladding_index']),
            wavelength=np.random.uniform(*param_ranges['wavelength']),
            taper_angle=np.random.uniform(*param_ranges['taper_angle']),
            roughness=np.random.uniform(*param_ranges['roughness'])
        )
