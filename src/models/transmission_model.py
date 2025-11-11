"""
Transmission Efficiency Prediction Model
========================================

Deep neural network for predicting waveguide transmission efficiency.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple


class TransmissionEfficiencyModel(nn.Module):
    """Neural network for predicting transmission efficiency from waveguide parameters.

    Architecture: MLP with residual connections and batch normalization.
    Input: 8D waveguide parameter vector
    Output: Scalar transmission efficiency (0-1) and auxiliary metrics
    """

    def __init__(self, input_dim: int = 8, hidden_dims: list = None,
                 dropout: float = 0.1):
        """Initialize the model.

        Args:
            input_dim: Dimension of input parameter vector
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate for regularization
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 256, 256, 128, 64]

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims

        # Input layer with batch normalization
        self.input_bn = nn.BatchNorm1d(input_dim)

        # Build encoder layers with residual connections
        layers = []
        in_features = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(self._make_residual_block(
                in_features, hidden_dim, dropout
            ))
            in_features = hidden_dim

        self.encoder = nn.ModuleList(layers)

        # Output heads for different predictions
        self.transmission_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], 32),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Transmission is between 0 and 1
        )

        self.loss_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], 32),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(32, 1),
            nn.Softplus()  # Loss is always positive
        )

        # Auxiliary prediction heads for mode properties
        self.mode_area_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )

        self.ellipticity_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )

    def _make_residual_block(self, in_features: int, out_features: int,
                            dropout: float) -> nn.Module:
        """Create a residual block."""
        return ResidualBlock(in_features, out_features, dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input parameter tensor (batch_size, input_dim)

        Returns:
            Dictionary containing:
                - transmission: Transmission efficiency
                - loss_db_cm: Propagation loss (dB/cm)
                - mode_eff_area: Effective mode area
                - mode_ellipticity: Mode ellipticity
        """
        # Input normalization
        x = self.input_bn(x)

        # Encode through residual blocks
        features = x
        for block in self.encoder:
            features = block(features)

        # Multi-head predictions
        transmission = self.transmission_head(features).squeeze(-1)
        loss_db_cm = self.loss_head(features).squeeze(-1)
        mode_eff_area = self.mode_area_head(features).squeeze(-1)
        mode_ellipticity = self.ellipticity_head(features).squeeze(-1)

        return {
            'transmission': transmission,
            'loss_db_cm': loss_db_cm,
            'mode_eff_area': mode_eff_area,
            'mode_ellipticity': mode_ellipticity,
            'features': features  # For analysis
        }

    def predict(self, params_vector: np.ndarray) -> Dict[str, float]:
        """Make prediction from parameter vector.

        Args:
            params_vector: Waveguide parameters as numpy array

        Returns:
            Dictionary of predictions
        """
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(params_vector).float().unsqueeze(0)
            outputs = self.forward(x)

            results = {
                'transmission': float(outputs['transmission'][0]),
                'loss_db_cm': float(outputs['loss_db_cm'][0]),
                'mode_eff_area': float(outputs['mode_eff_area'][0]),
                'mode_ellipticity': float(outputs['mode_ellipticity'][0])
            }

        return results

    def get_gradients(self, params_vector: np.ndarray) -> Dict[str, np.ndarray]:
        """Calculate gradients of outputs with respect to input parameters.

        Useful for gradient-based optimization.

        Args:
            params_vector: Waveguide parameters as numpy array

        Returns:
            Dictionary of gradients for each output
        """
        self.eval()
        x = torch.from_numpy(params_vector).float().unsqueeze(0)
        x.requires_grad = True

        outputs = self.forward(x)

        gradients = {}
        for key in ['transmission', 'loss_db_cm']:
            if x.grad is not None:
                x.grad.zero_()

            outputs[key].backward(retain_graph=True)
            gradients[key] = x.grad.clone().numpy()[0]

        return gradients


class ResidualBlock(nn.Module):
    """Residual block with batch normalization and dropout."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1):
        super().__init__()

        self.fc1 = nn.Linear(in_features, out_features)
        self.bn1 = nn.BatchNorm1d(out_features)
        self.fc2 = nn.Linear(out_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)

        # Projection layer for residual connection if dimensions differ
        if in_features != out_features:
            self.projection = nn.Linear(in_features, out_features)
        else:
            self.projection = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.fc1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)

        out = self.fc2(out)
        out = self.bn2(out)

        # Add residual connection
        if self.projection is not None:
            residual = self.projection(residual)

        out = out + residual
        out = F.relu(out)

        return out


class TransmissionLoss(nn.Module):
    """Custom loss function for transmission efficiency prediction."""

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        super().__init__()

        if weights is None:
            weights = {
                'transmission': 1.0,
                'loss_db_cm': 0.5,
                'mode_eff_area': 0.3,
                'mode_ellipticity': 0.2
            }

        self.weights = weights

    def forward(self, predictions: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Calculate weighted loss.

        Args:
            predictions: Model predictions
            targets: Ground truth values

        Returns:
            Total weighted loss
        """
        total_loss = 0.0

        # MSE for transmission (main objective)
        if 'transmission' in targets:
            trans_loss = F.mse_loss(predictions['transmission'], targets['transmission'])
            total_loss += self.weights['transmission'] * trans_loss

        # Huber loss for propagation loss (less sensitive to outliers)
        if 'loss_db_cm' in targets:
            loss_loss = F.smooth_l1_loss(predictions['loss_db_cm'], targets['loss_db_cm'])
            total_loss += self.weights['loss_db_cm'] * loss_loss

        # MSE for mode properties
        if 'mode_eff_area' in targets:
            area_loss = F.mse_loss(predictions['mode_eff_area'], targets['mode_eff_area'])
            total_loss += self.weights['mode_eff_area'] * area_loss

        if 'mode_ellipticity' in targets:
            ellip_loss = F.mse_loss(predictions['mode_ellipticity'], targets['mode_ellipticity'])
            total_loss += self.weights['mode_ellipticity'] * ellip_loss

        return total_loss
