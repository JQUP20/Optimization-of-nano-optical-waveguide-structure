"""
Mode Distribution Prediction Model
==================================

Deep neural network for predicting 2D mode field distributions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class ModeDistributionModel(nn.Module):
    """Conditional generator network for predicting mode field distributions.

    Architecture: Parameter encoder + Deconvolutional decoder
    Input: 8D waveguide parameter vector
    Output: 2D mode field distribution (64x64)
    """

    def __init__(self, input_dim: int = 8, output_size: int = 64,
                 latent_dim: int = 256, base_channels: int = 64):
        """Initialize the model.

        Args:
            input_dim: Dimension of input parameter vector
            output_size: Size of output mode field (output_size x output_size)
            latent_dim: Dimension of latent representation
            base_channels: Base number of channels for decoder
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_size = output_size
        self.latent_dim = latent_dim

        # Parameter encoder: Convert parameters to latent representation
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),

            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2)
        )

        # Calculate initial spatial size for decoder
        # We'll start from 4x4 and upsample to 64x64
        self.initial_size = 4
        num_upsample = int(np.log2(output_size / self.initial_size))

        # Project latent vector to initial spatial feature map
        self.projection = nn.Sequential(
            nn.Linear(latent_dim, base_channels * 8 * self.initial_size * self.initial_size),
            nn.BatchNorm1d(base_channels * 8 * self.initial_size * self.initial_size),
            nn.LeakyReLU(0.2)
        )

        # Decoder: Upsampling layers
        decoder_layers = []
        in_channels = base_channels * 8

        for i in range(num_upsample):
            out_channels = in_channels // 2 if i < num_upsample - 1 else base_channels
            decoder_layers.append(
                DecoderBlock(in_channels, out_channels, upsample=True)
            )
            in_channels = out_channels

        self.decoder = nn.Sequential(*decoder_layers)

        # Final output layer
        self.output_layer = nn.Sequential(
            nn.Conv2d(base_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()  # Mode field is normalized to [0, 1]
        )

        # Refractive index map decoder (auxiliary output)
        self.index_decoder = nn.Sequential(
            nn.Conv2d(base_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input parameter tensor (batch_size, input_dim)

        Returns:
            Tuple of (mode_field, refractive_index_map)
            - mode_field: (batch_size, 1, output_size, output_size)
            - refractive_index_map: (batch_size, 1, output_size, output_size)
        """
        batch_size = x.size(0)

        # Encode parameters to latent representation
        latent = self.encoder(x)

        # Project to spatial feature map
        features = self.projection(latent)
        features = features.view(
            batch_size, -1, self.initial_size, self.initial_size
        )

        # Decode to mode field
        features = self.decoder(features)

        # Generate outputs
        mode_field = self.output_layer(features)
        index_map = self.index_decoder(features)

        return mode_field, index_map

    def predict(self, params_vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Make prediction from parameter vector.

        Args:
            params_vector: Waveguide parameters as numpy array

        Returns:
            Tuple of (mode_field, refractive_index_map) as numpy arrays
        """
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(params_vector).float().unsqueeze(0)
            mode_field, index_map = self.forward(x)

            mode_field = mode_field.squeeze().cpu().numpy()
            index_map = index_map.squeeze().cpu().numpy()

        return mode_field, index_map

    def predict_batch(self, params_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions for a batch of parameters.

        Args:
            params_batch: Batch of waveguide parameters (N, input_dim)

        Returns:
            Tuple of (mode_fields, index_maps) as numpy arrays
        """
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(params_batch).float()
            mode_fields, index_maps = self.forward(x)

            mode_fields = mode_fields.squeeze(1).cpu().numpy()
            index_maps = index_maps.squeeze(1).cpu().numpy()

        return mode_fields, index_maps


class DecoderBlock(nn.Module):
    """Decoder block with optional upsampling."""

    def __init__(self, in_channels: int, out_channels: int,
                 upsample: bool = True, kernel_size: int = 3):
        super().__init__()

        self.upsample = upsample

        if upsample:
            # Upsampling + convolution
            self.upsample_layer = nn.Upsample(scale_factor=2, mode='nearest')
            self.conv1 = nn.Conv2d(in_channels, out_channels,
                                   kernel_size=kernel_size, padding=kernel_size // 2)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels,
                                   kernel_size=kernel_size, padding=kernel_size // 2)

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Residual connection
        if in_channels != out_channels or upsample:
            if upsample:
                self.residual = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(in_channels, out_channels, kernel_size=1)
                )
            else:
                self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        if self.upsample:
            out = self.upsample_layer(x)
            out = self.conv1(out)
        else:
            out = self.conv1(x)

        out = self.bn1(out)
        out = F.leaky_relu(out, 0.2)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.residual is not None:
            residual = self.residual(residual)

        out = out + residual
        out = F.leaky_relu(out, 0.2)

        return out


class ModeDistributionLoss(nn.Module):
    """Custom loss function for mode distribution prediction."""

    def __init__(self, use_perceptual: bool = True,
                 weights: Optional[dict] = None):
        super().__init__()

        if weights is None:
            weights = {
                'mse': 1.0,
                'ssim': 0.5,
                'gradient': 0.3,
                'index_map': 0.2
            }

        self.weights = weights
        self.use_perceptual = use_perceptual

    def forward(self, pred_mode: torch.Tensor, target_mode: torch.Tensor,
                pred_index: Optional[torch.Tensor] = None,
                target_index: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Calculate loss.

        Args:
            pred_mode: Predicted mode field
            target_mode: Ground truth mode field
            pred_index: Predicted refractive index map (optional)
            target_index: Ground truth refractive index map (optional)

        Returns:
            Total loss
        """
        total_loss = 0.0

        # MSE loss
        mse_loss = F.mse_loss(pred_mode, target_mode)
        total_loss += self.weights['mse'] * mse_loss

        # SSIM-like loss
        ssim_loss = 1.0 - self._ssim(pred_mode, target_mode)
        total_loss += self.weights['ssim'] * ssim_loss

        # Gradient loss (encourage sharp mode boundaries)
        grad_loss = self._gradient_loss(pred_mode, target_mode)
        total_loss += self.weights['gradient'] * grad_loss

        # Index map loss (if provided)
        if pred_index is not None and target_index is not None:
            index_loss = F.mse_loss(pred_index, target_index)
            total_loss += self.weights['index_map'] * index_loss

        return total_loss

    def _ssim(self, x: torch.Tensor, y: torch.Tensor,
              window_size: int = 11) -> torch.Tensor:
        """Simplified SSIM calculation."""
        # Use average pooling as approximation of Gaussian filter
        pool = nn.AvgPool2d(window_size, stride=1, padding=window_size // 2)

        mu_x = pool(x)
        mu_y = pool(y)

        sigma_x = pool(x ** 2) - mu_x ** 2
        sigma_y = pool(y ** 2) - mu_y ** 2
        sigma_xy = pool(x * y) - mu_x * mu_y

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                   ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))

        return ssim_map.mean()

    def _gradient_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate gradient difference loss."""
        # Sobel filters
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)

        # Calculate gradients
        pred_grad_x = F.conv2d(pred, sobel_x, padding=1)
        pred_grad_y = F.conv2d(pred, sobel_y, padding=1)

        target_grad_x = F.conv2d(target, sobel_x, padding=1)
        target_grad_y = F.conv2d(target, sobel_y, padding=1)

        # L1 loss on gradients
        loss = F.l1_loss(pred_grad_x, target_grad_x) + \
               F.l1_loss(pred_grad_y, target_grad_y)

        return loss
