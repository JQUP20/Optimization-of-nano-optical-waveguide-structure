"""
Visualization Tools
==================

Tools for visualizing waveguide structures, mode distributions, and optimization results.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import Dict, List, Optional
import sys
sys.path.append('..')
from waveguide.geometry import WaveguideParams, WaveguideGeometry


def visualize_waveguide(params: WaveguideParams, mode_field: Optional[np.ndarray] = None,
                       save_path: Optional[str] = None):
    """Visualize waveguide cross-section and mode field.

    Args:
        params: Waveguide parameters
        mode_field: Optional mode field distribution
        save_path: Path to save figure
    """
    if mode_field is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes = [axes[0], axes[1], None]

    # Create geometry
    geometry = WaveguideGeometry(params, grid_resolution=64)
    index_map = geometry.get_refractive_index_map()

    # Plot 1: Refractive index distribution
    im1 = axes[0].imshow(index_map, cmap='viridis', origin='lower')
    axes[0].set_title('Refractive Index Distribution')
    axes[0].set_xlabel('X (pixels)')
    axes[0].set_ylabel('Y (pixels)')
    plt.colorbar(im1, ax=axes[0], label='Refractive Index')

    # Plot 2: Waveguide schematic
    axes[1].set_xlim(0, 10)
    axes[1].set_ylim(0, 10)
    axes[1].set_aspect('equal')

    # Draw core
    core_width = 4
    core_height = core_width * params.height / params.width
    core_x = (10 - core_width) / 2
    core_y = (10 - core_height) / 2

    core = patches.Rectangle(
        (core_x, core_y), core_width, core_height,
        linewidth=2, edgecolor='blue', facecolor='lightblue',
        label=f'Core (n={params.core_index:.2f})'
    )
    axes[1].add_patch(core)

    # Draw cladding
    cladding = patches.Rectangle(
        (0, 0), 10, 10,
        linewidth=1, edgecolor='gray', facecolor='lightgray',
        alpha=0.3, label=f'Cladding (n={params.cladding_index:.2f})'
    )
    axes[1].add_artist(cladding)
    core.set_zorder(2)

    axes[1].set_title('Waveguide Cross-Section')
    axes[1].set_xlabel(f'Width: {params.width:.0f} nm')
    axes[1].set_ylabel(f'Height: {params.height:.0f} nm')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Mode field (if provided)
    if mode_field is not None and axes[2] is not None:
        im3 = axes[2].imshow(mode_field, cmap='hot', origin='lower')
        axes[2].set_title('Mode Field Distribution')
        axes[2].set_xlabel('X (pixels)')
        axes[2].set_ylabel('Y (pixels)')
        plt.colorbar(im3, ax=axes[2], label='Intensity (a.u.)')

    # Add parameter info
    param_text = (
        f"Parameters:\n"
        f"Width: {params.width:.0f} nm\n"
        f"Height: {params.height:.0f} nm\n"
        f"Length: {params.length:.1f} μm\n"
        f"λ: {params.wavelength:.0f} nm\n"
        f"Taper: {params.taper_angle:.1f}°\n"
        f"Roughness: {params.roughness:.1f} nm"
    )

    fig.text(0.02, 0.98, param_text, transform=fig.transFigure,
             fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def visualize_mode_field(mode_field: np.ndarray, index_map: Optional[np.ndarray] = None,
                        title: str = "Mode Field Distribution",
                        save_path: Optional[str] = None):
    """Visualize mode field distribution.

    Args:
        mode_field: 2D mode field array
        index_map: Optional refractive index map
        title: Plot title
        save_path: Path to save figure
    """
    if index_map is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes = [axes[0], axes[1], None]

    # Plot 1: Mode intensity
    im1 = axes[0].imshow(mode_field, cmap='hot', origin='lower')
    axes[0].set_title('Mode Intensity')
    axes[0].set_xlabel('X (pixels)')
    axes[0].set_ylabel('Y (pixels)')
    plt.colorbar(im1, ax=axes[0], label='Intensity (a.u.)')

    # Plot 2: Mode field with contours
    im2 = axes[1].imshow(mode_field, cmap='hot', origin='lower')
    contours = axes[1].contour(mode_field, levels=5, colors='cyan', alpha=0.6)
    axes[1].clabel(contours, inline=True, fontsize=8)
    axes[1].set_title('Mode Field with Contours')
    axes[1].set_xlabel('X (pixels)')
    axes[1].set_ylabel('Y (pixels)')
    plt.colorbar(im2, ax=axes[1], label='Intensity (a.u.)')

    # Plot 3: Index map overlay (if provided)
    if index_map is not None and axes[2] is not None:
        # Overlay mode field on index map
        im3 = axes[2].imshow(index_map, cmap='viridis', origin='lower', alpha=0.5)
        axes[2].imshow(mode_field, cmap='hot', origin='lower', alpha=0.5)
        axes[2].set_title('Mode Field + Index Map')
        axes[2].set_xlabel('X (pixels)')
        axes[2].set_ylabel('Y (pixels)')

    # Calculate and display statistics
    max_intensity = mode_field.max()
    fwhm = calculate_fwhm(mode_field)

    stats_text = (
        f"Mode Statistics:\n"
        f"Max Intensity: {max_intensity:.3f}\n"
        f"FWHM: {fwhm:.1f} pixels"
    )

    fig.text(0.02, 0.98, stats_text, transform=fig.transFigure,
             fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_optimization_history(history: List[Dict], save_path: Optional[str] = None):
    """Plot optimization history.

    Args:
        history: List of optimization history dictionaries
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Extract data
    iterations = [h['iteration'] if 'iteration' in h else h.get('generation', i)
                  for i, h in enumerate(history)]

    # Plot 1: Fitness/Loss over time
    if 'loss' in history[0]:
        losses = [h['loss'] for h in history]
        axes[0, 0].plot(iterations, losses, 'b-', linewidth=2)
        axes[0, 0].set_ylabel('Loss', color='b')
        axes[0, 0].tick_params(axis='y', labelcolor='b')
    elif 'best_fitness' in history[0]:
        fitness = [h['best_fitness'] for h in history]
        axes[0, 0].plot(iterations, fitness, 'b-', linewidth=2, label='Best')
        if 'avg_fitness' in history[0]:
            avg_fitness = [h['avg_fitness'] for h in history]
            axes[0, 0].plot(iterations, avg_fitness, 'b--', alpha=0.6, label='Average')
        axes[0, 0].set_ylabel('Fitness', color='b')
        axes[0, 0].legend()

    axes[0, 0].set_xlabel('Iteration / Generation')
    axes[0, 0].set_title('Optimization Progress')
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Transmission efficiency
    if 'transmission' in history[0]:
        transmission = [h['transmission'] for h in history]
    elif 'best_objectives' in history[0] and 'transmission' in history[0]['best_objectives']:
        transmission = [h['best_objectives']['transmission'] for h in history]
    else:
        transmission = None

    if transmission:
        axes[0, 1].plot(iterations, transmission, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Iteration / Generation')
        axes[0, 1].set_ylabel('Transmission Efficiency')
        axes[0, 1].set_title('Transmission Efficiency')
        axes[0, 1].set_ylim([0, 1])
        axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Propagation loss
    if 'loss_db_cm' in history[0]:
        loss_db = [h['loss_db_cm'] for h in history]
    elif 'best_objectives' in history[0] and 'loss_db_cm' in history[0]['best_objectives']:
        loss_db = [h['best_objectives']['loss_db_cm'] for h in history]
    else:
        loss_db = None

    if loss_db:
        axes[1, 0].plot(iterations, loss_db, 'r-', linewidth=2)
        axes[1, 0].set_xlabel('Iteration / Generation')
        axes[1, 0].set_ylabel('Propagation Loss (dB/cm)')
        axes[1, 0].set_title('Propagation Loss')
        axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Parameter evolution (select key parameters)
    if 'params' in history[0]:
        params_array = np.array([h['params'] for h in history])
        axes[1, 1].plot(iterations, params_array[:, 0], label='Width')
        axes[1, 1].plot(iterations, params_array[:, 1], label='Height')
        axes[1, 1].set_xlabel('Iteration / Generation')
        axes[1, 1].set_ylabel('Normalized Parameter Value')
        axes[1, 1].set_title('Parameter Evolution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_training_curves(train_losses: List[float], val_losses: List[float],
                        metric_name: str = "Loss", save_path: Optional[str] = None):
    """Plot training and validation curves.

    Args:
        train_losses: Training losses
        val_losses: Validation losses
        metric_name: Name of the metric
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, 'b-', linewidth=2, label='Training')
    ax.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation')

    ax.set_xlabel('Epoch')
    ax.set_ylabel(metric_name)
    ax.set_title(f'{metric_name} vs. Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def calculate_fwhm(field: np.ndarray) -> float:
    """Calculate full width at half maximum of mode field."""
    max_val = field.max()
    half_max = max_val / 2

    # Find center
    center_y, center_x = np.unravel_index(field.argmax(), field.shape)

    # Calculate width in x direction
    row = field[center_y, :]
    above_half = row > half_max
    if above_half.sum() > 0:
        width = above_half.sum()
    else:
        width = 0

    return width


def plot_pareto_front(pareto_individuals: List, save_path: Optional[str] = None):
    """Plot Pareto front for multi-objective optimization.

    Args:
        pareto_individuals: List of Pareto-optimal individuals
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    transmissions = [ind.objectives['transmission'] for ind in pareto_individuals]
    losses = [ind.objectives['loss_db_cm'] for ind in pareto_individuals]

    ax.scatter(transmissions, losses, s=100, c='blue', alpha=0.6, edgecolors='black')

    ax.set_xlabel('Transmission Efficiency', fontsize=12)
    ax.set_ylabel('Propagation Loss (dB/cm)', fontsize=12)
    ax.set_title('Pareto Front: Transmission vs. Loss', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Annotate points
    for i, ind in enumerate(pareto_individuals):
        ax.annotate(f'{i+1}',
                   (transmissions[i], losses[i]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()
