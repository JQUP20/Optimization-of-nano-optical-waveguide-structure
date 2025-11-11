"""
Optimize Waveguide Design
=========================

Example script demonstrating waveguide optimization using trained models.
"""

import sys
sys.path.append('../src')

import torch
import numpy as np
from pathlib import Path

from models.transmission_model import TransmissionEfficiencyModel
from models.mode_model import ModeDistributionModel
from optimization.gradient_optimizer import GradientOptimizer, OptimizationConfig
from optimization.evolutionary_optimizer import EvolutionaryOptimizer, EvolutionaryConfig
from waveguide.geometry import WaveguideParams
from utils.visualization import (
    visualize_waveguide,
    visualize_mode_field,
    plot_optimization_history
)


def load_models():
    """Load trained models."""
    print("Loading trained models...")

    # Load transmission model
    transmission_model = TransmissionEfficiencyModel(
        input_dim=8,
        hidden_dims=[128, 256, 256, 128, 64],
        dropout=0.1
    )

    trans_checkpoint = torch.load('../models/best_transmission_model.pth',
                                  map_location='cpu')
    transmission_model.load_state_dict(trans_checkpoint['model_state_dict'])
    transmission_model.eval()

    print("  ✓ Transmission model loaded")

    # Load mode model (optional)
    mode_model = None
    mode_path = Path('../models/best_mode_model.pth')
    if mode_path.exists():
        mode_model = ModeDistributionModel(
            input_dim=8,
            output_size=64,
            latent_dim=256,
            base_channels=64
        )

        mode_checkpoint = torch.load(mode_path, map_location='cpu')
        mode_model.load_state_dict(mode_checkpoint['model_state_dict'])
        mode_model.eval()

        print("  ✓ Mode model loaded")
    else:
        print("  ⚠ Mode model not found, skipping")

    return transmission_model, mode_model


def optimize_with_gradient_method():
    """Optimize using gradient-based method."""
    print("\n" + "=" * 60)
    print("GRADIENT-BASED OPTIMIZATION")
    print("=" * 60)

    # Load models
    transmission_model, mode_model = load_models()

    # Initial design (suboptimal)
    initial_params = WaveguideParams(
        width=300,  # nm
        height=250,  # nm
        length=5.0,  # μm
        core_index=3.48,
        cladding_index=1.44,
        wavelength=1550,
        taper_angle=5,
        roughness=2.0
    )

    print("\nInitial design:")
    print(f"  {initial_params}")

    # Evaluate initial design
    initial_results = transmission_model.predict(initial_params.to_vector())
    print(f"\nInitial performance:")
    print(f"  Transmission: {initial_results['transmission']:.4f}")
    print(f"  Loss: {initial_results['loss_db_cm']:.4f} dB/cm")

    # Setup optimizer
    config = OptimizationConfig(
        max_iterations=1000,
        learning_rate=0.01,
        patience=50,
        min_transmission=0.85
    )

    optimizer = GradientOptimizer(
        transmission_model=transmission_model,
        mode_model=mode_model,
        config=config
    )

    # Run optimization
    optimized_params = optimizer.optimize(
        initial_params=initial_params,
        objective='maximize_transmission',
        constraints={'min_transmission': 0.85}
    )

    # Evaluate optimized design
    optimized_results = transmission_model.predict(optimized_params.to_vector())
    print(f"\nOptimized design:")
    print(f"  {optimized_params}")
    print(f"\nOptimized performance:")
    print(f"  Transmission: {optimized_results['transmission']:.4f}")
    print(f"  Loss: {optimized_results['loss_db_cm']:.4f} dB/cm")

    print(f"\nImprovement:")
    print(f"  Transmission: {(optimized_results['transmission'] - initial_results['transmission']) * 100:.2f}%")

    # Visualize optimization history
    history = optimizer.get_optimization_history()
    plot_optimization_history(history, save_path='../outputs/gradient_optimization_history.png')

    # Visualize final design
    if mode_model is not None:
        mode_field, _ = mode_model.predict(optimized_params.to_vector())
        visualize_waveguide(optimized_params, mode_field,
                          save_path='../outputs/optimized_waveguide_gradient.png')

    return optimized_params


def optimize_with_evolutionary_method():
    """Optimize using evolutionary algorithm."""
    print("\n" + "=" * 60)
    print("EVOLUTIONARY OPTIMIZATION")
    print("=" * 60)

    # Load models
    transmission_model, mode_model = load_models()

    # Setup optimizer
    config = EvolutionaryConfig(
        population_size=50,
        num_generations=100,
        mutation_rate=0.1,
        crossover_rate=0.7,
        elite_fraction=0.1
    )

    optimizer = EvolutionaryOptimizer(
        transmission_model=transmission_model,
        mode_model=mode_model,
        config=config
    )

    # Run optimization
    optimized_params = optimizer.optimize(
        objective='maximize_transmission',
        constraints={'min_transmission': 0.85}
    )

    # Evaluate optimized design
    optimized_results = transmission_model.predict(optimized_params.to_vector())
    print(f"\nBest individual:")
    print(f"  {optimized_params}")
    print(f"\nPerformance:")
    print(f"  Transmission: {optimized_results['transmission']:.4f}")
    print(f"  Loss: {optimized_results['loss_db_cm']:.4f} dB/cm")

    # Visualize optimization history
    history = optimizer.get_optimization_history()
    plot_optimization_history(history, save_path='../outputs/evolutionary_optimization_history.png')

    # Visualize final design
    if mode_model is not None:
        mode_field, _ = mode_model.predict(optimized_params.to_vector())
        visualize_waveguide(optimized_params, mode_field,
                          save_path='../outputs/optimized_waveguide_evolutionary.png')

    # Get Pareto front (multi-objective)
    print("\nComputing Pareto front...")
    pareto_front = optimizer.get_pareto_front()
    print(f"  Pareto front size: {len(pareto_front)}")

    if len(pareto_front) > 0:
        from utils.visualization import plot_pareto_front
        plot_pareto_front(pareto_front, save_path='../outputs/pareto_front.png')

    return optimized_params


def compare_designs():
    """Compare multiple designs."""
    print("\n" + "=" * 60)
    print("DESIGN COMPARISON")
    print("=" * 60)

    # Load models
    transmission_model, mode_model = load_models()

    # Define test designs
    designs = {
        'Standard': WaveguideParams(
            width=450, height=220, length=5.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=0, roughness=0
        ),
        'Wide': WaveguideParams(
            width=600, height=400, length=5.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=0, roughness=0
        ),
        'Tapered': WaveguideParams(
            width=500, height=300, length=5.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=10, roughness=0
        ),
        'Rough': WaveguideParams(
            width=450, height=220, length=5.0,
            core_index=3.48, cladding_index=1.44,
            wavelength=1550, taper_angle=0, roughness=2.5
        )
    }

    print("\nEvaluating designs:\n")
    results = {}

    for name, params in designs.items():
        pred = transmission_model.predict(params.to_vector())
        results[name] = pred

        print(f"{name}:")
        print(f"  Transmission: {pred['transmission']:.4f}")
        print(f"  Loss: {pred['loss_db_cm']:.4f} dB/cm")
        print(f"  Mode area: {pred['mode_eff_area']:.2f}")
        print(f"  Ellipticity: {pred['mode_ellipticity']:.2f}")
        print()

    # Find best design
    best_design = max(results.items(), key=lambda x: x[1]['transmission'])
    print(f"Best design: {best_design[0]} (transmission: {best_design[1]['transmission']:.4f})")


def main():
    """Main function."""
    print("\n" + "=" * 60)
    print("WAVEGUIDE OPTIMIZATION DEMO")
    print("=" * 60)

    # Create output directory
    output_dir = Path('../outputs')
    output_dir.mkdir(exist_ok=True)

    # Check if models exist
    model_path = Path('../models/best_transmission_model.pth')
    if not model_path.exists():
        print("\n⚠ ERROR: Trained models not found!")
        print("Please run train_transmission_model.py first to train the models.")
        return

    # Run optimizations
    try:
        # Compare initial designs
        compare_designs()

        # Gradient-based optimization
        optimized_gradient = optimize_with_gradient_method()

        # Evolutionary optimization
        optimized_evolutionary = optimize_with_evolutionary_method()

        print("\n" + "=" * 60)
        print("OPTIMIZATION COMPLETE!")
        print("=" * 60)
        print("\nResults saved to ../outputs/")

    except Exception as e:
        print(f"\n⚠ Error during optimization: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
