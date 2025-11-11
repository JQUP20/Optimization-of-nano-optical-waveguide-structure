"""
Train Transmission Efficiency Model
===================================

Training script for the transmission efficiency prediction model.
"""

import sys
sys.path.append('../src')

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path

from models.transmission_model import TransmissionEfficiencyModel, TransmissionLoss
from utils.data_generator import DataGenerator
from utils.visualization import plot_training_curves


class WaveguideDataset(Dataset):
    """PyTorch dataset for waveguide data."""

    def __init__(self, data_dict):
        self.params = torch.from_numpy(data_dict['params']).float()
        self.transmission = torch.from_numpy(data_dict['transmission']).float()
        self.loss_db_cm = torch.from_numpy(data_dict['loss_db_cm']).float()
        self.mode_eff_area = torch.from_numpy(data_dict['mode_eff_area']).float()
        self.mode_ellipticity = torch.from_numpy(data_dict['mode_ellipticity']).float()

    def __len__(self):
        return len(self.params)

    def __getitem__(self, idx):
        return {
            'params': self.params[idx],
            'transmission': self.transmission[idx],
            'loss_db_cm': self.loss_db_cm[idx],
            'mode_eff_area': self.mode_eff_area[idx],
            'mode_ellipticity': self.mode_ellipticity[idx]
        }


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        # Move to device
        params = batch['params'].to(device)
        targets = {
            'transmission': batch['transmission'].to(device),
            'loss_db_cm': batch['loss_db_cm'].to(device),
            'mode_eff_area': batch['mode_eff_area'].to(device),
            'mode_ellipticity': batch['mode_ellipticity'].to(device)
        }

        # Forward pass
        optimizer.zero_grad()
        predictions = model(params)

        # Calculate loss
        loss = criterion(predictions, targets)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            params = batch['params'].to(device)
            targets = {
                'transmission': batch['transmission'].to(device),
                'loss_db_cm': batch['loss_db_cm'].to(device),
                'mode_eff_area': batch['mode_eff_area'].to(device),
                'mode_ellipticity': batch['mode_ellipticity'].to(device)
            }

            predictions = model(params)
            loss = criterion(predictions, targets)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def main():
    """Main training function."""
    # Configuration
    NUM_SAMPLES = 5000
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {DEVICE}")
    print("=" * 60)

    # Generate or load dataset
    data_path = Path('../data/training_data.pkl')

    if data_path.exists():
        print("Loading existing dataset...")
        generator = DataGenerator()
        dataset_dict = generator.load_dataset(data_path)
    else:
        print("Generating new dataset...")
        generator = DataGenerator(use_analytical=True)
        dataset_dict = generator.generate_dataset(
            num_samples=NUM_SAMPLES,
            output_path=data_path
        )

    # Create dataset
    dataset = WaveguideDataset(dataset_dict)

    # Split into train and validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"\nDataset split:")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Create model
    model = TransmissionEfficiencyModel(
        input_dim=8,
        hidden_dims=[128, 256, 256, 128, 64],
        dropout=0.1
    ).to(DEVICE)

    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = TransmissionLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5, verbose=True
    )

    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        train_losses.append(train_loss)

        # Validate
        val_loss = validate(model, val_loader, criterion, DEVICE)
        val_losses.append(val_loss)

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Print progress
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}: "
              f"Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, '../models/best_transmission_model.pth')
            print(f"  -> Saved best model (val_loss: {val_loss:.6f})")

    # Save final model
    torch.save({
        'epoch': NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
    }, '../models/final_transmission_model.pth')

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("=" * 60)

    # Plot training curves
    print("\nPlotting training curves...")
    plot_training_curves(train_losses, val_losses, metric_name="Loss")

    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    model.eval()
    predictions_list = []
    targets_list = []

    with torch.no_grad():
        for batch in val_loader:
            params = batch['params'].to(DEVICE)
            predictions = model(params)

            predictions_list.append(predictions['transmission'].cpu().numpy())
            targets_list.append(batch['transmission'].numpy())

    predictions_array = np.concatenate(predictions_list)
    targets_array = np.concatenate(targets_list)

    # Calculate metrics
    mse = np.mean((predictions_array - targets_array) ** 2)
    mae = np.mean(np.abs(predictions_array - targets_array))
    r2 = 1 - mse / np.var(targets_array)

    print(f"\nValidation Metrics:")
    print(f"  MSE: {mse:.6f}")
    print(f"  MAE: {mae:.6f}")
    print(f"  R²: {r2:.6f}")


if __name__ == '__main__':
    main()
