"""
Train Mode Distribution Model
=============================

Training script for the mode field distribution prediction model.
"""

import sys
sys.path.append('../src')

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path

from models.mode_model import ModeDistributionModel, ModeDistributionLoss
from utils.data_generator import DataGenerator
from utils.visualization import plot_training_curves


class ModeFieldDataset(Dataset):
    """PyTorch dataset for mode field data."""

    def __init__(self, data_dict):
        self.params = torch.from_numpy(data_dict['params']).float()
        self.mode_fields = torch.from_numpy(data_dict['mode_fields']).float().unsqueeze(1)
        self.index_maps = torch.from_numpy(data_dict['index_maps']).float().unsqueeze(1)

    def __len__(self):
        return len(self.params)

    def __getitem__(self, idx):
        return {
            'params': self.params[idx],
            'mode_field': self.mode_fields[idx],
            'index_map': self.index_maps[idx]
        }


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        # Move to device
        params = batch['params'].to(device)
        target_mode = batch['mode_field'].to(device)
        target_index = batch['index_map'].to(device)

        # Forward pass
        optimizer.zero_grad()
        pred_mode, pred_index = model(params)

        # Calculate loss
        loss = criterion(pred_mode, target_mode, pred_index, target_index)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
            target_mode = batch['mode_field'].to(device)
            target_index = batch['index_map'].to(device)

            pred_mode, pred_index = model(params)
            loss = criterion(pred_mode, target_mode, pred_index, target_index)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def main():
    """Main training function."""
    # Configuration
    NUM_SAMPLES = 5000
    BATCH_SIZE = 16
    NUM_EPOCHS = 150
    LEARNING_RATE = 0.0005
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
            output_path=data_path,
            grid_resolution=64
        )

    # Create dataset
    dataset = ModeFieldDataset(dataset_dict)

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
    model = ModeDistributionModel(
        input_dim=8,
        output_size=64,
        latent_dim=256,
        base_channels=64
    ).to(DEVICE)

    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = ModeDistributionLoss(use_perceptual=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=15, factor=0.5, verbose=True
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
            }, '../models/best_mode_model.pth')
            print(f"  -> Saved best model (val_loss: {val_loss:.6f})")

        # Save visualizations periodically
        if (epoch + 1) % 20 == 0:
            print("  Saving example predictions...")
            save_example_predictions(model, val_loader, DEVICE, epoch)

    # Save final model
    torch.save({
        'epoch': NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
    }, '../models/final_mode_model.pth')

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("=" * 60)

    # Plot training curves
    print("\nPlotting training curves...")
    plot_training_curves(train_losses, val_losses, metric_name="Loss")


def save_example_predictions(model, dataloader, device, epoch):
    """Save example predictions for visualization."""
    import matplotlib.pyplot as plt

    model.eval()
    with torch.no_grad():
        # Get one batch
        batch = next(iter(dataloader))
        params = batch['params'][:4].to(device)
        target_mode = batch['mode_field'][:4].cpu().numpy()

        # Predict
        pred_mode, pred_index = model(params)
        pred_mode = pred_mode.cpu().numpy()

        # Plot
        fig, axes = plt.subplots(4, 2, figsize=(8, 12))

        for i in range(4):
            axes[i, 0].imshow(target_mode[i, 0], cmap='hot', origin='lower')
            axes[i, 0].set_title(f'Target {i+1}')
            axes[i, 0].axis('off')

            axes[i, 1].imshow(pred_mode[i, 0], cmap='hot', origin='lower')
            axes[i, 1].set_title(f'Predicted {i+1}')
            axes[i, 1].axis('off')

        plt.suptitle(f'Epoch {epoch+1}')
        plt.tight_layout()

        output_dir = Path('../outputs')
        output_dir.mkdir(exist_ok=True)
        plt.savefig(output_dir / f'predictions_epoch_{epoch+1}.png', dpi=100)
        plt.close()


if __name__ == '__main__':
    main()
