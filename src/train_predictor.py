"""
Training script for property prediction models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch_geometric.loader import DataLoader as GeometricDataLoader
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

from models.gnn_predictor import CGCNNPredictor, MultiPropertyPredictor
from graph_builder import CrystalGraphDataset, CrystalGraphBuilder


class PropertyPredictorTrainer:
    """
    Trainer for property prediction models.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        property_names: list,
        device: str = 'cuda',
        lr: float = 1e-3,
        save_dir: str = 'models',
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.property_names = property_names
        self.device = device

        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch in pbar:
            batch = batch.to(self.device)

            # Forward pass
            if isinstance(self.model, MultiPropertyPredictor):
                predictions = self.model(batch, return_dict=False)

                # Compute loss for each property
                targets = []
                for prop_name in self.property_names:
                    if hasattr(batch, prop_name) and batch[prop_name] is not None:
                        targets.append(batch[prop_name])
                    else:
                        targets.append(torch.zeros(batch.num_graphs, 1, device=self.device))

                targets = torch.cat(targets, dim=-1)

                # Remove NaN values
                mask = ~torch.isnan(targets)
                loss = ((predictions - targets)[mask] ** 2).mean()

            else:
                # Single property prediction
                predictions = self.model(batch)
                target_prop = self.property_names[0]

                if hasattr(batch, target_prop) and batch[target_prop] is not None:
                    targets = batch[target_prop]
                    mask = ~torch.isnan(targets)
                    loss = ((predictions - targets)[mask] ** 2).mean()
                else:
                    continue

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': loss.item()})

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        return avg_loss

    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Validate model."""
        self.model.eval()
        total_loss = 0
        num_batches = 0

        # Collect predictions and targets for metrics
        all_predictions = {prop: [] for prop in self.property_names}
        all_targets = {prop: [] for prop in self.property_names}

        with torch.no_grad():
            for batch in self.val_loader:
                batch = batch.to(self.device)

                if isinstance(self.model, MultiPropertyPredictor):
                    predictions = self.model(batch, return_dict=True)

                    # Collect predictions and targets
                    for i, prop_name in enumerate(self.property_names):
                        if hasattr(batch, prop_name) and batch[prop_name] is not None:
                            pred = predictions[prop_name].cpu().numpy()
                            target = batch[prop_name].cpu().numpy()

                            mask = ~np.isnan(target)
                            all_predictions[prop_name].extend(pred[mask])
                            all_targets[prop_name].extend(target[mask])

                    # Compute loss
                    targets = []
                    for prop_name in self.property_names:
                        if hasattr(batch, prop_name) and batch[prop_name] is not None:
                            targets.append(batch[prop_name])
                        else:
                            targets.append(torch.zeros(batch.num_graphs, 1, device=self.device))

                    targets = torch.cat(targets, dim=-1)
                    pred_tensor = torch.cat([predictions[p] for p in self.property_names], dim=-1)

                    mask = ~torch.isnan(targets)
                    loss = ((pred_tensor - targets)[mask] ** 2).mean()

                else:
                    predictions = self.model(batch)
                    target_prop = self.property_names[0]

                    if hasattr(batch, target_prop) and batch[target_prop] is not None:
                        targets = batch[target_prop]
                        mask = ~torch.isnan(targets)

                        pred = predictions[mask].cpu().numpy()
                        target = targets[mask].cpu().numpy()

                        all_predictions[target_prop].extend(pred)
                        all_targets[target_prop].extend(target)

                        loss = ((predictions - targets)[mask] ** 2).mean()
                    else:
                        continue

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0

        # Compute metrics
        metrics = {}
        for prop_name in self.property_names:
            if len(all_predictions[prop_name]) > 0:
                pred = np.array(all_predictions[prop_name])
                target = np.array(all_targets[prop_name])

                mae = np.abs(pred - target).mean()
                rmse = np.sqrt(((pred - target) ** 2).mean())

                metrics[f'{prop_name}_mae'] = mae
                metrics[f'{prop_name}_rmse'] = rmse

        return avg_loss, metrics

    def train(self, num_epochs: int = 100):
        """Train model for multiple epochs."""
        print(f"Training on {self.device}")
        print(f"Properties: {self.property_names}")

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)

            # Validate
            val_loss, metrics = self.validate()
            self.val_losses.append(val_loss)

            # Learning rate scheduling
            self.scheduler.step(val_loss)

            # Print metrics
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            for metric_name, value in metrics.items():
                print(f"{metric_name}: {value:.4f}")

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, metrics, is_best=True)
                print("Saved best model!")

            # Save checkpoint every 10 epochs
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, metrics)

        # Plot training curves
        self.plot_training_curves()

        # Test final model
        test_metrics = self.test()
        print("\nFinal Test Metrics:")
        for metric_name, value in test_metrics.items():
            print(f"{metric_name}: {value:.4f}")

    def test(self) -> Dict[str, float]:
        """Test model on test set."""
        # Load best model
        checkpoint = torch.load(self.save_dir / 'best_model.pt')
        self.model.load_state_dict(checkpoint['model_state_dict'])

        # Use validation function on test set
        old_val_loader = self.val_loader
        self.val_loader = self.test_loader
        _, metrics = self.validate()
        self.val_loader = old_val_loader

        return metrics

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'metrics': metrics,
        }

        if is_best:
            path = self.save_dir / 'best_model.pt'
        else:
            path = self.save_dir / f'checkpoint_epoch_{epoch}.pt'

        torch.save(checkpoint, path)

    def plot_training_curves(self):
        """Plot training and validation loss curves."""
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Curves')
        plt.legend()
        plt.grid(True)
        plt.savefig(self.save_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train property prediction model')
    parser.add_argument('--data', type=str, default='data/processed/crystal_graphs.pkl',
                        help='Path to processed graph data')
    parser.add_argument('--model', type=str, default='cgcnn',
                        choices=['cgcnn', 'gat', 'multi'],
                        help='Model architecture')
    parser.add_argument('--properties', type=str, nargs='+',
                        default=['formation_energy_per_atom', 'band_gap'],
                        help='Properties to predict')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of layers')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_dir', type=str, default='models/predictor')

    args = parser.parse_args()

    # Load dataset
    print(f"Loading dataset from {args.data}")
    import pickle
    with open(args.data, 'rb') as f:
        graphs = pickle.load(f)

    print(f"Loaded {len(graphs)} graphs")

    # Split dataset
    train_size = int(0.8 * len(graphs))
    val_size = int(0.1 * len(graphs))
    test_size = len(graphs) - train_size - val_size

    train_data, val_data, test_data = random_split(
        graphs, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create dataloaders
    train_loader = GeometricDataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = GeometricDataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = GeometricDataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    # Create model
    if args.model == 'multi':
        model = MultiPropertyPredictor(
            node_dim=16,
            edge_dim=3,
            hidden_dim=args.hidden_dim,
            num_conv_layers=args.num_layers,
            property_names=args.properties,
        )
    elif args.model == 'cgcnn':
        model = CGCNNPredictor(
            node_dim=16,
            edge_dim=3,
            hidden_dim=args.hidden_dim,
            num_conv_layers=args.num_layers,
            output_dim=len(args.properties),
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    print(f"\nModel: {args.model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    trainer = PropertyPredictorTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        property_names=args.properties,
        device=args.device,
        lr=args.lr,
        save_dir=args.save_dir,
    )

    trainer.train(num_epochs=args.epochs)


if __name__ == "__main__":
    main()
