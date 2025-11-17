"""
Visualization utilities for training progress and predictions.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
from typing import List, Dict, Tuple
from PIL import Image
import torch


class TrainingVisualizer:
    """Visualize training progress and results."""
    
    def __init__(self, output_dir: str = "./logs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        plt.style.use('seaborn-v0_8-darkgrid')
    
    def plot_loss_curves(
        self,
        train_losses: List[float],
        val_losses: List[float],
        save_path: str = None
    ):
        """
        Plot training and validation loss curves.
        
        Args:
            train_losses: List of training losses per epoch
            val_losses: List of validation losses per epoch
            save_path: Path to save figure (default: logs/loss_curve.png)
        """
        if save_path is None:
            save_path = os.path.join(self.output_dir, "loss_curve.png")
        
        epochs = range(1, len(train_losses) + 1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2, marker='o', markersize=4)
        plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
        
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Loss (CTC)', fontsize=12, fontweight='bold')
        plt.title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11, loc='upper right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Loss curve saved to {save_path}")
        plt.close()
    
    def plot_metrics(
        self,
        metrics_dict: Dict[str, List[float]],
        metric_names: List[str] = None,
        save_path: str = None
    ):
        """
        Plot multiple metrics (CER, WER, Accuracy, etc.).
        
        Args:
            metrics_dict: Dict with metric names as keys and lists of values as values
            metric_names: List of specific metrics to plot (default: plot all)
            save_path: Path to save figure
        """
        if save_path is None:
            save_path = os.path.join(self.output_dir, "metrics.png")
        
        if metric_names is None:
            metric_names = list(metrics_dict.keys())
        
        n_metrics = len(metric_names)
        fig, axes = plt.subplots(n_metrics, 1, figsize=(10, 4 * n_metrics))
        
        if n_metrics == 1:
            axes = [axes]
        
        for idx, metric_name in enumerate(metric_names):
            if metric_name not in metrics_dict:
                continue
            
            values = metrics_dict[metric_name]
            epochs = range(1, len(values) + 1)
            
            axes[idx].plot(epochs, values, 'g-', linewidth=2, marker='o', markersize=4)
            axes[idx].set_xlabel('Epoch', fontsize=11)
            axes[idx].set_ylabel(metric_name, fontsize=11)
            axes[idx].set_title(f'{metric_name} per Epoch', fontsize=12, fontweight='bold')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Metrics plot saved to {save_path}")
        plt.close()
    
    def plot_predictions(
        self,
        images: List[torch.Tensor],
        predicted_texts: List[str],
        ground_truth_texts: List[str],
        num_samples: int = 8,
        save_path: str = None
    ):
        """
        Visualize sample predictions with ground truth.
        
        Args:
            images: List of image tensors (B, C, H, W) or PIL Images
            predicted_texts: List of predicted text strings
            ground_truth_texts: List of ground truth text strings
            num_samples: Number of samples to visualize
            save_path: Path to save figure
        """
        if save_path is None:
            save_path = os.path.join(self.output_dir, "predictions.png")
        
        num_samples = min(num_samples, len(images))
        
        fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3 * num_samples))
        if num_samples == 1:
            axes = [axes]
        
        for idx in range(num_samples):
            img = images[idx]
            pred = predicted_texts[idx]
            true = ground_truth_texts[idx]
            
            # Convert tensor to numpy for display
            if isinstance(img, torch.Tensor):
                img = img.cpu().detach()
                if img.shape[0] == 1:  # Grayscale
                    img = img.squeeze(0).numpy()
                elif img.shape[0] == 3:  # RGB
                    img = img.permute(1, 2, 0).numpy()
                else:
                    img = img.numpy()
            
            axes[idx].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
            axes[idx].set_title(
                f'Ground Truth: {true}\nPredicted: {pred}',
                fontsize=11,
                fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Predictions plot saved to {save_path}")
        plt.close()
    
    def plot_learning_rate_schedule(
        self,
        learning_rates: List[float],
        save_path: str = None
    ):
        """
        Plot learning rate schedule across epochs.
        
        Args:
            learning_rates: List of learning rates per epoch
            save_path: Path to save figure
        """
        if save_path is None:
            save_path = os.path.join(self.output_dir, "lr_schedule.png")
        
        epochs = range(1, len(learning_rates) + 1)
        
        plt.figure(figsize=(10, 6))
        plt.semilogy(epochs, learning_rates, 'purple', linewidth=2, marker='o', markersize=5)
        
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Learning Rate (log scale)', fontsize=12, fontweight='bold')
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Learning rate schedule saved to {save_path}")
        plt.close()
    
    def plot_comparison(
        self,
        metrics_list: List[Dict],
        labels: List[str],
        save_path: str = None
    ):
        """
        Compare metrics across multiple runs/models.
        
        Args:
            metrics_list: List of metric dictionaries
            labels: Labels for each metric set
            save_path: Path to save figure
        """
        if save_path is None:
            save_path = os.path.join(self.output_dir, "comparison.png")
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # CER comparison
        cers = [m.get('cer_mean', 0) for m in metrics_list]
        axes[0].bar(labels, cers, color='skyblue', edgecolor='navy', linewidth=1.5)
        axes[0].set_title('Character Error Rate', fontweight='bold')
        axes[0].set_ylabel('CER', fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        
        # WER comparison
        wers = [m.get('wer_mean', 0) for m in metrics_list]
        axes[1].bar(labels, wers, color='lightcoral', edgecolor='darkred', linewidth=1.5)
        axes[1].set_title('Word Error Rate', fontweight='bold')
        axes[1].set_ylabel('WER', fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        # Accuracy comparison
        accs = [m.get('accuracy', 0) for m in metrics_list]
        axes[2].bar(labels, accs, color='lightgreen', edgecolor='darkgreen', linewidth=1.5)
        axes[2].set_title('Exact Match Accuracy', fontweight='bold')
        axes[2].set_ylabel('Accuracy', fontweight='bold')
        axes[2].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Comparison plot saved to {save_path}")
        plt.close()
