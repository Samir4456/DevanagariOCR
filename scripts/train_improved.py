"""
Improved training script with validation, metrics, and checkpointing.
Supports train/val/test split and tracks overfitting progression.
"""

import torch
import torch.nn as nn
import yaml
import os
import sys
from pathlib import Path
from tqdm import tqdm
import numpy as np
import json
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.ocr_model import OCRModel
from data.pipeline import OCRDataset
from utils.data_utils import create_dataloaders, set_seed
from utils.visualizer import TrainingVisualizer


class TrainingConfig:
    """Load and parse training configuration from YAML."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        
        # Model
        self.num_channels = int(cfg.get("num_channels", 1))
        self.num_classes = int(cfg.get("num_classes", 200))
        self.hidden_size = int(cfg.get("hidden_size", 256))
        self.img_height = int(cfg.get("img_height", 32))
        self.img_width = int(cfg.get("img_width", 256))
        
        # Data
        self.data_root = cfg.get("data_root", "./data")
        self.charset_path = cfg.get("charset_path", "./charset.txt")
        
        # Training
        self.batch_size = int(cfg.get("batch_size", 32))
        self.epochs = int(cfg.get("epochs", 50))
        self.learning_rate = float(cfg.get("learning_rate", 0.001))
        self.weight_decay = float(cfg.get("weight_decay", 1e-5))
        self.gradient_clip_max_norm = float(cfg.get("gradient_clip_max_norm", 5.0))
        
        # Scheduler
        self.lr_scheduler = cfg.get("lr_scheduler", "reduce_on_plateau")
        self.lr_factor = float(cfg.get("lr_factor", 0.5))
        self.lr_patience = int(cfg.get("lr_patience", 5))
        self.min_lr = float(cfg.get("min_lr", 1e-6))
        self.warmup_epochs = int(cfg.get("warmup_epochs", 2))
        
        # Splitting
        self.train_split = float(cfg.get("train_split", 0.7))
        self.val_split = float(cfg.get("val_split", 0.15))
        self.test_split = float(cfg.get("test_split", 0.15))
        self.random_seed = int(cfg.get("random_seed", 42))
        
        # Early stopping
        self.early_stopping_patience = int(cfg.get("early_stopping_patience", 15))
        self.save_best_model = cfg.get("save_best_model", True)
        self.save_checkpoint_every_epoch = int(cfg.get("save_checkpoint_every_epoch", 5))
        
        # Directories
        self.model_save_dir = cfg.get("model_save_dir", "./checkpoints")
        self.log_dir = cfg.get("log_dir", "./logs")
        
        # Logging
        self.log_frequency = int(cfg.get("log_frequency", 10))


class OCRTrainer:
    """Main training orchestrator."""
    
    def __init__(self, config: TrainingConfig, device: torch.device):
        self.config = config
        self.device = device
        
        # Create directories
        os.makedirs(config.model_save_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)
        
        # Load dataset and create dataloaders
        print("Loading dataset...")
        dataset = OCRDataset(f"{config.data_root}/images")
        self.num_classes = len(dataset.charset)
        
        print(f"Actual num_classes: {self.num_classes} (configured: {config.num_classes})")
        
        train_loader, val_loader, test_loader = create_dataloaders(
            dataset,
            batch_size=config.batch_size,
            train_ratio=config.train_split,
            val_ratio=config.val_split,
            test_ratio=config.test_split,
            collate_fn=dataset.collate_fn,
            random_seed=config.random_seed
        )
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        print(f"Dataset split: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}")
        
        # Create model
        print("Creating model...")
        self.model = OCRModel(
            num_classes=self.num_classes,
            img_channels=config.num_channels,
            hidden_size=config.hidden_size
        ).to(device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model parameters: {total_params:,} (trainable: {trainable_params:,})")
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=config.lr_factor,
            patience=config.lr_patience,
            min_lr=config.min_lr
        )
        
        # Tracking
        self.train_losses = []
        self.val_losses = []
        self.val_cer_scores = []
        self.val_wer_scores = []
        self.val_accuracies = []
        self.lrs = []
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.epochs_without_improvement = 0


    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(progress_bar):
            imgs, labels, label_lengths = batch
            imgs = imgs.to(self.device)
            labels = labels.to(self.device)
            label_lengths = label_lengths.to(self.device)
            
            # Forward pass
            preds = self.model(imgs)  # (T, B, num_classes)
            
            # Prepare lengths for CTC
            B = imgs.size(0)
            T = preds.size(0)
            pred_lengths = torch.full((B,), T, dtype=torch.long, device=self.device)
            
            # CTC Loss
            loss = nn.CTCLoss(reduction='mean', zero_infinity=True)(
                preds.log_softmax(2), labels, pred_lengths, label_lengths
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.gradient_clip_max_norm
            )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss


    def validate_epoch(self):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc="Validating", leave=False)
            
            for batch in progress_bar:
                imgs, labels, label_lengths = batch
                imgs = imgs.to(self.device)
                labels = labels.to(self.device)
                label_lengths = label_lengths.to(self.device)
                
                # Forward pass
                preds = self.model(imgs)  # (T, B, num_classes)
                
                # Prepare lengths
                B = imgs.size(0)
                T = preds.size(0)
                pred_lengths = torch.full((B,), T, dtype=torch.long, device=self.device)
                
                # CTC Loss
                loss = nn.CTCLoss(reduction='mean', zero_infinity=True)(
                    preds.log_softmax(2), labels, pred_lengths, label_lengths
                )
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        # Placeholder metrics (would require CTC decoding to compute properly)
        cer = 0.0
        wer = 0.0
        accuracy = 0.0
        
        return avg_loss, cer, wer, accuracy


    def train(self):
        """Main training loop."""
        print("\n" + "=" * 60)
        print("Starting training...")
        print("=" * 60 + "\n")
        
        for epoch in range(self.config.epochs):
            # Warmup LR
            if epoch < self.config.warmup_epochs:
                warmup_lr = (self.config.learning_rate - self.config.learning_rate * 0.01) * \
                           (epoch / self.config.warmup_epochs) + self.config.learning_rate * 0.01
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = warmup_lr
                current_lr = warmup_lr
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch + 1}/{self.config.epochs} | LR: {current_lr:.2e}")
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, cer, wer, accuracy = self.validate_epoch()
            self.val_losses.append(val_loss)
            self.val_cer_scores.append(cer)
            self.val_wer_scores.append(wer)
            self.val_accuracies.append(accuracy)
            self.lrs.append(current_lr)
            
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  CER: {cer:.4f}, WER: {wer:.4f}, Accuracy: {accuracy:.4f}\n")
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                if self.config.save_best_model:
                    self._save_checkpoint(epoch, tag="best")
                    print(f"[OK] Best model saved (epoch {epoch + 1})")
            else:
                self.epochs_without_improvement += 1
            
            # Save periodic checkpoint
            if (epoch + 1) % self.config.save_checkpoint_every_epoch == 0:
                self._save_checkpoint(epoch)
            
            # Early stopping
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
        
        print(f"\n[OK] Training completed. Best epoch: {self.best_epoch + 1} with loss: {self.best_val_loss:.4f}")
        
        # Save statistics
        self._save_stats()
        
        # Generate visualizations
        print("Generating visualizations...")
        visualizer = TrainingVisualizer(self.config.log_dir)
        visualizer.plot_loss_curves(self.train_losses, self.val_losses)
        metrics_dict = {
            "CER": self.val_cer_scores,
            "WER": self.val_wer_scores,
            "Accuracy": self.val_accuracies,
        }
        visualizer.plot_metrics(metrics_dict)
        visualizer.plot_learning_rate_schedule(self.lrs)
        print("[OK] Visualizations saved to logs/")


    def _save_checkpoint(self, epoch, tag=""):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_cer_scores': self.val_cer_scores,
            'val_wer_scores': self.val_wer_scores,
            'val_accuracies': self.val_accuracies
        }
        
        if tag:
            checkpoint_path = os.path.join(
                self.config.model_save_dir,
                f"model_{tag}_epoch{epoch + 1}.pth"
            )
        else:
            checkpoint_path = os.path.join(
                self.config.model_save_dir,
                f"model_epoch{epoch + 1}.pth"
            )
        
        torch.save(checkpoint, checkpoint_path)
        print(f"[OK] Checkpoint saved: {checkpoint_path}")


    def _save_stats(self):
        """Save training statistics."""
        stats = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_cer_scores': self.val_cer_scores,
            'val_wer_scores': self.val_wer_scores,
            'val_accuracies': self.val_accuracies,
            'lrs': self.lrs,
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_val_loss,
            'training_time': str(datetime.now())
        }
        
        stats_path = os.path.join(self.config.log_dir, 'training_stats.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"[OK] Training stats saved: {stats_path}")


def main():
    """Entry point."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load config
    config = TrainingConfig("config.yaml")
    
    # Set seed
    set_seed(config.random_seed)
    
    # Create trainer
    trainer = OCRTrainer(config, device)
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()
