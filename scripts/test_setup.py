"""
Quick testing script to validate training setup before full run.
Tests data loading, model creation, and forward pass.
"""

import torch
import yaml
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.ocr_model import OCRModel
from data.pipeline import OCRDataset
from utils.data_utils import create_dataloaders, set_seed


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OK] Device: {device}")
    
    # Load config
    try:
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
        print(f"[OK] Config loaded from config.yaml")
    except Exception as e:
        print(f"[FAIL] Failed to load config: {e}")
        return False
    
    # Check data exists
    data_dir = config.get("data_root", "./data") + "/images"
    try:
        num_images = len([f for f in os.listdir(data_dir) if f.endswith('.png')])
        print(f"[OK] Found {num_images} images in {data_dir}")
    except Exception as e:
        print(f"[FAIL] Failed to load images: {e}")
        return False
    
    # Load charset
    try:
        with open(config.get("charset_path", "./charset.txt"), "r", encoding="utf-8") as f:
            charset = f.read().strip()
        print(f"[OK] Charset loaded with {len(charset)} characters")
    except Exception as e:
        print(f"[FAIL] Failed to load charset: {e}")
        return False
    
    # Load dataset
    try:
        print("\nLoading dataset...")
        dataset = OCRDataset(data_dir)
        print(f"[OK] Dataset loaded with {len(dataset)} samples")
    except Exception as e:
        print(f"[FAIL] Failed to load dataset: {e}")
        return False
    
    # Create dataloaders
    try:
        print("\nCreating data loaders...")
        train_loader, val_loader, test_loader = create_dataloaders(
            dataset,
            train_ratio=config.get("train_split", 0.7),
            val_ratio=config.get("val_split", 0.15),
            test_ratio=config.get("test_split", 0.15),
            batch_size=config.get("batch_size", 32),
            collate_fn=dataset.collate_fn,
            random_seed=config.get("random_seed", 42)
        )
        print(f"[OK] Data loaders created")
    except Exception as e:
        print(f"[FAIL] Failed to create dataloaders: {e}")
        return False
    
    # Test batch loading
    try:
        print("\nTesting batch loading...")
        for imgs, labels, label_lengths in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)
            print(f"  [OK] Batch shape: imgs={imgs.shape}, labels={labels.shape}, lengths={label_lengths.shape}")
            print(f"  [OK] Images: {imgs.shape} (expected: [B, C, H, W])")
            print(f"  [OK] Labels: {labels.shape} (flattened for CTC)")
            print(f"  [OK] Lengths: {label_lengths.shape}")
            break
    except Exception as e:
        print(f"[FAIL] Failed batch loading: {e}")
        return False
    
    # Create model
    try:
        print("\nCreating model...")
        model = OCRModel(
            num_classes=len(dataset.charset),
            img_channels=config.get("num_channels", 1),
            hidden_size=config.get("hidden_size", 256)
        ).to(device)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[OK] Model created with {total_params:,} parameters")
    except Exception as e:
        print(f"[FAIL] Failed to create model: {e}")
        return False
    
    # Test forward pass
    try:
        print("\nTesting forward pass...")
        with torch.no_grad():
            preds = model(imgs)
            print(f"  [OK] Forward pass successful")
            print(f"  [OK] Output shape: {preds.shape} (expected: [T, B, num_classes])")
            
            B = imgs.size(0)
            T = preds.size(0)
            pred_lengths = torch.full((B,), T, dtype=torch.long, device=device)
            loss = torch.nn.CTCLoss(reduction='mean', zero_infinity=True)(
                preds.log_softmax(2), labels, pred_lengths, label_lengths
            )
            print(f"  [OK] CTC Loss: {loss.item():.4f}")
    except Exception as e:
        print(f"[FAIL] Forward pass failed: {e}")
        return False
    
    # Check directories
    try:
        print(f"\n[OK] Checkpoint directory: {config.get('model_save_dir', './checkpoints')}")
        print(f"[OK] Log directory: {config.get('log_dir', './logs')}")
        os.makedirs(config.get("model_save_dir", "./checkpoints"), exist_ok=True)
        os.makedirs(config.get("log_dir", "./logs"), exist_ok=True)
    except Exception as e:
        print(f"[FAIL] Failed to create directories: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("[OK] ALL VALIDATION CHECKS PASSED!")
    print("=" * 60)
    print("\nYou can now run training with:")
    print("  python scripts/train_improved.py")
    
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
