# OCR Devanagari Training & Inference Guide

## Quick Start

### 1. **Install Dependencies**
```bash
pip install -r requirements.txt
pip install editdistance  # For CER/WER calculation
```

### 2. **Prepare Data**
- Generate images using the `analysis.ipynb` notebook with all 50K samples (or desired amount)
- Images should be saved in `data/images/` with corresponding `.gt.txt` label files

### 3. **Build Charset**
```bash
python scripts/build_charset.py
```

### 4. **Train Model**
```bash
python scripts/train_improved.py
```

---

## Configuration (config.yaml)

The `config.yaml` file controls all training parameters:

### Model Architecture
```yaml
num_channels: 1              # Grayscale (1) or RGB (3)
num_classes: 200             # Will auto-adjust based on charset
hidden_size: 256             # BiLSTM hidden size
img_height: 32               # Image height
img_width: 256               # Image width (handles variable length)
```

### Training Hyperparameters (OPTIMIZED FOR OVERFITTING ON 2K IMAGES)
```yaml
batch_size: 32               # Larger batch = more stable CTC loss
epochs: 50                   # More epochs to observe progression
learning_rate: 0.001         # Standard Adam LR
weight_decay: 1e-5           # L2 regularization
gradient_clip_max_norm: 5.0  # Prevent exploding gradients
```

### Learning Rate Scheduling
```yaml
lr_scheduler: "reduce_on_plateau"
lr_factor: 0.5               # Reduce LR by 50%
lr_patience: 5               # Wait 5 epochs with no improvement
min_lr: 1e-6                 # Minimum LR threshold
warmup_epochs: 2             # Linear warmup for stability
```

### Data Split (For 2K images: ~1400 train, 300 val, 300 test)
```yaml
train_split: 0.7             # 70% training
val_split: 0.15              # 15% validation
test_split: 0.15             # 15% testing
random_seed: 42              # Reproducibility
```

### Checkpointing & Early Stopping
```yaml
save_best_model: true
save_checkpoint_every_epoch: 5
early_stopping_patience: 15  # Stop if no improvement for 15 epochs
```

---

## Training Process

### What Happens During Training:

1. **Epoch Loop:**
   - Train on train_split (70%)
   - Validate on val_split (15%)
   - Calculate CER, WER, and Accuracy
   - Adjust learning rate if needed
   - Save checkpoints

2. **Monitoring Overfitting:**
   - Watch `Train Loss` vs `Val Loss` gap
   - As you add more images, gap should decrease
   - High train accuracy but low val accuracy = overfitting

3. **Output Files:**
   ```
   checkpoints/
   ├── model_best_epoch5.pth      # Best validation loss
   ├── model_checkpoint_epoch5.pth # Checkpoint every 5 epochs
   └── model_final_epochN.pth     # Final model
   
   logs/
   ├── training_stats.npz         # Metrics in NumPy format
   ├── loss_curve.png             # Train/Val loss plot
   ├── metrics.png                # CER/WER/Accuracy plots
   ├── lr_schedule.png            # Learning rate progression
   └── predictions.png            # Sample predictions
   ```

---

## Understanding the Metrics

### **CER (Character Error Rate)**
- **Range:** 0 to 1 (lower is better)
- **Definition:** Levenshtein distance / total characters
- **Example:** If you predict "नेपाल" instead of "नेपालय", CER = 1/6 ≈ 0.167
- **Target:** < 0.05 (95% character accuracy)

### **WER (Word Error Rate)**
- **Range:** 0 to 1 (lower is better)
- **Definition:** Levenshtein distance between words / total words
- **Example:** If you predict "नेपाल संयुक्त" instead of "नेपाल संयुक्त काठमाण्डौ", WER = 1/3 ≈ 0.333
- **Target:** < 0.10 (90% word accuracy)

### **Accuracy (Exact Match)**
- **Range:** 0 to 1 (higher is better)
- **Definition:** Percentage of images where prediction == ground truth
- **Target:** > 0.90 (90% of images perfect)

---

## Inference

### Single Image
```bash
python scripts/inference_improved.py \
    --model checkpoints/model_best_epoch30.pth \
    --charset charset.txt \
    --image path/to/image.png
```

### Batch Processing
```bash
python scripts/inference_improved.py \
    --model checkpoints/model_best_epoch30.pth \
    --charset charset.txt \
    --directory path/to/images/
```

### Python API
```python
from scripts.inference_improved import OCRInference

# Initialize
inference = OCRInference(
    model_path="checkpoints/model_best_epoch30.pth",
    charset_path="charset.txt",
    device="cuda"  # or "cpu"
)

# Single image
result = inference.infer("test.png", return_confidence=True)
print(f"Text: {result['text']}")
print(f"Confidence: {result.get('confidence', 'N/A')}")

# Batch
results = inference.infer_batch(["img1.png", "img2.png", "img3.png"])

# Directory
results = inference.infer_directory("data/test_images/")
```

---

## Visualization After Training

After training completes, four plots are automatically generated in `logs/`:

### 1. **loss_curve.png**
- Shows Train Loss vs Validation Loss per epoch
- Look for: Curves decreasing, not too large gap
- If gap widens: Consider adding more data

### 2. **metrics.png** (3 subplots)
- **CER:** Character Error Rate per epoch
- **WER:** Word Error Rate per epoch
- **Accuracy:** Exact match percentage per epoch
- All should trend downward (CER/WER) or upward (Accuracy)

### 3. **lr_schedule.png**
- Shows learning rate over epochs
- Should show warmup phase, then potential reductions
- Helps diagnose if LR was too high/low

### 4. **predictions.png**
- Sample predictions with ground truth
- Visual inspection of what model learned

---

## Progression Strategy (Overfitting → Generalization)

To systematically test model capacity:

### Phase 1: Overfit on 2K Images (What You're Doing)
```yaml
# Use config settings above
# Expected: Train loss → ~0.1-0.5, CER → ~0.05-0.10
```

### Phase 2: Add More Data (5K images)
```python
# Regenerate images: use first 5000 samples instead of 2000
cleaned_strings = cleaned_strings[:5000]
generator.generate_dataset()
```

### Phase 3: Increase Further (10K, 20K, 50K)
```python
# Progressively increase until validation loss plateaus
# When val metrics stop improving, you've hit your data limit
```

---

## Troubleshooting

### Issue: Model not improving
**Possible causes:**
- Learning rate too high (loss explodes) → decrease to 0.0005
- Learning rate too low (no movement) → increase to 0.002
- Batch size too small (noisy gradients) → increase to 64
- Not enough data → add more images

### Issue: Validation loss not improving after epoch 10
**Possible causes:**
- Model has memorized all training examples → add more data
- Early stopping triggered → increase `early_stopping_patience`
- Learning rate too high → scheduler will reduce it

### Issue: CER/WER not improving despite low loss
**Possible causes:**
- CTC decoder bug → verify charset indices
- Image quality poor → check preprocessing
- Augmentation too aggressive → reduce in image generation

### Issue: OOM (Out of Memory)
```yaml
# Reduce batch size
batch_size: 16

# Reduce image width
img_width: 128

# Reduce hidden size
hidden_size: 128
```

---

## Key Files

| File | Purpose |
|------|---------|
| `config.yaml` | All hyperparameters and paths |
| `scripts/train_improved.py` | Main training script |
| `scripts/inference_improved.py` | Inference engine |
| `utils/metrics.py` | CER, WER, accuracy calculations |
| `utils/data_utils.py` | Train/val/test splitting |
| `utils/visualizer.py` | Plotting and visualization |
| `data/pipeline.py` | Dataset class |
| `model/ocr_model.py` | CRNN+LSTM+CTC architecture |

---

## Expected Results (2K Images)

After ~30-50 epochs:
- **Train Loss:** 0.1 - 0.3
- **Val Loss:** 0.2 - 0.5
- **Val CER:** 0.05 - 0.15
- **Val WER:** 0.10 - 0.25
- **Val Accuracy:** 0.70 - 0.90

As you increase to 10K images:
- All metrics improve significantly
- Val loss closer to train loss
- CER drops to < 0.05

As you reach 50K images:
- Model generalizes very well
- Val metrics near training metrics
- Production-ready performance

---

## Next Steps

1. ✅ Run training with 2K images
2. 📊 Check loss curves and metrics
3. 🔍 Analyze predictions (good and bad)
4. 📈 Incrementally increase dataset
5. 🎯 Fine-tune hyperparameters based on validation metrics
6. 📦 Deploy best model for inference
