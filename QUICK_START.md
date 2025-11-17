# Quick Start Guide

## 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
pip install editdistance
```

## 2️⃣ Prepare Data (if not already done)

Your 2K images should be in `data/images/` with format:
```
data/images/
├── 00001.png        # Image
├── 00001.gt.txt     # Label file with ground truth text
├── 00002.png
├── 00002.gt.txt
...
```

## 3️⃣ Build Charset

```bash
python scripts/build_charset.py
```

This creates `charset.txt` with all unique characters in your dataset.

## 4️⃣ Validate Setup

```bash
python scripts/test_setup.py
```

This checks:
- ✓ Data loads correctly
- ✓ Model can be created
- ✓ Forward pass works
- ✓ Directories exist

**Expected output**: All validation checks passed ✓

## 5️⃣ Start Training

```bash
python scripts/train_improved.py
```

**Output during training:**
```
Using device: cuda
Loading dataset...
Creating model...
Model parameters: 7,234,800 (trainable: 7,234,800)

Dataset split: Train=1400, Val=300, Test=300

============================================================
Starting training...
============================================================

Epoch 1/50 | LR: 5.00e-04

Training: 100%|████████████| 44/44 [00:32<00:00,  0.73s/batch]
Validation: 100%|████████████| 10/10 [00:04<00:00,  0.40s/batch]

Train Loss: 78.3456
Val Loss:   82.4567
Val CER:    0.4523 (±0.2134)
Val WER:    0.6789 (±0.2345)
Val Acc:    0.2333 (70/300)
✓ Best model saved (epoch 1)

Epoch 2/50 | LR: 5.00e-04
...
```

**After training completes:**
- `checkpoints/model_best_epochX.pth` - Best model
- `logs/loss_curve.png` - Loss visualization
- `logs/metrics.png` - CER/WER/Accuracy trends
- `logs/training_stats.npz` - Raw metrics

## 6️⃣ View Results

```bash
# View loss curve and metrics
# Automatically created in logs/ after training
# Open loss_curve.png and metrics.png
```

Or regenerate plots anytime:
```bash
python scripts/visualize_training.py --summary --analyze
```

## 7️⃣ Run Inference

### Single Image
```bash
python scripts/inference_improved.py \
    --model checkpoints/model_best_epoch30.pth \
    --image test_image.png
```

### Batch of Images
```bash
python scripts/inference_improved.py \
    --model checkpoints/model_best_epoch30.pth \
    --directory test_images/
```

### Python Script
```python
from scripts.inference_improved import OCRInference

inference = OCRInference(
    model_path="checkpoints/model_best_epoch30.pth",
    charset_path="charset.txt"
)

result = inference.infer("image.png")
print(result['text'])
```

---

## 📊 What to Expect

### Training Metrics (2K images, 50 epochs)
- **Train Loss**: Decreases from ~70 → ~0.5
- **Val Loss**: Decreases from ~80 → ~1.0
- **CER**: Decreases from ~0.5 → ~0.10
- **WER**: Decreases from ~0.7 → ~0.20
- **Accuracy**: Increases from ~10% → ~80%

### Loss Curve Analysis
```
Loss
  ▲
  │     ╱─ Training Loss (blue)
  │    ╱   (should decrease smoothly)
  │   ╱
  │  ╱   ╱─ Validation Loss (red)
  │ ╱   ╱   (should also decrease,
  │╱   ╱    but may plateau)
  └────────────────────────────> Epochs
```

**Good Sign**: Both losses decreasing, gap not too large
**Overfitting**: Training loss low, validation loss high/increasing
**Underfitting**: Both losses high, no decrease

### Key Plots
1. **loss_curve.png**: Shows if model is learning
2. **metrics.png**: Shows actual OCR accuracy (CER/WER)
3. **lr_schedule.png**: Shows learning rate changes

---

## 🔧 Common Issues & Fixes

### ❌ "Data directory not found"
```
Solution: Make sure images are in data/images/
python scripts/build_charset.py  # Creates charset.txt
```

### ❌ "Out of memory"
Edit `config.yaml`:
```yaml
batch_size: 16        # Reduce from 32
hidden_size: 128      # Reduce from 256
img_width: 128        # Reduce from 256
```

### ❌ "Training loss not decreasing"
Edit `config.yaml`:
```yaml
learning_rate: 0.002  # Increase from 0.001
```

### ❌ "Validation metrics not improving"
- Check if model is overfitting (add more data)
- Increase `early_stopping_patience` from 15 to 25
- Add augmentation in image generation

### ❌ Loss explodes (becomes NaN)
Edit `config.yaml`:
```yaml
learning_rate: 0.0005  # Decrease from 0.001
batch_size: 64         # Increase from 32
```

---

## 📈 Progression Strategy

### Phase 1: Prove Learning (Current - 2K images)
```
Expected: Model overfits on training data
Train Acc → 95%+, Val Acc → 70-80%
This proves the model CAN learn!
```

### Phase 2: Add More Data (5K images)
```python
# In analysis.ipynb, change:
cleaned_strings = cleaned_strings[:5000]  # was 2000
generator.generate_dataset()
```
Expected: Val accuracy improves, gap narrows

### Phase 3: Full Dataset (10K-50K images)
```python
cleaned_strings = cleaned_strings[:50000]
generator.generate_dataset()
```
Expected: Val Acc → 90%+, gap minimal

---

## ✅ Checklist Before Running

- [ ] Images in `data/images/` with `.gt.txt` labels
- [ ] `charset.txt` exists (run `scripts/build_charset.py`)
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] `config.yaml` settings reviewed
- [ ] `scripts/test_setup.py` passes all checks
- [ ] Disk space for checkpoints (~50MB per checkpoint)
- [ ] GPU/CPU available (GPU recommended for faster training)

---

## 📞 Getting Help

1. Check `TRAINING_GUIDE.md` for detailed explanations
2. Check console output during training
3. Check `logs/` directory for visualizations
4. Review metric definitions in TRAINING_GUIDE.md
5. Check troubleshooting section in TRAINING_GUIDE.md

---

## Next Steps After Training

1. ✅ Review loss curves
2. ✅ Check sample predictions
3. ✅ Run inference on test images
4. ✅ Analyze failure cases
5. ✅ Increase dataset size and repeat
6. ✅ Fine-tune hyperparameters
7. ✅ Deploy best model

Good luck! 🚀
