#!/usr/bin/env bash
# Quick reference: All commands to run your training pipeline

echo "=========================================="
echo "OCR Devanagari - Complete Command Reference"
echo "=========================================="
echo ""

# Install dependencies
echo "1. Install Dependencies:"
echo "   pip install -r requirements.txt"
echo "   pip install editdistance"
echo ""

# Build charset
echo "2. Build Charset:"
echo "   python scripts/build_charset.py"
echo ""

# Validate setup
echo "3. Test Setup (RECOMMENDED - RUN THIS FIRST):"
echo "   python scripts/test_setup.py"
echo ""

# Train
echo "4. Start Training:"
echo "   python scripts/train_improved.py"
echo ""
echo "   Training will:"
echo "   - Load your 2K images"
echo "   - Split into train/val/test (70/15/15)"
echo "   - Train for 50 epochs"
echo "   - Save best model to checkpoints/"
echo "   - Generate plots in logs/"
echo "   - Display metrics every epoch"
echo ""
echo "   Expected time: 30-50 min (CPU) or 5-10 min (GPU)"
echo ""

# After training
echo "5. View Training Results:"
echo "   - Check logs/loss_curve.png (loss progression)"
echo "   - Check logs/metrics.png (CER/WER/Accuracy)"
echo "   - Check logs/lr_schedule.png (learning rate)"
echo ""

# Regenerate visualizations
echo "6. Regenerate Plots (if needed):"
echo "   python scripts/visualize_training.py --summary --analyze"
echo ""

# Inference - Single image
echo "7. Test on Single Image:"
echo "   python scripts/inference_improved.py \\"
echo "       --model checkpoints/model_best_epoch30.pth \\"
echo "       --image test_image.png"
echo ""

# Inference - Batch
echo "8. Test on Multiple Images:"
echo "   python scripts/inference_improved.py \\"
echo "       --model checkpoints/model_best_epoch30.pth \\"
echo "       --directory test_images/"
echo ""

# Increase dataset and retrain
echo "9. Scale Up (Use More Images):"
echo "   - Edit analysis.ipynb:"
echo "       cleaned_strings = cleaned_strings[:5000]  # was 2000"
echo "       generator.generate_dataset()"
echo "   - Run training again:"
echo "       python scripts/train_improved.py"
echo ""

# Modify hyperparameters
echo "10. Adjust Hyperparameters:"
echo "    - Edit config.yaml"
echo "    - Modify: batch_size, learning_rate, epochs, etc."
echo "    - Run training:"
echo "        python scripts/train_improved.py"
echo ""

echo "=========================================="
echo "Quick Summary"
echo "=========================================="
echo ""
echo "FIRST TIME SETUP:"
echo "  1. pip install -r requirements.txt"
echo "  2. pip install editdistance"
echo "  3. python scripts/build_charset.py"
echo "  4. python scripts/test_setup.py"
echo "  5. python scripts/train_improved.py"
echo ""
echo "AFTER TRAINING:"
echo "  - Check logs/loss_curve.png"
echo "  - Check logs/metrics.png"
echo "  - Run inference:"
echo "    python scripts/inference_improved.py --model <model_path> --image <img>"
echo ""
echo "TO SCALE UP:"
echo "  - Modify analysis.ipynb to generate more images"
echo "  - Rerun training with new data"
echo ""
