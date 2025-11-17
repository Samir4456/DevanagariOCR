"""
Inference script to test the trained OCR model on sample images.
"""

import torch
import torch.nn as nn
import os
import sys
from pathlib import Path
from PIL import Image
import torchvision.transforms as T

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.ocr_model import OCRModel
from data.pipeline import OCRDataset, LabelEncoder


def load_model(model_path, num_classes, device):
    """Load trained model from checkpoint."""
    model = OCRModel(
        num_classes=num_classes,
        img_channels=1,
        hidden_size=256
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def decode_predictions(preds, pred_lengths, charset):
    """Decode CTC predictions to text."""
    decoder = LabelEncoder(charset)
    texts = []
    
    B = preds.size(1) 
    
    for i in range(B):
        T = preds.size(0)
        pred = preds[:T, i, :]
        pred_ids = torch.argmax(pred, dim=1).cpu().numpy().tolist()
        
        # Remove blanks (0) and consecutive duplicates
        text_ids = []
        prev = -1
        for idx in pred_ids:
            if idx != 0 and idx != prev:
                text_ids.append(idx)
                prev = idx
            elif idx != 0:
                prev = idx
        
        # Decode to text
        try:
            if text_ids:
                text = decoder.decode(torch.tensor(text_ids, dtype=torch.long))
            else:
                text = ""
        except Exception as e:
            text = f"DecodeError"
            
        texts.append(text)
    
    return texts


def infer_on_image(img_path, model, charset, device, img_height=32, img_width=128):
    """Run inference on a single image."""
    transform = T.Compose([
        T.Grayscale(),
        T.Resize((img_height, img_width)),
        T.ToTensor(),
    ])
    
    img = Image.open(img_path).convert("L")
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        preds = model(img_tensor)  # (T, B, num_classes)
        
        # Get prediction IDs
        T = preds.size(0)
        B = preds.size(1)
        pred_ids = torch.argmax(preds[:, 0, :], dim=1).cpu().numpy().tolist()
        
        # Remove blanks and duplicates
        text_ids = []
        prev = -1
        for idx in pred_ids:
            if idx != 0 and idx != prev:
                text_ids.append(idx)
                prev = idx
            elif idx != 0:
                prev = idx
        
        # Decode
        decoder = LabelEncoder(charset)
        if text_ids:
            text = decoder.decode(torch.tensor(text_ids, dtype=torch.long))
        else:
            text = ""
    
    return text


def infer_on_directory(data_dir, model, charset, device, num_samples=10):
    """Run inference on multiple images from directory."""
    results = []
    
    # Get image files
    img_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])[:num_samples]
    
    print(f"[OK] Testing on {len(img_files)} sample images\n")
    
    for idx, img_file in enumerate(img_files):
        img_path = os.path.join(data_dir, img_file)
        txt_path = img_path.replace('.png', '.gt.txt')
        
        # Get ground truth
        if os.path.exists(txt_path):
            with open(txt_path, 'r', encoding='utf-8') as f:
                ground_truth = f.read().strip()
        else:
            ground_truth = "N/A"
        
        # Get prediction
        try:
            prediction = infer_on_image(img_path, model, charset, device)
        except Exception as e:
            import traceback
            prediction = f"Error: {type(e).__name__}"
        
        # Print simple progress
        print(f"[{idx+1:2d}/{len(img_files)}] {img_file}: Predicted {len(prediction)} chars")
        
        results.append({
            'image': img_file,
            'prediction': prediction,
            'ground_truth': ground_truth
        })
    
    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OK] Using device: {device}\n")
    
    # Load dataset to get charset
    data_dir = "./data/images"
    dataset = OCRDataset(data_dir)
    charset = dataset.charset
    num_classes = len(charset)
    
    print(f"[OK] Loaded charset with {num_classes} classes")
    
    # Load best model
    model_path = "./checkpoints/model_best_epoch48.pth"
    if not os.path.exists(model_path):
        print(f"[FAIL] Model not found: {model_path}")
        return
    
    print(f"[OK] Loading model from {model_path}")
    model = load_model(model_path, num_classes, device)
    print(f"[OK] Model loaded successfully\n")
    
    # Run inference on sample images
    results = infer_on_directory(data_dir, model, charset, device, num_samples=15)
    
    # Save results
    import json
    output_file = "./logs/inference_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n[OK] Results saved to {output_file}")


if __name__ == "__main__":
    main()
