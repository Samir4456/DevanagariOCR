"""
Improved inference script for OCR predictions.
Supports single image, batch, and directory inference.
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
import io
from PIL import Image
import numpy as np
import argparse

# Fix Windows UTF-8 encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.ocr_model import OCRModel
from data.pipeline import OCRDataset, LabelEncoder
import yaml


class OCRInference:
    """Inference engine for OCR model."""
    
    def __init__(self, model_path: str, config_path: str = "config.yaml", device: str = "cpu"):
        self.device = torch.device(device)
        
        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        # Load charset
        dataset = OCRDataset(f"{self.config.get('data_root', './data')}/images")
        self.encoder = dataset.encoder
        
        # Load model
        self.model = OCRModel(
            num_classes=len(dataset.charset),
            img_channels=self.config.get("num_channels", 1),
            hidden_size=self.config.get("hidden_size", 256)
        ).to(self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        print(f"[OK] Model loaded successfully from {model_path}")
        
        # Image transform
        import torchvision.transforms as T
        self.transform = T.Compose([
            T.Grayscale(),
            T.Resize((32, 128)),
            T.ToTensor(),
        ])
    
    def predict_image(self, image_path: str) -> str:
        """
        Predict text from a single image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Predicted text
        """
        try:
            img = Image.open(image_path).convert("L")
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                preds = self.model(img_tensor)  # (T, 1, num_classes)
                pred_logits = preds.log_softmax(2)  # Apply log_softmax
                
                # Simple CTC decoding: greedy (no beam search)
                pred_ids = torch.argmax(pred_logits, dim=2)  # (T, 1) -> take max along class dim
                pred_ids = pred_ids.squeeze(1).cpu().numpy()  # (T,)
                
                # Decode: collapse consecutive duplicates and remove blanks (id=0)
                decoded = []
                prev_id = -1
                for token_id in pred_ids:
                    if token_id != 0 and token_id != prev_id:  # Skip blank (0)
                        if token_id < len(self.encoder.id_to_char):
                            decoded.append(self.encoder.id_to_char.get(int(token_id), ''))
                    prev_id = token_id
                
                text = "".join(decoded).strip()
                return text
        
        except Exception as e:
            print(f"[FAIL] Error processing {image_path}: {e}")
            return ""
    
    def predict_batch(self, image_paths: list) -> list:
        """
        Predict text from multiple images.
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            List of predicted texts
        """
        predictions = []
        for img_path in image_paths:
            pred = self.predict_image(img_path)
            predictions.append(pred)
        return predictions
    
    def predict_directory(self, directory: str) -> dict:
        """
        Predict text from all images in a directory.
        
        Args:
            directory: Path to directory containing images
            
        Returns:
            Dictionary mapping image names to predictions
        """
        results = {}
        img_dir = Path(directory)
        
        for img_path in img_dir.glob("*.png"):
            pred = self.predict_image(str(img_path))
            results[img_path.name] = pred
        
        return results


def main():
    parser = argparse.ArgumentParser(description="OCR Inference")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--directory", type=str, help="Path to directory of images")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    
    args = parser.parse_args()
    
    # Create inference engine
    inference = OCRInference(args.model, args.config, args.device)
    
    # Run inference
    if args.image:
        print(f"\nPredicting for: {args.image}")
        text = inference.predict_image(args.image)
        print(f"Predicted text: {text}\n")
    
    elif args.directory:
        print(f"\nPredicting for directory: {args.directory}")
        results = inference.predict_directory(args.directory)
        print(f"[OK] Found {len(results)} predictions:\n")
        for img_name, pred_text in sorted(results.items()):
            print(f"  {img_name}: {pred_text}")
        print()
    
    else:
        print("[FAIL] Please provide either --image or --directory")
        parser.print_help()


if __name__ == "__main__":
    main()
