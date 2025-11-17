"""
Evaluation metrics for OCR tasks.
Includes Character Error Rate (CER), Word Error Rate (WER), and other metrics.
"""

import numpy as np
from typing import List, Tuple

try:
    import editdistance
except ImportError:
    # Fallback implementation if editdistance not available
    def editdistance_eval(s1, s2):
        """Simple Levenshtein distance implementation as fallback"""
        if len(s1) < len(s2):
            return editdistance_eval(s2, s1)
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]
    
    class editdistance:
        @staticmethod
        def eval(s1, s2):
            return editdistance_eval(s1, s2)


class OCRMetrics:
    """Calculate OCR performance metrics."""

    @staticmethod
    def character_error_rate(predicted: str, ground_truth: str) -> float:
        """
        Calculate Character Error Rate (CER).
        
        Args:
            predicted: Predicted text
            ground_truth: Ground truth text
            
        Returns:
            CER value (0-1, lower is better)
        """
        if len(ground_truth) == 0:
            return 0.0 if len(predicted) == 0 else 1.0
        
        distance = editdistance.eval(predicted, ground_truth)
        return distance / len(ground_truth)

    @staticmethod
    def word_error_rate(predicted: str, ground_truth: str) -> float:
        """
        Calculate Word Error Rate (WER).
        
        Args:
            predicted: Predicted text
            ground_truth: Ground truth text
            
        Returns:
            WER value (0-1, lower is better)
        """
        pred_words = predicted.split()
        true_words = ground_truth.split()
        
        if len(true_words) == 0:
            return 0.0 if len(pred_words) == 0 else 1.0
        
        distance = editdistance.eval(pred_words, true_words)
        return distance / len(true_words)

    @staticmethod
    def exact_match_accuracy(predicted: str, ground_truth: str) -> float:
        """
        Calculate exact match accuracy (1 if match, 0 otherwise).
        
        Args:
            predicted: Predicted text
            ground_truth: Ground truth text
            
        Returns:
            1.0 if exact match, 0.0 otherwise
        """
        return 1.0 if predicted == ground_truth else 0.0

    @staticmethod
    def batch_metrics(
        predicted_texts: List[str], 
        ground_truth_texts: List[str]
    ) -> dict:
        """
        Calculate metrics for a batch of texts.
        
        Args:
            predicted_texts: List of predicted texts
            ground_truth_texts: List of ground truth texts
            
        Returns:
            Dictionary with CER, WER, and accuracy metrics
        """
        assert len(predicted_texts) == len(ground_truth_texts), \
            "Predicted and ground truth texts must have same length"
        
        cers = []
        wers = []
        accuracies = []
        
        for pred, true in zip(predicted_texts, ground_truth_texts):
            cers.append(OCRMetrics.character_error_rate(pred, true))
            wers.append(OCRMetrics.word_error_rate(pred, true))
            accuracies.append(OCRMetrics.exact_match_accuracy(pred, true))
        
        return {
            "cer_mean": np.mean(cers),
            "cer_std": np.std(cers),
            "cer_min": np.min(cers),
            "cer_max": np.max(cers),
            "wer_mean": np.mean(wers),
            "wer_std": np.std(wers),
            "wer_min": np.min(wers),
            "wer_max": np.max(wers),
            "accuracy": np.mean(accuracies),
            "num_correct": int(np.sum(accuracies)),
            "num_total": len(ground_truth_texts),
        }


class MetricsTracker:
    """Track metrics across multiple batches/epochs."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.losses = []
        self.cers = []
        self.wers = []
        self.accuracies = []
        self.batch_count = 0
    
    def update(self, loss: float, metrics: dict):
        """
        Update metrics with new batch results.
        
        Args:
            loss: Loss value for batch
            metrics: Metrics dict from batch_metrics()
        """
        self.losses.append(loss)
        self.cers.append(metrics["cer_mean"])
        self.wers.append(metrics["wer_mean"])
        self.accuracies.append(metrics["accuracy"])
        self.batch_count += 1
    
    def get_summary(self) -> dict:
        """Get summary statistics across all batches."""
        return {
            "loss_mean": np.mean(self.losses),
            "loss_std": np.std(self.losses),
            "cer_mean": np.mean(self.cers),
            "wer_mean": np.mean(self.wers),
            "accuracy_mean": np.mean(self.accuracies),
            "batch_count": self.batch_count,
        }
