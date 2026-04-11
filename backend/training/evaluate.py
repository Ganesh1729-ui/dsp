"""
Evaluation script for computing FAR, FRR, and AUC metrics.
"""
import argparse
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from pathlib import Path


def compute_eer(fpr, tpr, thresholds):
    """Compute Equal Error Rate (EER) where FAR = FRR."""
    fnr = 1 - tpr
    eer_index = np.argmin(np.abs(fnr - fpr))
    eer = (fpr[eer_index] + fnr[eer_index]) / 2
    return eer, thresholds[eer_index]


def evaluate_from_scores(scores_file: str, labels_file: str):
    """
    Evaluate model performance from score and label files.
    
    Args:
        scores_file: Path to file with prediction scores (one per line)
        labels_file: Path to file with true labels (0 or 1, one per line)
    """
    scores = np.loadtxt(scores_file)
    labels = np.loadtxt(labels_file)
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    
    # Compute EER
    eer, eer_threshold = compute_eer(fpr, tpr, thresholds)
    
    # Compute Precision-Recall
    precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)
    
    # Compute FAR/FRR at common thresholds
    thresholds_to_eval = [0.3, 0.4, 0.5, 0.6, 0.7]
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    print(f"\nOverall Metrics:")
    print(f"  AUC-ROC:     {roc_auc:.4f}")
    print(f"  AUC-PR:      {pr_auc:.4f}")
    print(f"  EER:         {eer:.4f} (at threshold {eer_threshold:.4f})")
    
    print(f"\nFAR/FRR at different thresholds:")
    print(f"{'Threshold':<12} {'FAR':<12} {'FRR':<12} {'Accuracy':<12}")
    print("-"*48)
    
    for thresh in thresholds_to_eval:
        predictions = (scores >= thresh).astype(int)
        
        # FAR = FP / (FP + TN) = FP / actual_negatives
        fp = np.sum((predictions == 1) & (labels == 0))
        tn = np.sum((predictions == 0) & (labels == 0))
        far = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # FRR = FN / (FN + TP) = FN / actual_positives
        fn = np.sum((predictions == 0) & (labels == 1))
        tp = np.sum((predictions == 1) & (labels == 1))
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        accuracy = np.mean(predictions == labels)
        
        print(f"{thresh:<12.2f} {far:<12.4f} {frr:<12.4f} {accuracy:<12.4f}")
    
    return {
        "auc_roc": roc_auc,
        "auc_pr": pr_auc,
        "eer": eer,
        "eer_threshold": eer_threshold
    }


def main(args):
    if args.scores_file and args.labels_file:
        evaluate_from_scores(args.scores_file, args.labels_file)
    else:
        print("Please provide --scores_file and --labels_file")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Model Performance")
    parser.add_argument("--scores_file", type=str, help="Path to prediction scores file")
    parser.add_argument("--labels_file", type=str, help="Path to true labels file")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/evaluation"), 
                        help="Output directory for results")
    
    args = parser.parse_args()
    
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    
    main(args)
