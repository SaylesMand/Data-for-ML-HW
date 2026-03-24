# skills/annotation/scripts/check_quality.py
import argparse
import pandas as pd
from sklearn.metrics import cohen_kappa_score
import json

def calculate_metrics(df, auto_col, human_col):
    """Calculates quality metrics for labeling."""
    metrics = {}
    
    # 1. Cohen's Kappa
    if human_col in df.columns:
        metrics['kappa'] = cohen_kappa_score(df[auto_col], df[human_col])
    else:
        metrics['kappa'] = "N/A (no human labels)"
    
    # 2. Label Distribution
    metrics['label_distribution'] = df[auto_col].value_counts(normalize=True).to_dict()
    
    # 3. Confidence Mean
    if 'confidence' in df.columns:
        metrics['confidence_mean'] = df['confidence'].mean()
    
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--auto_col", default="auto_label")
    parser.add_argument("--human_col", default="human_label")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    df = pd.read_csv(args.input_csv)
    metrics = calculate_metrics(df, args.auto_col, args.human_col)
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to: {args.output}")
