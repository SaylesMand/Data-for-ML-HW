# skills/annotation/scripts/auto_label.py
import argparse
import pandas as pd
import os
import json
import sys

# Project root setup
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.logger import get_logger
logger = get_logger(__name__)

def apply_rule(value, rules):
    """Universal rule engine: thresholds or keyword matching."""
    for rule in rules:
        if rule['type'] == 'threshold':
            if rule['op'] == '<' and value < rule['val']: return rule['label'], rule['conf']
            if rule['op'] == '>' and value > rule['val']: return rule['label'], rule['conf']
        if rule['type'] == 'keyword':
            if str(rule['val']).lower() in str(value).lower(): return rule['label'], rule['conf']
    return "Unknown", 0.5

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--column", required=True)
    parser.add_argument("--rules", required=True, help="JSON list of rules")
    
    args = parser.parse_args()
    rules = json.loads(args.rules)
    df = pd.read_csv(args.input_csv)
    
    if args.column not in df.columns:
        logger.error(f"Column {args.column} not found.")
        sys.exit(1)
        
    results = df[args.column].apply(lambda x: apply_rule(x, rules))
    df['auto_label'] = [r[0] for r in results]
    df['confidence'] = [r[1] for r in results]
    
    df.to_csv(args.output_csv, index=False)
    logger.info(f"Auto-labeled data saved to {args.output_csv}")

if __name__ == "__main__":
    main()
