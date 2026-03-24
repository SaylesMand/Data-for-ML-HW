# skills/annotation/scripts/export_to_labelstudio.py
import argparse
import pandas as pd
import json

def export_ls(df, display_cols, output_path):
    """Universal Label Studio exporter. Maps selected columns to text block."""
    tasks = []
    for _, row in df.iterrows():
        text_block = "\n".join([f"{col}: {row[col]}" for col in display_cols if col in df.columns])
        task = {
            "data": {"text": text_block},
            "predictions": [{
                "model_version": "auto-label-v1",
                "score": float(row.get('confidence', 0.0)),
                "result": [{
                    "from_name": "sentiment", "to_name": "text", "type": "choices",
                    "value": {"choices": [str(row.get('auto_label', 'Unknown'))]}
                }]
            }]
        }
        tasks.append(task)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--display_cols", required=True, help="JSON list of columns to show")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()
    
    df = pd.read_csv(args.input_csv)
    export_ls(df, json.loads(args.display_cols), args.output_json)
