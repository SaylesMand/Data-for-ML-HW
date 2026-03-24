# skills/annotation/scripts/generate_spec.py
import argparse
import os
import pandas as pd
import json

def generate_spec(df, task_desc, class_defs, output_path):
    """Universal annotation spec generator based on JSON input."""
    spec = f"# Annotation Specification: {task_desc}\n\n"
    spec += "## 1. Task Definition\n"
    spec += f"{task_desc}\n\n"
    
    spec += "## 2. Label Definitions\n"
    for cls, desc in class_defs.items():
        spec += f"- **{cls}**: {desc}\n"
    spec += "\n"
    
    spec += "## 3. Data Examples\n"
    for cls in class_defs.keys():
        spec += f"### Class: {cls}\n"
        examples = df[df['auto_label'] == cls].head(3)
        if not examples.empty:
            for _, row in examples.iterrows():
                # Display all columns concisely
                text = " | ".join([f"{k}: {v}" for k, v in row.items() if k != 'auto_label'])
                spec += f"- {text}\n"
        spec += "\n"
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(spec)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--task_desc", required=True)
    parser.add_argument("--class_defs", required=True, help="JSON dictionary of class:description")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    df = pd.read_csv(args.input_csv)
    generate_spec(df, args.task_desc, json.loads(args.class_defs), args.output)
