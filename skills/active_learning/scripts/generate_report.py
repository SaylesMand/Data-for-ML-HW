# skills/active_learning/scripts/generate_report.py
import argparse
import json
import matplotlib.pyplot as plt
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history_files", nargs="+", required=True, help="List of JSON files with history")
    parser.add_argument("--labels", nargs="+", required=True, help="Labels for the strategies")
    parser.add_argument("--output_img", required=True)
    
    args = parser.parse_args()
    
    plt.figure(figsize=(10, 6))
    
    for hist_file, label in zip(args.history_files, args.labels):
        with open(hist_file, 'r') as f:
            history = json.load(f)
        
        n_labeled = [h['n_labeled'] for h in history]
        accuracy = [h['accuracy'] for h in history]
        
        plt.plot(n_labeled, accuracy, marker='o', label=label)
    
    plt.title('Кривые обучения (Active Learning)')
    plt.xlabel('Количество размеченных примеров')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.savefig(args.output_img)
    print(f"Learning curve saved to {args.output_img}")

if __name__ == "__main__":
    main()
