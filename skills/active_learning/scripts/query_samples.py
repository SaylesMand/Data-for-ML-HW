# skills/active_learning/scripts/query_samples.py
import argparse
import pandas as pd
import numpy as np
import pickle
from scipy.stats import entropy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool_csv", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--strategy", choices=['entropy', 'margin', 'random'], required=True)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--output_indices", required=True)
    
    args = parser.parse_args()
    df_pool = pd.read_csv(args.pool_csv)
    
    if args.strategy == 'random':
        indices = np.random.choice(df_pool.index, size=min(args.batch_size, len(df_pool)), replace=False)
        np.save(args.output_indices, indices)
        return

    with open(args.model_path, 'rb') as f:
        cfg = pickle.load(f)
    
    # Preprocess using saved params
    X_num = cfg['imputer'].transform(df_pool[cfg['num_cols']]) if cfg['num_cols'] else np.empty((len(df_pool), 0))
    X_num = cfg['scaler'].transform(X_num) if cfg['num_cols'] else X_num
    
    df_cat = pd.get_dummies(df_pool[cfg['cat_cols']]) if cfg['cat_cols'] else pd.DataFrame(index=df_pool.index)
    for col in cfg['cat_columns']:
        if col not in df_cat.columns: df_cat[col] = 0
    X_cat = df_cat[cfg['cat_columns']].values
    
    X = np.hstack([X_num, X_cat])
    probs = cfg['model'].predict_proba(X)
    
    if args.strategy == 'entropy':
        scores = entropy(probs.T)
    elif args.strategy == 'margin':
        part = np.partition(-probs, 1, axis=1)
        scores = 1 - (part[:, 1] - part[:, 0])
    
    # Select indices with highest uncertainty (highest score)
    best_positions = np.argsort(scores)[-args.batch_size:]
    
    np.save(args.output_indices, best_positions)

if __name__ == "__main__":
    main()
