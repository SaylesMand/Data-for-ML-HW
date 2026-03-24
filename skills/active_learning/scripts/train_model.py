# skills/active_learning/scripts/train_model.py
import argparse
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled_csv", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--target_col", required=True)
    
    args = parser.parse_args()
    df = pd.read_csv(args.labeled_csv)
    
    # Auto-detect column types
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if args.target_col in categorical_cols: categorical_cols.remove(args.target_col)
    if args.target_col in numeric_cols: numeric_cols.remove(args.target_col)
    
    # Preprocess
    imputer = SimpleImputer(strategy='median')
    X_num = imputer.fit_transform(df[numeric_cols]) if numeric_cols else np.empty((len(df), 0))
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X_num) if numeric_cols else X_num
    
    df_cat = pd.get_dummies(df[categorical_cols]) if categorical_cols else pd.DataFrame(index=df.index)
    cat_columns = df_cat.columns.tolist()
    
    X = np.hstack([X_num, df_cat.values]) if categorical_cols or numeric_cols else np.empty((len(df), 0))
    
    le = LabelEncoder()
    y = le.fit_transform(df[args.target_col])
    
    model = LogisticRegression(max_iter=1000, multi_class='multinomial')
    model.fit(X, y)
    
    with open(args.model_path, 'wb') as f:
        pickle.dump({
            'model': model, 'imputer': imputer, 'scaler': scaler, 
            'cat_columns': cat_columns, 'num_cols': numeric_cols, 
            'cat_cols': categorical_cols, 'classes': le.classes_.tolist()
        }, f)
    print(f"Model trained on {len(df)} samples.")

if __name__ == "__main__":
    main()
