# skills/active_learning/scripts/evaluate_model.py
import argparse
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_json", required=True)
    
    args = parser.parse_args()
    
    df_test = pd.read_csv(args.test_csv)
    
    with open(args.model_path, 'rb') as f:
        config = pickle.load(f)
        
    model = config['model']
    imputer = config['imputer']
    scaler = config['scaler']
    cat_columns = config['cat_columns']
    num_cols = config['num_cols']
    cat_cols = config['cat_cols']
    le_classes = config['classes']
    
    # Preprocess test
    X_num = df_test[num_cols].values
    X_num = imputer.transform(X_num)
    X_num = scaler.transform(X_num)
    
    df_cat = pd.get_dummies(df_test[cat_cols])
    for col in cat_columns:
        if col not in df_cat.columns:
            df_cat[col] = 0
    df_cat = df_cat[cat_columns]
    X_cat = df_cat.values
    
    X = np.hstack([X_num, X_cat])
    
    # Target encoding (must be consistent with training classes)
    le = LabelEncoder()
    le.classes_ = np.array(le_classes)
    y_true = le.transform(df_test['auto_label'])
    
    y_pred = model.predict(X)
    
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    import json
    results = {'accuracy': acc, 'f1': f1}
    with open(args.output_json, 'w') as f:
        json.dump(results, f)
    
    print(f"Evaluation: Accuracy={acc:.4f}, F1={f1:.4f}")

if __name__ == "__main__":
    main()
