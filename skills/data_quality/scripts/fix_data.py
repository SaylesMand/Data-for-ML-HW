# skills/data_quality/scripts/fix_data.py
import argparse
import os
import sys
import pandas as pd
import numpy as np
from typing import Optional

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.logger import get_logger
logger = get_logger(__name__)

def fix_data(input_csv: str, output_csv: str, strategy: str) -> Optional[str]:
    """Universal data cleaner: handles duplicates, missing values, and outliers."""
    try:
        df = pd.read_csv(input_csv)
        df_clean = df.copy()
        
        # 1. Remove exact duplicates
        df_clean = df_clean.drop_duplicates()
        
        numeric_cols = df_clean.select_dtypes(include=np.number).columns
        categorical_cols = df_clean.select_dtypes(include=['object', 'category']).columns

        if strategy == 'aggressive':
            # Remove all rows with any missing values
            df_clean = df_clean.dropna()
            # Hard clip outliers by IQR
            for col in numeric_cols:
                Q1, Q3 = df_clean[col].quantile([0.25, 0.75])
                IQR = Q3 - Q1
                df_clean[col] = df_clean[col].clip(lower=Q1 - 1.5*IQR, upper=Q3 + 1.5*IQR)

        elif strategy == 'conservative':
            # Impute missing values
            for col in numeric_cols:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
            for col in categorical_cols:
                if not df_clean[col].mode().empty:
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

        elif strategy == 'smart':
            # Smart: Impute missing + remove extreme statistical outliers (e.g., 3 sigma)
            for col in numeric_cols:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                mean, std = df_clean[col].mean(), df_clean[col].std()
                df_clean = df_clean[(df_clean[col] >= mean - 3*std) & (df_clean[col] <= mean + 3*std)]
            
            for col in categorical_cols:
                if not df_clean[col].mode().empty:
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df_clean.to_csv(output_csv, index=False)
        logger.info(f"Cleaned data saved to {output_csv}. Strategy: {strategy}")
        return output_csv
    except Exception as e:
        logger.error(f"Error during cleaning: {e}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--strategy", choices=['aggressive', 'conservative', 'smart'], required=True)
    args = parser.parse_args()
    fix_data(args.input_csv, args.output_csv, args.strategy)
