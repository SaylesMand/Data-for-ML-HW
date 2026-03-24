# skills/data_collection/scripts/merge_datasets.py
import argparse
import os
import sys

# Добавляем корень проекта в sys.path для корректных импортов
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

import pandas as pd
import glob
from typing import Optional
from utils.logger import get_logger

# Получаем инстанс логгера
logger = get_logger(__name__)

def merge_csv_files(input_dir: str, output_file: str) -> Optional[str]:
    """
    Finds all CSV files in a directory, concatenates them, and saves the result.
    """
    try:
        csv_files = glob.glob(os.path.join(input_dir, '*.csv'))
        if not csv_files:
            logger.warning(f"No CSV files found in '{input_dir}'. Nothing to merge.")
            return None

        logger.info(f"Found {len(csv_files)} CSV files to merge.")
        
        df_list = []
        for file in csv_files:
            try:
                df = pd.read_csv(file)
                df_list.append(df)
            except pd.errors.EmptyDataError:
                logger.warning(f"File '{file}' is empty. Skipping.")
            except pd.errors.ParserError as e:
                logger.warning(f"Could not parse file '{file}'. Skipping. Error: {e}")
            except Exception as e:
                logger.warning(f"Could not read or process file '{file}'. Skipping. Error: {e}")
        
        if not df_list:
            logger.error("None of the found CSV files could be read. Aborting.")
            return None

        logger.info("Concatenating all dataframes...")
        merged_df = pd.concat(df_list, ignore_index=True)
        
        # Drop duplicates that might arise from overlapping datasets
        merged_df = merged_df.drop_duplicates()

        logger.info(f"Saving merged dataset with {len(merged_df)} rows to '{output_file}'...")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        merged_df.to_csv(output_file, index=False)
        
        logger.info(f"Success! Merged dataset saved to: {output_file}")
        return output_file

    except Exception as e:
        logger.error(f"An error occurred during the merge process: {e}", exc_info=True)
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge all CSV files in a directory.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing the unified CSV files to be merged.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the final merged CSV file.")

    args = parser.parse_args()
    
    saved_path = merge_csv_files(args.input_dir, args.output_file)

    if not saved_path:
        logger.error("Failed to merge datasets.")
        exit(1)
