# skills/data_collection/scripts/unify_and_process.py
import argparse
import os
import sys

# Добавляем корень проекта в sys.path для корректных импортов
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

import pandas as pd
import json
from typing import Dict, List, Optional
from utils.logger import get_logger

# Получаем инстанс логгера
logger = get_logger(__name__)

def unify_dataframe(input_path: str, output_path: str, rename_map: Dict[str, str], keep_cols: List[str], source_name: str, run_timestamp: str) -> Optional[str]:
    """
    Reads a CSV, renames and filters columns, adds metadata, and saves it.
    """
    try:
        logger.info(f"Processing file: {input_path}")
        df = pd.read_csv(input_path)

        # 1. Rename columns
        # Filter map to only include columns that actually exist in the dataframe
        valid_rename_map = {k: v for k, v in rename_map.items() if k in df.columns}
        df = df.rename(columns=valid_rename_map)
        logger.info(f"Renamed columns based on map. New columns: {list(df.columns)}")

        # 2. Add metadata columns
        df['source'] = source_name
        df['collected_at'] = run_timestamp
        logger.info(f"Added 'source' ({source_name}) and 'collected_at' ({run_timestamp}) columns.")

        # 3. Filter to keep only desired columns + metadata columns
        final_cols = [col for col in keep_cols if col in df.columns]
        # Make sure we don't accidentally drop the metadata columns
        final_cols.extend(['source', 'collected_at'])
        final_cols = list(dict.fromkeys(final_cols)) # remove duplicates

        # Check for missing essential columns
        if 'price' not in final_cols:
            logger.warning("'price' column is missing from the final dataset.")
        
        df = df[final_cols]
        logger.info(f"Filtered to final columns: {final_cols}")

        # 4. Save the processed dataframe
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Success! Unified dataframe saved to: {output_path}")
        
        return output_path

    except FileNotFoundError:
        logger.error(f"Input file not found at '{input_path}'.", exc_info=True)
        return None
    except pd.errors.EmptyDataError:
        logger.error(f"Input file '{input_path}' is empty.", exc_info=True)
        return None
    except KeyError as e:
        logger.error(f"A required column was not found in '{input_path}'. Error: {e}", exc_info=True)
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred while unifying '{input_path}': {e}", exc_info=True)
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unify a raw CSV to a standard schema.")
    parser.add_argument("--input_path", type=str, required=True, help="Path to the raw input CSV file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the unified output CSV file.")
    parser.add_argument("--rename_map", type=str, required=True, help="JSON string of the map for renaming columns (e.g., '{'old_name':'new_name'}').")
    parser.add_argument("--keep_cols", type=str, required=True, help="JSON string of the list of columns to keep (e.g., '['price', 'year']').")
    parser.add_argument("--source_name", type=str, required=True, help="Name of the data source.")
    parser.add_argument("--run_timestamp", type=str, required=True, help="Timestamp for the 'collected_at' column.")

    args = parser.parse_args()

    try:
        rename_map = json.loads(args.rename_map)
        keep_cols = json.loads(args.keep_cols)
    except json.JSONDecodeError as e:
        logger.error(f"Error: Invalid JSON format for --rename_map or --keep_cols. {e}", exc_info=True)
        exit(1)

    saved_path = unify_dataframe(args.input_path, args.output_path, rename_map, keep_cols, args.source_name, args.run_timestamp)

    if not saved_path:
        logger.error("Failed to unify dataframe.")
        exit(1)
