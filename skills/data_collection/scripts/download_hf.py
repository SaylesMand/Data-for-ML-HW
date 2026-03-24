# skills/data_collection/scripts/download_hf.py
import argparse
import os
import sys

# Добавляем корень проекта в sys.path для корректных импортов
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

import pandas as pd
import requests
from datasets import load_dataset
from typing import Optional
from utils.logger import get_logger
from dotenv import load_dotenv

# Загружаем переменные окружения
load_dotenv()

# Получаем инстанс логгера
logger = get_logger(__name__)

def download_hf_dataset(dataset_name: str, output_dir: str, subset: Optional[str] = None) -> Optional[str]:
    """
    Downloads a dataset from Hugging Face and saves it as a CSV file.
    Uses HF_TOKEN from .env if available.
    """
    try:
        token = os.getenv("HF_TOKEN")
        logger.info(f"Loading dataset '{dataset_name}' (subset: {subset if subset else 'default'}) from Hugging Face...")
        
        # Load the dataset
        if subset:
            data = load_dataset(dataset_name, subset, trust_remote_code=True, token=token)
        else:
            data = load_dataset(dataset_name, trust_remote_code=True, token=token)
        
        # The dataset can have multiple splits (train, test, validation).
        # We'll try to get 'train' first, then the first available split.
        split = 'train'
        if split not in data:
            split = list(data.keys())[0]
            logger.warning(f"'train' split not found. Using the first available split: '{split}'")
            
        df = data[split].to_pandas()
        
        # Create a safe filename and the output path
        safe_name = "".join(c for c in dataset_name if c.isalnum() or c in ('-', '_')).rstrip()
        if subset:
            safe_subset_name = "".join(c for c in subset if c.isalnum() or c in ('-', '_')).rstrip()
            filename = f"hf_{safe_name}_{safe_subset_name}.csv"
        else:
            filename = f"hf_{safe_name}.csv"
            
        output_path = os.path.join(output_dir, filename)
        
        logger.info(f"Saving {len(df)} rows to '{output_path}'...")
        df.to_csv(output_path, index=False)
        
        logger.info(f"Success! Dataset saved to: {output_path}")
        
        return output_path

    except FileNotFoundError as e:
        logger.error(f"Dataset '{dataset_name}' not found. Please check the name and subset. Error: {e}", exc_info=True)
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"A network error occurred while downloading '{dataset_name}'. Error: {e}", exc_info=True)
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred while processing '{dataset_name}': {e}", exc_info=True)
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a dataset from Hugging Face.")
    parser.add_argument("--name", type=str, required=True, help="Name of the dataset on Hugging Face Hub (e.g., 'imdb').")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the output CSV file.")
    parser.add_argument("--subset", type=str, help="Subset of the dataset to load (if any).")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    saved_path = download_hf_dataset(args.name, args.output_dir, args.subset)
    
    if not saved_path:
        logger.error("Failed to download dataset.")
        exit(1)
