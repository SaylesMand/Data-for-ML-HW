# skills/data_collection/scripts/download_kaggle.py
import argparse
import os
import sys

# Добавляем корень проекта в sys.path для корректных импортов
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

import zipfile
import shutil
import glob
from typing import Optional
from kaggle.api.kaggle_api_extended import KaggleApi
from utils.logger import get_logger

# Получаем инстанс логгера
logger = get_logger(__name__)

def download_kaggle_dataset(dataset_name: str, output_dir: str) -> Optional[str]:
    """
    Downloads a dataset from Kaggle, extracts the first CSV file found,
    and saves it to the output directory.
    Requires Kaggle API credentials to be set up.
    """
    temp_dir = os.path.join(output_dir, "temp_kaggle")
    
    try:
        logger.info("Authenticating with Kaggle API...")
        api = KaggleApi()
        api.authenticate()
        
        logger.info(f"Downloading dataset '{dataset_name}' from Kaggle...")
        
        # Create a temporary directory for the download
        os.makedirs(temp_dir, exist_ok=True)
        
        # Download the dataset
        api.dataset_download_files(dataset_name, path=temp_dir, unzip=False)
        
        # Find the downloaded zip file
        zip_files = glob.glob(os.path.join(temp_dir, '*.zip'))
        if not zip_files:
            raise FileNotFoundError("Kaggle dataset zip file not found after download.")
        
        zip_path = zip_files[0]
        
        logger.info(f"Unzipping '{os.path.basename(zip_path)}'...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
            
        # Find the first CSV file in the extracted contents
        # Using recursive glob to find it in any subdirectories
        csv_files = glob.glob(os.path.join(temp_dir, '**/*.csv'), recursive=True)
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in the '{dataset_name}' dataset archive.")

        # Let's pick the first CSV file found
        csv_path = csv_files[0]
        logger.info(f"Found CSV file: '{os.path.basename(csv_path)}'")

        # Create a safe filename and move the file
        safe_name = "".join(c for c in dataset_name.replace('/', '_') if c.isalnum() or c in ('-', '_')).rstrip()
        filename = f"kaggle_{safe_name}.csv"
        output_path = os.path.join(output_dir, filename)

        logger.info(f"Moving and renaming to '{output_path}'...")
        shutil.move(csv_path, output_path)
        
        logger.info(f"Success! Dataset saved to: {output_path}")

        return output_path

    except FileNotFoundError as e:
        logger.error(f"Could not find a required file or directory. Have you set up your Kaggle API credentials? Error: {e}", exc_info=True)
        return None
    except zipfile.BadZipFile as e:
        logger.error(f"The downloaded file for '{dataset_name}' is not a valid zip archive. Error: {e}", exc_info=True)
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred while processing '{dataset_name}': {e}", exc_info=True)
        return None
        
    finally:
        # Clean up temporary directory
        if os.path.exists(temp_dir):
            logger.info("Cleaning up temporary directory...")
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download a dataset from Kaggle.",
        epilog="NOTE: Requires Kaggle API credentials. Set them up using a kaggle.json file or environment variables."
    )
    parser.add_argument("--name", type=str, required=True, help="Name of the dataset on Kaggle (e.g., 'user/dataset-slug').")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the final CSV file.")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    saved_path = download_kaggle_dataset(args.name, args.output_dir)
    
    if not saved_path:
        logger.error("Failed to download dataset.")
        exit(1)
