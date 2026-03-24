# skills/data_collection/scripts/download_web.py
import argparse
import os
import sys

# Добавляем корень проекта в sys.path для корректных импортов
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

import requests
from urllib.parse import urlparse
import uuid
import yaml
from typing import Optional
from utils.logger import get_logger

# Загружаем настройки из config.yaml
def load_config():
    config_path = os.path.join(project_root, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

config = load_config()
MAX_SIZE_MB = config.get("download", {}).get("max_file_size_mb", 300)

# Получаем инстанс логгера
logger = get_logger(__name__)

def download_web_file(url: str, output_dir: str) -> Optional[str]:
    """
    Downloads a file from a direct URL.
    - Checks Content-Length to avoid oversized files (from config).
    - Checks Content-Type to ensure it's not an HTML page.
    - Saves the file to the output directory.
    """
    try:
        logger.info(f"Sending request to URL: {url} (Max Size: {MAX_SIZE_MB} MB)")
        with requests.get(url, stream=True) as r:
            r.raise_for_status()

            # 1. Check file size
            content_length = r.headers.get('content-length')
            if content_length:
                size_mb = int(content_length) / (1024 * 1024)
                if size_mb > MAX_SIZE_MB:
                    logger.error(f"Error: File is too large ({size_mb:.2f} MB > {MAX_SIZE_MB} MB). Aborting.")
                    return None
                logger.info(f"File size: {size_mb:.2f} MB")
            else:
                logger.warning("Warning: Content-Length header not found. Proceeding with download.")

            # 2. Check content type to avoid HTML pages
            content_type = r.headers.get('content-type', '').lower()
            if 'text/html' in content_type:
                logger.error("Error: URL points to an HTML page, not a raw file. Aborting.")
                return None
            logger.info(f"Content-Type: {content_type}")

            # 3. Determine filename
            parsed_url = urlparse(url)
            filename = os.path.basename(parsed_url.path)
            if not filename:
                # If no filename in path, generate one with a UUID
                file_extension = ".csv" # default
                if 'json' in content_type:
                    file_extension = ".json"
                elif 'zip' in content_type:
                    file_extension = ".zip"
                filename = f"web_{uuid.uuid4()}{file_extension}"
            
            # Sanitize filename
            safe_name = "".join(c for c in filename if c.isalnum() or c in ('.', '-', '_')).rstrip()
            output_path = os.path.join(output_dir, f"web_{safe_name}")

            # 4. Download and save the file
            logger.info(f"Downloading and saving to '{output_path}'...")
            with open(output_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            logger.info(f"Success! File saved to: {output_path}")
            return output_path

    except requests.exceptions.RequestException as e:
        logger.error(f"Error downloading file from URL '{url}': {e}", exc_info=True)
        return None
    except IOError as e:
        logger.error(f"Error writing file to '{output_path}': {e}", exc_info=True)
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}", exc_info=True)
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a raw file from a URL.")
    parser.add_argument("--url", type=str, required=True, help="The direct URL to the file.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the file.")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    saved_path = download_web_file(args.url, args.output_dir)
    
    if not saved_path:
        logger.error("Failed to download file.")
        exit(1)
