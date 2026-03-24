"""
This module provides a configured logger for the application.
"""
import logging
import sys
import os
import datetime
import yaml

# Функция для загрузки конфигурации
def load_config():
    # Находим корень проекта относительно utils/logger.py
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(root_dir, 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# Загружаем конфигурацию
config = load_config()
log_dir = config.get('logging', {}).get('log_dir', 'logs')

# Генерируем временную метку ОДИН РАЗ при запуске программы (импорте модуля).
# Благодаря этому все логгеры в рамках одного запуска будут писать в один и тот же файл.
RUN_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILENAME = os.path.join(log_dir, f"agent_{RUN_ID}.log")

def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger instance.

    Args:
        name: The name of the logger.

    Returns:
        A configured logger instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.DEBUG)

        os.makedirs(log_dir, exist_ok=True)

        # Используем динамическое имя файла вместо жестко заданного "logs/agent.log"
        file_handler = logging.FileHandler(LOG_FILENAME, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
