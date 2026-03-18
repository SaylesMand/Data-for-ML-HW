import logging
import sys
import os
import datetime

# Генерируем временную метку ОДИН РАЗ при запуске программы (импорте модуля).
# Благодаря этому все логгеры в рамках одного запуска будут писать в один и тот же файл.
RUN_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILENAME = f"logs/agent_{RUN_ID}.log"

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        
        os.makedirs("logs", exist_ok=True)
        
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