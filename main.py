import os
import datetime
from dotenv import load_dotenv
from utils.logger import get_logger

load_dotenv()

from agents.data_collection_agent import DataCollectionAgent

logger = get_logger("main")

if __name__ == "__main__":
    if not os.getenv("MISTRAL_API_KEY"):
        logger.error(
            "[ERROR]: MISTRAL_API_KEY не найден. Убедитесь, что файл .env существует и заполнен."
        )
        exit(1)

    logger.info("[INFO]: Инициализация DataCollectionAgent...")
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.abspath(f"data/runs/run_{run_id}")
    os.makedirs(run_dir, exist_ok=True)

    # Имитация запроса от пользователя
    query_from_user = (
        "Мне нужны датасеты с описанием характеристик автомобилей для предсказания цены"
    )

    agent = DataCollectionAgent(config_path="config.yaml", user_query=query_from_user, run_dir=run_dir)

    logger.info("[INFO]: Запуск пайплайна сбора данных...")
    datasets = agent.run()

    if not datasets:
        logger.warning("[WARNING]: Агент завершил работу, но датасеты не были собраны.")
    else:
        logger.info(f"[INFO]: Агент успешно собрал {len(datasets)} датасетов.")

        for i, df in enumerate(datasets):
            source_name = df["source"].iloc[0] if "source" in df.columns and not df.empty else f"dataset_{i}"
            logger.info(f"[INFO]: --- Датасет: {source_name} ---")
            logger.info(f"[INFO]: Всего собрано строк: {len(df)}")
            logger.info(f"[INFO]: Пример данных:\n{df.head()}\n")
