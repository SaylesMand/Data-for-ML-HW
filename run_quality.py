import datetime
import os
import pandas as pd
from dotenv import load_dotenv
from utils.logger import get_logger
from agents.data_quality_agent import DataQualityAgent

load_dotenv()

logger = get_logger("main_quality")

def main():
    if not os.getenv("GROQ_API_KEY"):
        logger.error("[ERROR]: GROQ_API_KEY не найден в файле .env!")
        return

    raw_data_dir = "data/runs/run_20260318_003409/raw" 

    if not os.path.exists(raw_data_dir):
        logger.error(f"[ERROR]: Папка {raw_data_dir} не найдена. Укажи правильный путь.")
        return

    dataset_files = [f for f in os.listdir(raw_data_dir) if f.endswith(('.csv', '.json'))]
    
    if not dataset_files:
        logger.warning(f"[WARNING]: В папке {raw_data_dir} не найдено датасетов (.csv или .json).")
        return

    logger.info(f"[INFO]: Найдено датасетов для обработки: {len(dataset_files)}")

    user_query = "Предсказание рыночной цены автомобилей (регрессия) на основе их технических характеристик и пробега."

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_run_dir = os.path.abspath(f"data/runs_2/run_{run_id}")
    
    for file_name in dataset_files:
        raw_data_path = os.path.join(raw_data_dir, file_name)
        
        dataset_name = os.path.splitext(file_name)[0] 
        
        dataset_run_dir = os.path.join(base_run_dir, dataset_name)
        os.makedirs(dataset_run_dir, exist_ok=True)

        logger.info("\n" + "*" * 60)
        logger.info(f"[INFO]: Начинаем обработку датасета: {file_name}")
        logger.info("*" * 60)

        try:
            if file_name.endswith('.csv'):
                df_raw = pd.read_csv(raw_data_path)
            elif file_name.endswith('.json'):
                df_raw = pd.read_json(raw_data_path)
        except Exception as e:
            logger.error(f"[ERROR]: Не удалось прочитать файл {file_name}: {e}")
            continue

        agent = DataQualityAgent(run_dir=dataset_run_dir)

        print("\n" + "=" * 50)
        print(f"ШАГ 1: ДЕТЕКТИВ (Поиск аномалий) -> {file_name}")
        print("=" * 50)
        quality_report = agent.detect_issues(df_raw, user_query=user_query)

        if "error" in quality_report:
            logger.error(f"[ERROR]: Детектив завершился с ошибкой для {file_name}. Пропускаем датасет.")
            continue

        print("\n" + "=" * 50)
        print(f"ШАГ 2: ХИРУРГ (Автоматическая очистка) -> {file_name}")
        print("=" * 50)
        df_clean = agent.fix(df_raw, quality_report=quality_report, user_query=user_query)

        clean_data_path = os.path.join(dataset_run_dir, f"cleaned_{file_name}")
        if file_name.endswith('.csv'):
            df_clean.to_csv(clean_data_path, index=False)
        elif file_name.endswith('.json'):
            df_clean.to_json(clean_data_path, orient="records", force_ascii=False)
            
        logger.info(f"[INFO]: Очищенный датасет сохранен в {clean_data_path}")

        print("\n" + "=" * 50)
        print(f"ШАГ 3: АНАЛИТИК (Сравнение и генерация отчета) -> {file_name}")
        print("=" * 50)
        markdown_report = agent.compare(
            df_before=df_raw,
            df_after=df_clean,
            quality_report=quality_report,
            user_query=user_query,
        )

        report_path = os.path.join(dataset_run_dir, f"Quality_Report_{dataset_name}.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(markdown_report)

        logger.info(f"[INFO]: Финальный отчет сохранен в {report_path}")

    logger.info("\n" + "=" * 60)
    logger.info(f"[INFO]: ВСЕ ДАТАСЕТЫ ОБРАБОТАНЫ! Итоговая папка: {base_run_dir}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()