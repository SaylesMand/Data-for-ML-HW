import os
import json
from langchain_core.messages import SystemMessage
from langchain_mistralai import ChatMistralAI
from agents.state import AgentState, sanitize_filename
from utils.logger import get_logger
from utils.gdrive_api import upload_to_gdrive

logger = get_logger("exporter_node")
llm = ChatMistralAI(model="mistral-large-latest", temperature=0)


def exporter_node(state: AgentState):
    """
    Узел экспорта. Анализирует собранные данные, генерирует README.md и сохраняет в заданную папку.
    """
    datasets = state.get("standardized_datasets", [])
    user_query = state.get("user_query", "Сбор данных")
    run_dir = state.get("run_dir", "data/runs/default")

    if not datasets:
        logger.warning("[WARNING]: Нет стандартизированных датасетов для экспорта.")
        return {}

    logger.info(f"[INFO]: Начало экспорта. Всего датасетов: {len(datasets)}")

    os.makedirs(f"{run_dir}/raw", exist_ok=True)
    saved_files = []
    dataset_summaries = []
    large_datasets_links = []

    for i, df in enumerate(datasets):
        if df.empty:
            continue

        raw_source_name = (
            df["source"].iloc[0]
            if "source" in df.columns and not df.empty
            else f"dataset_{i}"
        )
        
        source_name = sanitize_filename(raw_source_name)

        if "is_large_link_only" in df.columns:
            url = df["url"].iloc[0] if "url" in df.columns else "Ссылка неизвестна"
            logger.info(
                f"[INFO]: Датасет {source_name} больше 50MB. Сохраняем только ссылку."
            )
            large_datasets_links.append(
                f"- **{source_name}**: [Скачать источник]({url}) (Превышает 50MB, скачивание пропущено)"
            )
            continue

        logger.debug(f"[DEBUG]: Генерация кода экспорта для {source_name}...")

        export_prompt = f"""Ты AI-инженер. В памяти есть pandas DataFrame `df`.
        Его колонки: {list(df.columns)}
        Пример данных: {df.head(1).to_dict(orient='records')}
        
        Выбери наиболее оптимальный формат сохранения для этих данных (CSV, JSON, Parquet).
        Напиши Python-код (только код), который сохраняет `df` в папку `{run_dir}/raw/` с подходящим расширением.
        Имя файла должно начинаться с: `{run_dir}/raw/collected_{source_name}`.
        Код должен записать итоговый путь к сохраненному файлу в переменную `saved_path`.
        
        Пример:
        saved_path = '{run_dir}/raw/collected_{source_name}.csv'
        df.to_csv(saved_path, index=False)
        """

        script_content = llm.invoke(
            [SystemMessage(content=export_prompt)]
        ).content.strip()
        script_content = (
            script_content.replace("```python", "").replace("```", "").strip()
        )

        local_scope = {"df": df}
        try:
            exec(script_content, {}, local_scope)
            if "saved_path" in local_scope:
                saved_files.append(local_scope["saved_path"])

            dataset_summaries.append(
                {
                    "source": source_name,
                    "rows": len(df),
                    "columns": list(df.columns),
                    "format_chosen": (
                        script_content.split(".")[1].split("(")[0]
                        if "." in script_content
                        else "unknown"
                    ),
                }
            )
        except Exception as e:
            logger.error(
                f"[ERROR]: Ошибка при динамическом экспорте датасета {source_name}: {e}"
            )
            # Fallback (если агент написал плохой код экспорта)
            fallback_path = f"{run_dir}/raw/collected_{source_name}.csv"
            df.to_csv(fallback_path, index=False)
            saved_files.append(fallback_path)
            dataset_summaries.append(
                {
                    "source": source_name,
                    "rows": len(df),
                    "columns": list(df.columns),
                    "format_chosen": "csv (fallback)",
                }
            )

    logger.debug("[DEBUG]: Генерация README.md...")

    large_links_text = (
        "\n".join(large_datasets_links)
        if large_datasets_links
        else "Нет пропущенных тяжелых датасетов."
    )

    readme_prompt = f"""Ты Senior Data Analyst. Твоя задача — составить профессиональный файл README.md для собранного набора данных, который будет использоваться для обучения моделей.
    
    Исходная ML-задача: "{user_query}"
    
    Статистика успешно собранных и экспортированных датасетов (формат JSON):
    {json.dumps(dataset_summaries, ensure_ascii=False, indent=2)}
    
    Тяжелые датасеты (> 50MB, скачивание пропущено, сохранены только ссылки):
    {large_links_text}
    
    Требования к структуре README.md:
    1. **Заголовок проекта**: Придумай лаконичное и понятное название на основе исходной задачи.
    2. **Описание задачи**: Кратко опиши, для какой задачи машинного обучения (например, NLP, CV, классификация, регрессия) собирались эти данные.
    3. **Структура данных (Data Dictionary)**: Проанализируй ключи 'columns' и 'sample' из статистики. Опиши присутствующие колонки в виде Markdown-таблицы (Колонка | Тип данных | Описание). 
    4. **Сводка по датасетам**: 
       - Подраздел "Локальные данные": список успешно собранных файлов (источник, количество строк, формат сохранения).
       - Подраздел "Внешние (тяжелые) датасеты": выведи переданные ссылки. Укажи метку, что они превышают лимит в 50MB и требуют ручной загрузки/обработки. Если таких нет, напиши "Отсутствуют".
    5. **Методология сбора**: Кратко укажи, что данные собраны автономным AI-агентом (через открытые платформы, API или веб-парсинг).
    
    Ограничения:
    - Верни СТРОГО чистый текст Markdown-файла. 
    - Никаких приветствий, вступительных или заключительных фраз.
    - НЕ оборачивай итоговый ответ в теги ```markdown ... ```.
    """

    messages = [SystemMessage(content=readme_prompt)]
    readme_content = llm.invoke(messages).content.strip()
    readme_path = f"{run_dir}/raw/README.md"

    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    saved_files.append(readme_path)

    logger.info(f"[INFO]: README.md успешно сгенерирован: {readme_path}")
    logger.info(f"[INFO]: Экспорт завершен. Файлы: {saved_files}")

    target_folder_id = os.getenv("FOLDER_ID")
    
    if not target_folder_id:
        logger.warning("[WARNING]: FOLDER_ID не найден в .env. Файлы будут загружены в корень Диска.")

    gdrive_links = upload_to_gdrive(saved_files, folder_id=target_folder_id)
    
    logger.info("[INFO]: Подготовка к выгрузке на Google Диск завершена.")
    logger.info(f"[INFO]: Ссылки на загруженные файлы:\n{gdrive_links}")

    return {}
