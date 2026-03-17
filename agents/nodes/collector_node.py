import os
import subprocess
import json
import uuid
import shutil
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_mistralai import ChatMistralAI
from agents.state import AgentState, sanitize_filename
from utils.logger import get_logger

logger = get_logger("collector_node")
llm = ChatMistralAI(model="codestral-latest", temperature=0)


def collector_node(state: AgentState):
    """Узел сборщика. Принимает current_source, генерирует python-скрипт и запускает его в subprocess."""
    source = state.get("current_source")
    retries = state.get("current_retries", 0)
    error = state.get("current_error")
    run_dir = state.get("run_dir", "data/runs/default")

    if not source:
        logger.debug("[DEBUG]: Нет текущего источника для сбора.")
        return {}

    source_name = source.get("name", str(uuid.uuid4()))
    safe_name = sanitize_filename(source_name)
    os.makedirs(f"{run_dir}/raw/media", exist_ok=True)
    os.makedirs(f"{run_dir}/tmp", exist_ok=True)
    output_file_path = os.path.abspath(f"{run_dir}/tmp/{safe_name}.json")

    temp_libs_dir = os.path.abspath(f"{run_dir}/tmp/libs_{safe_name}")

    logger.info(f"[INFO]: [{safe_name}] Начало сбора данных. Попытка {retries + 1}/3.")

    system_prompt = f"""Ты AI-разработчик. Твоя задача - написать надежный Python-скрипт для сбора данных.
    Источник: {json.dumps(source, ensure_ascii=False)}
    Путь для сохранения результата: {output_file_path}
    
    ТРЕБОВАНИЯ:
    1. ФОРМАТ ВЫВОДА: Итоговые данные должны быть сохранены в файл `{output_file_path}` СТРОГО в формате списка словарей (JSON массив).
    2. ИЗОБРАЖЕНИЯ/АУДИО: Если датасет содержит медиафайлы, программно создай папку (например, `os.makedirs('data/raw/media', exist_ok=True)`) и сохраняй их туда. В итоговый JSON записывай только локальные пути к файлам и их метки (labels). Бинарные данные в JSON писать ЗАПРЕЩЕНО!
    3. ЛИМИТ РАЗМЕРА: Обязательно проверяй размер датасета до скачивания. Если он весит больше 300MB, НЕ скачивай его. Просто сохрани в `{output_file_path}` JSON с одним элементом: [{{"is_large_link_only": True, "url": "ссылка_на_датасет", "name": "{source_name}"}}].
    4. ЗАВИСИМОСТИ: Если нужны внешние библиотеки (кроме встроенных, pandas, playwright, datasets, kaggle), ОБЯЗАТЕЛЬНО укажи их на первой строке кода: `# REQUIREMENTS: lib1 lib2`
    5. ПАРСИНГ: Если используешь веб-парсинг, применяй `playwright.sync_api` (headless=True). Обязательно закрывай браузер корректно (лучше всего использовать менеджер контекста `with sync_playwright() as p:`).
    6. KAGGLE: Если источник с Kaggle, используй библиотеку `kaggle` (авторизация уже настроена через KAGGLE_API_TOKEN).
       - ВАЖНО: Для проверки размера используй `kaggle.api.dataset_view('owner/dataset-name').totalBytes`. Не придумывай атрибуты вроде .size!
       - Если размер <= 300MB, скачай архив, распакуй его, прочитай содержимое (например, CSV через pandas) и ОБЯЗАТЕЛЬНО пересохрани нужные данные в финальный JSON `{output_file_path}`.
    
    ВЕРНИ СТРОГО ТОЛЬКО КОД. Без приветствий, пояснений и markdown-блоков (```python).
    """

    messages = [SystemMessage(content=system_prompt)]

    if error:
        logger.warning(
            f"[WARNING]: [{safe_name}] Запуск режима самокоррекции. Прошлая ошибка: {error}"
        )
        correction_prompt = f"Твой прошлый скрипт упал с ошибкой:\n{error}\nИсправь коди верни только исправленный Python-скрипт."
        messages.append(HumanMessage(content=correction_prompt))

    logger.debug(f"[DEBUG]: [{safe_name}] Генерация скрипта...")

    script_content = llm.invoke(messages).content.strip()
    script_content = script_content.replace("```python", "").replace("```", "").strip()

    script_path = os.path.abspath(f"{run_dir}/tmp/script_{safe_name}.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script_content)

    env = os.environ.copy()
    first_line = script_content.split("\n")[0].strip()
    if first_line.startswith("# REQUIREMENTS:"):
        libs = first_line.replace("# REQUIREMENTS:", "").strip().split()
        if libs:
            logger.info(f"[INFO]: Установка временных зависимостей: {libs}")
            os.makedirs(temp_libs_dir, exist_ok=True)
            subprocess.run(
                ["python", "-m", "pip", "install", "--target", temp_libs_dir] + libs,
                capture_output=True,
            )
            env["PYTHONPATH"] = temp_libs_dir + os.pathsep + env.get("PYTHONPATH", "")

    logger.debug(f"[DEBUG]: [{safe_name}] Запуск subprocess для {script_path}...")
    try:
        result = subprocess.run(
            ["python", script_path],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )

        if result.returncode != 0:
            raise subprocess.CalledProcessError(
                result.returncode,
                result.args,
                output=result.stdout,
                stderr=result.stderr,
            )

        logger.info(
            f"[INFO]: [{safe_name}] Скрипт успешно отработал. Данные сохранены в {output_file_path}"
        )

        if not os.path.exists(output_file_path):
            raise FileNotFoundError(
                f"Скрипт выполнился, но файл {output_file_path} не был создан."
            )

        current_raw = state.get("raw_datasets", [])
        return {
            "raw_datasets": current_raw + [output_file_path],
            "current_error": None,
            "current_retries": retries,
        }

    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ) as e:
        error_msg = str(e)
        if hasattr(e, "stderr") and e.stderr:
            error_msg += f"\nSTDERR: {e.stderr}"

        logger.error(f"[{safe_name}] Ошибка выполнения скрипта: {error_msg}")

        return {"current_error": error_msg, "current_retries": retries + 1}

    finally:
        # Убираем за собой скрипт и временные зависимости
        if os.path.exists(script_path):
            os.remove(script_path)
        if os.path.exists(temp_libs_dir):
            shutil.rmtree(temp_libs_dir, ignore_errors=True)
