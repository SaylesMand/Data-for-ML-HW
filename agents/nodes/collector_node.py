import os
import subprocess
import json
import uuid
import sys
import shutil
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from agents.state import AgentState, sanitize_filename
from utils.logger import get_logger

logger = get_logger("collector_node")

primary_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_retries=1,
    max_tokens=8192,
    timeout=80,
)

fallback_llm = ChatGroq(
    model="moonshotai/kimi-k2-instruct",
    temperature=0,
    max_retries=1,
    max_tokens=8192,
    timeout=80,
)

llm = primary_llm.with_fallbacks([fallback_llm])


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

    system_prompt = f"""Ты AI-разработчик. Твоя задача - написать максимально отказоустойчивый Python-скрипт для сбора данных.
    Источник: {json.dumps(source, ensure_ascii=False)}
    Путь для сохранения результата: {output_file_path}
    
    СТРОГИЕ ТРЕБОВАНИЯ К ЛОГИКЕ:
    1. АНАЛИЗ ИСТОЧНИКА: Перед написанием кода проанализируй URL и тип источника. 
       - Если это прямая ссылка на файл (raw .csv, .zip, .json), используй `requests`.
       - Если это известная платформа для размещения датасетов, у которой есть своя официальная Python-библиотека (например, библиотека `datasets` для HuggingFace или `kaggle` для Kaggle), КАТЕГОРИЧЕСКИ ЗАПРЕЩАЕТСЯ делать прямые HTTP-запросы. Ты обязан использовать их официальную библиотеку.
       - Если это веб-страница без API, используй методы веб-скрапинга.
    2. ДИНАМИЧЕСКИЙ ПОИСК: Если ты скачиваешь и распаковываешь архив (ZIP/TAR), ЗАПРЕЩЕНО хардкодить пути к файлам внутри него. Используй `glob.glob(os.path.join(temp_dir, "**/*.csv"), recursive=True)`.
    3. ЛОГИРОВАНИЕ: Добавляй `print()` на каждом критическом этапе: "Файл скачан", "Архив распакован", "Найдены файлы", "Прочитано строк: X". 
    4. ФОРМАТ ВЫВОДА: Итоговые данные должны быть сохранены в `{output_file_path}` СТРОГО в формате JSON-массива (список словарей). 
    5. ЛИМИТ РАЗМЕРА: Для прямых ссылок проверяй `Content-Length`. Если > 300MB, сохрани заглушку: [{{"is_large_link_only": True, "url": "ссылка", "name": "{source_name}"}}]. Для Kaggle используй try/except: при 403 ошибке сохраняй такую же заглушку.
    6. ЗАВИСИМОСТИ: В первой строке скрипта перечисли ТОЛЬКО те сторонние библиотеки, которые ты решил использовать для этого конкретного источника.
       Формат: `# REQUIREMENTS: lib_name1 lib_name2`
    7. ЗАЩИТА ОТ МУСОРА: Если ты скачиваешь данные через `requests` (особенно JSON API), ОБЯЗАТЕЛЬНО проверяй структуру ответа перед сохранением (например, через `response.json()`). Если в ответ пришел HTML (текст начинается с <!DOCTYPE или <html), НЕ СОХРАНЯЙ его. Сгенерируй пустой JSON `[]` или выбрось исключение `raise ValueError("Получен HTML вместо данных")`.
    
    ВЕРНИ СТРОГО ТОЛЬКО КОД. Без приветствий и markdown-блоков.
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
        raw_libs = first_line.replace("# REQUIREMENTS:", "").strip().split()
        
        stdlib_names = sys.stdlib_module_names if hasattr(sys, "stdlib_module_names") else {'json', 'os', 'sys', 'time', 'datetime', 're', 'math', 'io'}
        libs = [lib for lib in raw_libs if lib not in stdlib_names]

        if libs:
            logger.info(f"[INFO]: Установка временных зависимостей: {libs}")
            os.makedirs(temp_libs_dir, exist_ok=True)
            pip_result = subprocess.run(
                ["python", "-m", "pip", "install", "--target", temp_libs_dir] + libs,
                capture_output=True,
                text=True
            )
            
            if pip_result.returncode != 0:
                 logger.warning(f"[WARNING]: Ошибка pip install. STDERR: {pip_result.stderr}")
            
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

        return {
            "raw_datasets": [output_file_path],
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
        if os.path.exists(script_path):
            os.remove(script_path)
        if os.path.exists(temp_libs_dir):
            shutil.rmtree(temp_libs_dir, ignore_errors=True)
