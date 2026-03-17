import pandas as pd
from datetime import datetime
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from agents.state import AgentState
from utils.logger import get_logger

logger = get_logger("standardizer_node")

primary_llm = ChatGroq(
    model="llama-3.3-70b-versatile", temperature=0, max_retries=1, max_tokens=8192
)

fallback_llm = ChatGroq(model="moonshotai/kimi-k2-instruct", temperature=0, max_retries=1, max_tokens=8192)

llm = primary_llm.with_fallbacks([fallback_llm])


def standardizer_node(state: AgentState):
    """
    Узел стандартизации. Приводит датасеты к единому формату.
    """
    raw_datasets = state.get("raw_datasets", [])
    source = state.get("current_source")
    user_query = state.get("user_query", "Неизвестная задача")

    if not raw_datasets or not source:
        logger.warning("[WARNING]: Нет данных или источника для стандартизации.")
        return {"current_source": None}

    latest_raw_path = raw_datasets[-1]
    logger.info(f"[INFO]: Начало стандартизации датасета: {latest_raw_path}")

    try:
        df = pd.read_json(latest_raw_path)
        if df.empty:
            raise ValueError("Собранный датасет пуст.")
    except Exception as e:
        logger.error(f"[ERROR]: Ошибка чтения сырого датасета {latest_raw_path}: {e}")
        return {"current_source": None}

    columns = list(df.columns)
    sample_data = df.head(2).to_dict(orient="records")
    source_name = source.get("name", "unknown_source")
    current_time = datetime.now().isoformat()

    system_prompt = f"""Ты AI-дата-инженер. Твоя задача - написать Python-код (с использованием pandas) для стандартизации датафрейма под конкретную ML-задачу.
    
    Исходная задача пользователя: "{user_query}"
    Текущие колонки датафрейма: {columns}
    Пример данных (первые 2 строки): {sample_data}
    
    Требования:
    1. Проанализируй задачу пользователя и пример данных.
    2. Оставь только те колонки, которые нужны для решения этой задачи. Переименуй их в универсальные, логичные имена (например, если задача требует текста и меток, используй 'text' и 'label'; если это предсказание цен - 'features' и 'price', и так далее).
    3. ОБЯЗАТЕЛЬНО добавь колонку 'source' со значением '{source_name}'.
    4. ОБЯЗАТЕЛЬНО добавь колонку 'collected_at' со значением '{current_time}'.
    5. Удали все остальные ненужные колонки.
    6. ВАЖНО: Если в датафрейме присутствует колонка 'is_large_link_only' или 'url', ОБЯЗАТЕЛЬНО сохрани их, не удаляй! Они нужны для системной логики.
    7. Перед переименованием или фильтрацией колонок убедись, что они существуют в датафрейме, используя проверку if col in df.columns
    
    ВЕРНИ СТРОГО ТОЛЬКО КОД. Без приветствий, пояснений и markdown-блоков. 
    Код будет выполнен через функцию exec(), он должен напрямую изменять переменную `df`.
    """

    messages = [SystemMessage(content=system_prompt)]

    logger.debug("[DEBUG]: генерация кода стандартизации...")
    script_content = llm.invoke(messages).content.strip()
    script_content = script_content.replace("```python", "").replace("```", "").strip()

    local_scope = {"df": df, "pd": pd}

    try:
        exec(script_content, {}, local_scope)
        standardized_df = local_scope["df"]

        required_meta = {"source", "collected_at"}
        if not required_meta.issubset(set(standardized_df.columns)):
            missing = required_meta - set(standardized_df.columns)
            raise ValueError(
                f"После стандартизации отсутствуют системные колонки: {missing}"
            )

        logger.info(
            f"[INFO]: Стандартизация успешно завершена. Итоговые колонки: {list(standardized_df.columns)}. Размер: {standardized_df.shape}"
        )

        return {
            "standardized_datasets": [standardized_df],
            "current_source": None,
            "current_error": None,
        }

    except Exception as e:
        logger.error(
            f"[ERROR]: Ошибка при выполнении кода стандартизации:\nКод:\n{script_content}\nОшибка: {e}"
        )
        return {"current_source": None}
