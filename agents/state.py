import re
import operator
import pandas as pd
from typing import TypedDict, List, Annotated, Optional
from langgraph.graph.message import add_messages
from utils.logger import get_logger

logger = get_logger("state_router")

class AgentState(TypedDict):
    """
    Структура состояния графа LangGraph.
    Хранит глобальный контекст задачи и локальный контекст текущего узла.
    """
    user_query: str
    sources_to_process: List[dict]
    
    raw_datasets: Annotated[List[str], operator.add]
    standardized_datasets: Annotated[List[pd.DataFrame], operator.add]

    messages: Annotated[list, add_messages]

    run_dir: str

    current_source: Optional[dict]
    current_retries: int
    current_error: Optional[str]


def route_after_collection(state: AgentState) -> str:
    """
    Условное ребро (Conditional Edge) для графа.
    Определяет следующий узел после попытки сбора данных (collector_node),
    опираясь на наличие ошибок и счетчик попыток (retries).
    """
    error = state.get("current_error")
    retries = state.get("current_retries", 0)
    source = state.get("current_source", {})
    source_name = source.get("name", "unknown")

    if not error:
        logger.info(
            f"[INFO]: [{source_name}] Сбор данных прошел без ошибок. Переход к стандартизации."
        )
        return "standardizer_node"

    if error and retries < 3:
        logger.warning(
            f"[WARNING]: [{source_name}] Ошибка сбора. Попытка {retries}/3. Возврат в collector_node для исправления кода."
        )
        return "collector_node"

    logger.error(
        f"[ERROR]: [{source_name}] Лимит попыток (3) исчерпан. Источник пропущен. Возврат к planner_node."
    )
    return "planner_node"


def sanitize_filename(name: str) -> str:
    """
    Очищает строку от недопустимых символов для безопасного сохранения файла в ОС.
    """
    safe_name = re.sub(r'[\\/*?:"<>|]', "_", name)
    return safe_name
