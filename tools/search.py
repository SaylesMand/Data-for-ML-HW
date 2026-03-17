import time
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults
from utils.logger import get_logger

logger = get_logger("search_tool")

_base_search = DuckDuckGoSearchResults(max_results=3)


@tool
def safe_search_tool(query: str) -> str:
    """
    Инструмент для поиска открытых датасетов и информации в интернете.
    """
    try:
        time.sleep(1.5)
        logger.debug(f"[DEBUG]: Выполняю поиск по запросу: {query}")

        return _base_search.invoke(query)

    except Exception as e:
        error_msg = f"Ошибка поиска: DuckDuckGo отклонил запрос ({e}). Попробуй перефразировать запрос или вызвать поиск только один раз."
        logger.warning(f"[WARNING]: {error_msg}")

        return error_msg


def get_search_tool():
    """Возвращает обертку над инструментом поиска."""
    return safe_search_tool
