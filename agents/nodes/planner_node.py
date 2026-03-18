import json
import os
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import ToolNode
from agents.state import AgentState
from tools.search import get_search_tool
from utils.logger import get_logger

logger = get_logger("planner_node")

primary_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=1, max_tokens=8192, timeout=80)
fallback_llm = ChatGroq(model="qwen3-32b", temperature=0, max_retries=1, max_tokens=8192, timeout=80)

llm = primary_llm.with_fallbacks([fallback_llm])

search_tool = get_search_tool()
llm_with_tools = llm.bind_tools([search_tool])

tool_node = ToolNode([search_tool])


def planner_node(state: AgentState):
    """
    Узел планирования. Берет следующий источник из очереди.
    Если очередь пуста, ищет новые источники в интернете.
    """
    query = state.get("user_query")
    sources = state.get("sources_to_process", [])
    standardized = state.get("standardized_datasets", []) # <-- Извлекаем готовые датасеты

    if sources:
        current = sources.pop(0)
        logger.info(
            f"[INFO]: Взят источник из очереди: {current.get('name', 'unknown')}"
        )
        return {
            "sources_to_process": sources,
            "current_source": current,
            "current_retries": 0,
            "current_error": None,
        }

    max_datasets = int(os.getenv("MAX_DATASETS", "3"))
    if len(standardized) >= max_datasets:
        logger.info(f"[INFO]: Достигнут лимит собранных датасетов ({len(standardized)}). Переход к экспорту.")
        return {
            "current_source": None
        }

    logger.info("[INFO]: Очередь источников пуста. Запускаю поиск новых данных.")

    system_prompt = """Ты AI-исследователь данных. Твоя задача - найти открытые датасеты (Kaggle, HuggingFace, API или сайты для скрапинга) по запросу пользователя.
    Используй инструмент поиска МАКСИМУМ 1-2 раза. Как только получишь релевантные ссылки, НЕМЕДЛЕННО остановись.
    Верни СТРОГО валидный JSON - список словарей (выбери 2-3 лучших источника из найденных).
    Пример:
    [
      {"type": "hf_dataset", "name": "imdb", "url": "https://huggingface.co/datasets/imdb"}
    ]
    КРИТИЧЕСКОЕ ПРАВИЛО: Итоговый JSON должен быть написан ОБЫЧНЫМ ТЕКСТОМ в твоем ответе (в поле content). КАТЕГОРИЧЕСКИ ЗАПРЕЩАЕТСЯ вызывать инструменты (например, выдуманный инструмент 'json') для возврата результата! Не пиши никаких пояснений, только текст JSON."""

    invoke_messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Найди источники для задачи: {query}"),
    ]

    max_parse_retries = 3
    parse_attempts = 0
    new_sources = []

    max_tool_calls = 5
    tool_attempts = 0

    while True:
        if tool_attempts >= max_tool_calls:
            logger.error(
                f"[ERROR]: Превышен лимит вызовов поиска ({max_tool_calls}). Прерывание."
            )
            return {"current_source": None}

        if tool_attempts == 2:
            logger.info(
                "[INFO]: Принудительно заставляем модель выдать ответ после 2 поисков."
            )
            invoke_messages.append(
                SystemMessage(
                    content="ХВАТИТ ИСКАТЬ. Опираясь на уже найденные данные, немедленно верни JSON-ответ ОБЫЧНЫМ ТЕКСТОМ. Больше не вызывай никакие инструменты!"
                )
            )

        logger.debug("[DEBUG]: Отправка запроса к LLM...")

        try:
            response = llm_with_tools.invoke(invoke_messages)
        except Exception as e:
            error_str = str(e)
            if (
                "tool" in error_str.lower()
                or "json" in error_str.lower()
                or "400" in error_str
            ):
                logger.warning(
                    "[WARNING]: LLM попыталась вызвать выдуманный инструмент. Блокируем ошибку и отправляем корректировку."
                )
                invoke_messages.append(
                    HumanMessage(
                        content="Системная ошибка API: ты попытался вызвать несуществующий инструмент для вывода JSON. Это ЗАПРЕЩЕНО. Пожалуйста, выведи итоговый массив JSON просто как обычный текст в своем ответе."
                    )
                )
                continue
            else:
                # Если это ошибка сети или лимита токенов - пробрасываем дальше
                raise e

        invoke_messages.append(response)

        if not response.tool_calls:
            json_str = response.content.strip()

            start_idx = json_str.find("[")
            end_idx = json_str.rfind("]")
            if start_idx != -1 and end_idx != -1:
                json_str = json_str[start_idx : end_idx + 1]

            try:
                new_sources = json.loads(json_str)
                logger.debug("[DEBUG]: JSON успешно распарсен.")
                break

            except json.JSONDecodeError as e:
                parse_attempts += 1
                if parse_attempts >= max_parse_retries:
                    logger.error(
                        f"Ошибка парсинга JSON. Лимит попыток исчерпан. Ответ: {response.content}"
                    )
                    return {"current_source": None}

                logger.warning(
                    f"[WARNING]: Ошибка парсинга JSON: {e}. Запуск самокоррекции ({parse_attempts}/{max_parse_retries})"
                )

                if not response.content.strip():
                    invoke_messages.pop()

                correction_msg = f"Твой прошлый ответ не является валидным JSON. Ошибка: {e}. Верни СТРОГО чистый JSON-массив, начинающийся со скобки '[', без символов вроде '>' в начале."
                invoke_messages.append(HumanMessage(content=correction_msg))
                continue

        tool_attempts += 1
        tool_names = [tc["name"] for tc in response.tool_calls]
        logger.info(
            f"[INFO]: LLM вызывает инструменты ({tool_attempts}/{max_tool_calls}): {tool_names}"
        )

        tool_results = tool_node.invoke({"messages": [response]})
        invoke_messages.extend(tool_results["messages"])

    if not new_sources:
        logger.warning("[WARNING]: LLM вернула пустой список источников.")
        return {"current_source": None}

    current = new_sources.pop(0)
    logger.info(
        f"[INFO]: Найдено источников {len(new_sources) + 1}. Следующий в работу: {current.get('name')}"
    )

    return {
        "sources_to_process": new_sources,
        "current_source": current,
        "current_retries": 0,
        "current_error": None,
        "messages": [response],
    }
