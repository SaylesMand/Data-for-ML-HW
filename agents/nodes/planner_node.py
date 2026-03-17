import json
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_mistralai import ChatMistralAI
from langgraph.prebuilt import ToolNode
from agents.state import AgentState
from tools.search import get_search_tool
from utils.logger import get_logger

logger = get_logger("planner_node")

llm = ChatMistralAI(model="mistral-large-latest", temperature=0)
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

    logger.info("[INFO]: Очередь источников пуста. Запускаю поиск новых данных.")
    system_prompt = """Ты AI-исследователь данных. Твоя задача - найти открытые датасеты (Kaggle, HuggingFace, API или сайты для скрапинга) по запросу пользователя.
    Используй инструмент поиска. Если результаты поиска недостаточны, вызови поиск снова с другим запросом.
    Когда найдешь 2-3 хороших источника, верни СТРОГО валидный JSON - список словарей.
    Пример:
    [
      {"type": "hf_dataset", "name": "imdb", "url": "https://huggingface.co/datasets/imdb"},
      {"type": "scrape", "name": "amazon_reviews", "url": "https://amazon.com/..."}
    ]
    Не пиши никаких пояснений, только JSON. НЕ ИСПОЛЬЗУЙ markdown-теги ```json."""

    invoke_messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Найди источники для задачи: {query}"),
    ]

    max_parse_retries = 3
    parse_attempts = 0
    new_sources = []

    while True:
        logger.debug("[DEBUG]: Отправка запроса к LLM...")
        response = llm_with_tools.invoke(invoke_messages)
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

        tool_names = [tc["name"] for tc in response.tool_calls]
        logger.info(f"[INFO]: LLM вызывает инструменты: {tool_names}")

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
