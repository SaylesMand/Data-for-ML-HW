import os
import yaml
import pandas as pd
from typing import List
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from agents.graph import build_data_collection_graph
from utils.logger import get_logger

logger = get_logger("agent_init")

class DataCollectionAgent:
    def __init__(self, config_path: str = "config.yaml", user_query: str = None, run_dir: str = "data/runs/default"):
        self.config_path = config_path
        self.config = self._load_or_generate_config(user_query)
        self.config["run_dir"] = run_dir
        self.graph = build_data_collection_graph()

    def _load_or_generate_config(self, user_query: str) -> dict:
        if os.path.exists(self.config_path):
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
                if config and isinstance(config, dict):
                    logger.info(
                        f"[INFO]: Конфигурация успешно загружена из {self.config_path}"
                    )
                    return config
                else:
                    logger.warning("[WARNING]: Существующий config.yaml поврежден или имеет неверный формат. Будет сгенерирован новый.")

        if not user_query:
            raise ValueError(
                f"Файл {self.config_path} не найден или пуст, а параметр user_query не передан. Невозможно инициализировать агента."
            )

        logger.warning(
            f"[WARNING]: {self.config_path} не найден или поврежден. Запуск генерации конфигурации..."
        )

        primary_llm = ChatGroq(model="qwen/qwen3-32b", temperature=0.2, max_retries=1)
        fallback_llm = ChatGroq(model="moonshotai/kimi-k2-instruct", temperature=0.2, max_retries=1)

        llm = primary_llm.with_fallbacks([fallback_llm])

        system_prompt = """Ты AI-ассистент архитектора данных. Твоя задача - сгенерировать стартовый файл config.yaml.
        
        Основываясь на запросе пользователя, сформируй YAML с двумя ключами:
        1. 'task_description': подробное и понятное описание ML-задачи, чтобы другие агенты поняли контекст.
        2. 'sources': пустой список [] (агент-планировщик сам найдет источники в интернете).
        
        Верни СТРОГО только валидный YAML код без markdown-тегов (```yaml) и без пояснений.
        Пример ответа:
        task_description: "Сбор датасета с отзывами на электронику для задачи анализа тональности."
        sources: []
        """

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Запрос пользователя: {user_query}"),
        ]

        logger.debug("[DEBUG]: Отправка запроса к LLM для генерации конфига...")
        response = llm.invoke(messages).content.strip()

        yaml_content = response.replace("```yaml", "").replace("```", "").strip()

        try:
            config_data = yaml.safe_load(yaml_content)
            
            if not isinstance(config_data, dict):
                raise ValueError("Распарсенный YAML не является словарем.")

            with open(self.config_path, "w", encoding="utf-8") as f:
                yaml.dump(config_data, f, allow_unicode=True, sort_keys=False)

            logger.info(
                f"[INFO]: Конфигурация сгенерирована и сохранена в {self.config_path}"
            )
            return config_data

        except (yaml.YAMLError, ValueError) as e:
            logger.error(
                f"[ERROR]: Ошибка при обработке YAML от LLM: {e}\nОтвет модели:\n{yaml_content}"
            )
            fallback_config = {"task_description": user_query, "sources": []}
            
            with open(self.config_path, "w", encoding="utf-8") as f:
                yaml.dump(fallback_config, f, allow_unicode=True, sort_keys=False)
            
            logger.info("[INFO]: Создан базовый fallback-конфиг.")
            return fallback_config

    def run(self, sources: List[dict] = None) -> list[pd.DataFrame]:
        """
        Запускает графового агента.
        Возвращает список независимых стандартизированных датафреймов.
        """
        initial_sources = sources if sources else self.config.get("sources", [])

        initial_state = {
            "user_query": self.config.get("task_description", "Сбор датасетов"),
            "sources_to_process": initial_sources,
            "raw_datasets": [],
            "standardized_datasets": [],
            "messages": [],
            "run_dir": self.config.get("run_dir", "data/runs/default"),
            "current_source": None,
            "current_retries": 0,
            "current_error": None,
        }

        print("Запуск агента сбора данных. Следите за логами в logs/agent.log...")

        config = {"recursion_limit": 150}
        
        final_state = self.graph.invoke(initial_state, config=config)

        all_datasets = final_state.get("standardized_datasets", [])

        return all_datasets