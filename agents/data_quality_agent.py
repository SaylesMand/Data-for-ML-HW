import os
import sys
import json
import subprocess
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from utils.logger import get_logger

logger = get_logger("data_quality_agent")


class DataQualityAgent:
    def __init__(
        self,
        llm_model="moonshotai/kimi-k2-instruct-0905",
        run_dir="data/runs/quality_reports",
    ):
        primary_llm = ChatGroq(
            model=llm_model, temperature=0.1, max_retries=1, timeout=80
        )
        fallback_llm = ChatGroq(
            model="qwen3-32b", temperature=0.1, max_retries=1, timeout=80
        )

        self.llm = primary_llm.with_fallbacks([fallback_llm])
        self.run_dir = run_dir
        self.plots_dir = os.path.join(self.run_dir, "plots")
        os.makedirs(self.plots_dir, exist_ok=True)

    def _sanitize_report(self, obj):
        """
        Рекурсивно очищает словарь от типов numpy/pandas,
        превращая их в базовые типы Python для безопасной JSON-сериализации.
        """
        import numpy as np

        if isinstance(obj, dict):
            return {str(k): self._sanitize_report(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._sanitize_report(i) for i in obj]
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return self._sanitize_report(obj.tolist())
        elif isinstance(obj, pd.Series):
            return self._sanitize_report(obj.to_dict())
        elif pd.isna(obj):
            return None
        return obj

    def _get_data_profile(self, df: pd.DataFrame) -> dict:
        """Создает математический и структурный профиль датасета для передачи в LLM."""
        stats = (
            df.describe(include="all")
            .where(pd.notnull(df.describe(include="all")), None)
            .to_dict()
        )

        return {
            "shape": df.shape,
            "dtypes": df.dtypes.astype(str).to_dict(),
            "summary_stats": stats,
            "sample_data": df.head(3)
            .where(pd.notnull(df.head(3)), None)
            .to_dict(orient="records"),
        }

    def _install_dependencies(self, script_content: str, agent_step: str):
        """Парсит REQUIREMENTS, устанавливает библиотеки в общую папку и добавляет их в sys.path"""
        first_line = script_content.split("\n")[0].strip()
        if first_line.startswith("# REQUIREMENTS:"):
            raw_libs = first_line.replace("# REQUIREMENTS:", "").strip().split()

            stdlib_names = (
                sys.stdlib_module_names
                if hasattr(sys, "stdlib_module_names")
                else {"json", "os", "sys", "time", "datetime", "re", "math"}
            )
            libs = [lib for lib in raw_libs if lib not in stdlib_names]

            if libs:
                logger.info(f"[INFO]: Установка зависимостей ({agent_step}): {libs}")
                
                shared_libs_dir = os.path.abspath(
                    os.path.join(self.run_dir, "shared_libs")
                )
                os.makedirs(shared_libs_dir, exist_ok=True)

                pip_result = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--target", shared_libs_dir]
                    + libs,
                    capture_output=True,
                    text=True,
                )

                if pip_result.returncode != 0:
                    logger.warning(
                        f"[WARNING]: Ошибка pip install: {pip_result.stderr}"
                    )
                else:
                    if shared_libs_dir not in sys.path:
                        sys.path.insert(0, shared_libs_dir)

    def detect_issues(
        self, df: pd.DataFrame, user_query: str = "Неизвестная ML-задача"
    ) -> dict:
        """
        Узел 'Детектив'.
        Анализирует профиль, пишет скрипт для поиска базовых и доменных (CV/NLP/Tabular) аномалий.
        """
        logger.info(f"[INFO]: Запуск агента-детектива. Задача: {user_query}")

        profile = self._get_data_profile(df)

        system_prompt = f"""Ты Senior Data Scientist и AI-детектив. Твоя задача — проанализировать данные и написать Python-код для выявления проблем.

        Исходная ML-задача: "{user_query}"
        Профиль данных: {json.dumps(profile, ensure_ascii=False)}
        Директория для графиков: '{self.plots_dir}'

        ТРЕБОВАНИЯ К ЛОГИКЕ:
        1. ОПРЕДЕЛЕНИЕ ДОМЕНА: Проанализируй `user_query` и типы данных, чтобы понять домен (Tabular, NLP, CV, Speech, Time Series).
        2. БАЗОВЫЕ ПРОБЛЕМЫ: Вычисли (если применимо к домену):
           - Пропуски (missing)
           - Дубликаты (duplicates)
           - Выбросы (outliers) — динамически выбери метод для числовых колонок.
           - Дисбаланс классов (imbalance) — для категориальных фичей или таргета.
        3. ДОМЕННЫЕ ПРОБЛЕМЫ (ИССЛЕДОВАНИЕ): Опираясь на домен, выяви еще 2-3 специфичные проблемы. Возможные примеры:
           - Для NLP: слишком короткие/длинные тексты, пустые строки (" "), обилие спецсимволов.
           - Для CV (если есть пути/размеры): аномальные aspect ratio, битые ссылки, подозрительно маленькие bounding boxes.
           - Для Speech: выбросы в длительности аудио (если есть такая колонка).
           - Для Tabular: мультиколлинеарность, константные признаки, смешанные типы данных.
           Напиши код для детектирования выбранных 2-3 доменных проблем!
        4. ВИЗУАЛИЗАЦИЯ: Добавь код (matplotlib/seaborn) для генерации графиков найденных проблем (матрица пропусков, гистограммы длин текстов, boxplots и т.д.). Сохрани их в '{self.plots_dir}' (`plt.savefig`).
        5. ФОРМАТ ВЫВОДА: Итоговый отчет должен быть присвоен переменной `report`:
           `report = {{"missing": {{...}}, "duplicates": N, "outliers": {{...}}, "imbalance": {{...}}, "custom_issues": {{"название_проблемы_1": {{...}}, "название_проблемы_2": {{...}}}}}}`
        6. ЗАВИСИМОСТИ: Если тебе нужны сторонние библиотеки (например, `scipy` или `scikit-learn`), ОБЯЗАТЕЛЬНО укажи их в самой первой строке кода в формате:
           # REQUIREMENTS: scipy scikit-learn
           
        ПРАВИЛА КОДА:
        - Данные УЖЕ загружены в переменную `df`. Библиотеки `pd`, `plt`, `sns` импортированы.
        - Верни СТРОГО только исполняемый Python-код без markdown-тегов и текста.
        """

        messages = [SystemMessage(content=system_prompt)]
        max_retries = 3

        for attempt in range(max_retries):
            logger.debug(
                f"[DEBUG]: Генерация кода детектива (Попытка {attempt + 1}/{max_retries})..."
            )

            response = self.llm.invoke(messages).content.strip()
            script_content = (
                response.replace("```python", "").replace("```", "").strip()
            )
            
            self._install_dependencies(script_content, "detect")
            local_scope = {"df": df.copy(), "pd": pd, "plt": plt, "sns": sns, "os": os}

            try:
                exec(script_content, globals(), local_scope)

                if "report" not in local_scope:
                    raise ValueError(
                        "Скрипт выполнился, но переменная 'report' не была создана."
                    )

                raw_report = local_scope["report"]
                quality_report = self._sanitize_report(raw_report)

                missing_cols = len(
                    [k for k, v in quality_report.get("missing", {}).items() if v > 0]
                )
                custom_issues_found = list(
                    quality_report.get("custom_issues", {}).keys()
                )

                logger.info("[INFO]: Детектив завершил работу.")
                logger.info(
                    f"[INFO]: Базовые проблемы -> Пропуски в {missing_cols} колонках, Дубликатов: {quality_report.get('duplicates', 0)}."
                )
                logger.info(
                    f"[INFO]: Специфичные доменные проблемы -> {custom_issues_found}"
                )

                return quality_report

            except Exception as e:
                logger.warning(f"[WARNING]: Ошибка при выполнении кода детектива: {e}")
                if attempt < max_retries - 1:
                    messages.append(
                        HumanMessage(
                            content=f"Твой код вызвал ошибку: {e}. Исправь логику и верни только чистый Python-код."
                        )
                    )
                else:
                    logger.error("[ERROR]: Лимит попыток самокоррекции исчерпан.")
                    return {"error": str(e), "status": "failed"}

    def fix(
        self,
        df: pd.DataFrame,
        quality_report: dict,
        user_query: str = "Неизвестная ML-задача",
    ) -> pd.DataFrame:
        """
        Шаг 3: Узел 'Хирург'.
        Агент САМОСТОЯТЕЛЬНО анализирует отчет детектива и домен, выбирает стратегии чистки
        и генерирует отказоустойчивый pandas-код для их применения.
        """
        logger.info(
            f"[INFO]: Запуск агента-хирурга. Автономный выбор стратегии для задачи: {user_query}"
        )

        profile = self._get_data_profile(df)

        system_prompt = f"""Ты Senior ML Engineer и автономный Data Surgeon. Твоя задача — проанализировать найденные проблемы и самостоятельно выбрать и применить оптимальную стратегию очистки данных.

        Исходная ML-задача: "{user_query}"
        Профиль данных: {json.dumps(profile, ensure_ascii=False)}
        Отчет о проблемах (Quality Report): {json.dumps(quality_report, ensure_ascii=False)}

        ТРЕБОВАНИЯ К ЛОГИКЕ:
        1. АНАЛИЗ И СТРАТЕГИЯ: Изучи `Quality Report` и профиль данных. Учитывая домен задачи (NLP, CV, Speech, Tabular), САМОСТОЯТЕЛЬНО реши, как устранять каждую проблему:
           - Пропуски: где использовать удаление (dropna), где медиану (для чисел), а где константную заглушку или моду (для категорий/текста).
           - Дубликаты: удалять ли их полностью (`drop_duplicates()`). Учитывай, что в некоторых доменах (например, очень короткие тексты в NLP) дубликаты могут быть нормой.
           - Выбросы: выбрать обрезку (clip/winsorization), удаление или логарифмирование.
           - Специфичные доменные проблемы (custom_issues): напиши логику для устранения найденных кастомных аномалий (например, удаление пустых текстов, исправление инвертированных bounding boxes, удаление отрицательных цен).
        2. НАПИСАНИЕ КОДА: Напиши надежный pandas-код, реализующий выбранные тобой стратегии. 
        3. ОТКАЗОУСТОЙЧИВОСТЬ: Код не должен падать, если каких-то проблем по факту нет в датафрейме (делай проверки `if col in df.columns:`).
        4. ФОРМАТ ВЫВОДА: Сохрани итоговый очищенный датафрейм в переменную `df_clean`.
        5. ЗАВИСИМОСТИ: Если нужны сторонние библиотеки, укажи в первой строке:
           # REQUIREMENTS: scipy scikit-learn

        ПРАВИЛА КОДА:
        - Исходные данные УЖЕ загружены в переменную `df`. Библиотеки `pd` и `numpy` как `np` импортированы.
        - Сделай копию перед очисткой: `df_clean = df.copy()` и работай исключительно с ней.
        - Верни СТРОГО только исполняемый Python-код. Никаких markdown-тегов (```python) и пояснений.
        """

        messages = [SystemMessage(content=system_prompt)]
        max_retries = 3

        for attempt in range(max_retries):
            logger.debug(
                f"[DEBUG]: Генерация кода хирурга (Попытка {attempt + 1}/{max_retries})..."
            )

            response = self.llm.invoke(messages).content.strip()
            script_content = (
                response.replace("```python", "").replace("```", "").strip()
            )

            self._install_dependencies(script_content, "fix")
            local_scope = {
                "df": df.copy(),
                "pd": pd,
                "np": __import__("numpy"),
                "quality_report": quality_report,
            }

            try:
                exec(script_content, globals(), local_scope)

                if "df_clean" not in local_scope:
                    raise ValueError(
                        "Скрипт выполнился, но переменная 'df_clean' не была создана."
                    )

                df_clean = local_scope["df_clean"]

                rows_before = len(df)
                rows_after = len(df_clean)
                logger.info(
                    f"[INFO]: Хирург завершил работу. Строк до: {rows_before}, Строк после: {rows_after}. Удалено строк: {rows_before - rows_after}."
                )

                return df_clean

            except Exception as e:
                logger.warning(f"[WARNING]: Ошибка при выполнении кода хирурга: {e}")
                if attempt < max_retries - 1:
                    messages.append(
                        HumanMessage(
                            content=f"Твой код вызвал ошибку: {e}. Исправь логику pandas и верни только чистый Python-код."
                        )
                    )
                else:
                    logger.error(
                        "[ERROR]: Лимит попыток хирурга исчерпан. Возвращаем исходный датафрейм."
                    )
                    return df  # Fallback: возвращаем грязный датафрейм, чтобы пайплайн не упал полностью

    def compare(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        quality_report: dict,
        user_query: str = "Неизвестная ML-задача",
    ) -> str:
        """
        Шаг 4: Узел 'Аналитик'.
        Агент САМОСТОЯТЕЛЬНО решает, какие метрики изменились, вычисляет их через pandas-код,
        и генерирует аргументированный Markdown-отчет об очистке.
        """
        logger.info(
            f"[INFO]: Запуск агента-аналитика. Автономное сравнение для задачи: {user_query}"
        )

        system_prompt = f"""Ты Senior Data Analyst и AI-Technical Writer. Твоя задача — проанализировать изменения в данных ДО и ПОСЛЕ очистки и написать Python-код, который сгенерирует финальный Markdown-отчет.

        Исходная ML-задача: "{user_query}"
        Отчет детектива (какие проблемы были изначально): {json.dumps(quality_report, ensure_ascii=False)}

        ТРЕБОВАНИЯ К ЛОГИКЕ (БЕЗ ХАРДКОДА):
        1. ВЫЧИСЛЕНИЕ МЕТРИК: Напиши код, который сравнивает `df_before` и `df_after`. 
           - Самостоятельно определи, что нужно сравнить, опираясь на 'Отчет детектива'.
           - Например, если были пропуски — посчитай их количество до и после. Если были выбросы — сравни среднее и стандартное отклонение (std) до и после. Если удалялись строки — посчитай разницу в `len()`.
        2. АРГУМЕНТАЦИЯ (REASONING): Внутри скрипта сформируй текстовые блоки, которые объясняют, *почему* произошедшие изменения (например, удаление выбросов или заполнение пропусков) — это правильный шаг для задачи "{user_query}".
        3. ГЕНЕРАЦИЯ MARKDOWN: Скрипт должен динамически собрать строку в формате Markdown. Она должна включать:
           - Заголовок и краткое саммари.
           - Сравнительную таблицу (Свойство | Было | Стало).
           - Раздел "Обоснование стратегии" (объяснение физического/математического смысла изменений под конкретный домен ML).
        4. ФОРМАТ ВЫВОДА: Сохрани итоговую строку Markdown в переменную `markdown_report`.
        5. ЗАВИСИМОСТИ: Если нужны сторонние библиотеки, укажи в первой строке:
           # REQUIREMENTS: scipy

        ПРАВИЛА КОДА:
        - Данные УЖЕ загружены в переменные `df_before` и `df_after`. Библиотеки `pd` и `np` импортированы.
        - Верни СТРОГО только исполняемый Python-код без markdown-тегов (```python) и текста.
        - Убедись, что итоговый текст красиво отформатирован с использованием f-строк (f"...") и сохранен в `markdown_report`.
        """

        messages = [SystemMessage(content=system_prompt)]
        max_retries = 3

        for attempt in range(max_retries):
            logger.debug(
                f"[DEBUG]: Генерация кода аналитика (Попытка {attempt + 1}/{max_retries})..."
            )

            response = self.llm.invoke(messages).content.strip()
            script_content = (
                response.replace("```python", "").replace("```", "").strip()
            )

            self._install_dependencies(script_content, "compare")
            local_scope = {
                "df_before": df_before.copy(),
                "df_after": df_after.copy(),
                "pd": pd,
                "np": __import__("numpy"),
            }

            try:
                exec(script_content, globals(), local_scope)

                if "markdown_report" not in local_scope:
                    raise ValueError(
                        "Скрипт выполнился, но переменная 'markdown_report' не была создана."
                    )

                final_report = local_scope["markdown_report"]

                logger.info(
                    "[INFO]: Сравнительный отчет и аргументация успешно сгенерированы."
                )
                return final_report

            except Exception as e:
                logger.warning(f"[WARNING]: Ошибка при выполнении кода аналитика: {e}")
                if attempt < max_retries - 1:
                    messages.append(
                        HumanMessage(
                            content=f"Твой код вызвал ошибку: {e}. Исправь логику pandas/генерации строки и верни только чистый Python-код."
                        )
                    )
                else:
                    logger.error("[ERROR]: Лимит попыток аналитика исчерпан.")
                    return f"# Ошибка генерации отчета\nНе удалось автоматически сравнить датасеты из-за ошибки: {e}"
