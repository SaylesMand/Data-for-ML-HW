import os
import glob
import nbformat as nbf
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from agents.state import AgentState, sanitize_filename
from utils.logger import get_logger

logger = get_logger("eda_node")

primary_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2, max_retries=1, max_tokens=8192)
fallback_llm = ChatGroq(model="moonshotai/kimi-k2-instruct", temperature=0.2, max_retries=1, max_tokens=8192)

llm = primary_llm.with_fallbacks([fallback_llm])

def eda_node(state: AgentState):
    """
    Узел генерации EDA. Агент анализирует структуру данных и задачу пользователя,
    чтобы написать индивидуальный код для Jupyter Notebook.
    """
    datasets = state.get("standardized_datasets", [])
    user_query = state.get("user_query", "Анализ данных")
    run_dir = state.get("run_dir", "data/runs/default")

    if not datasets:
        logger.warning("[WARNING]: Нет стандартизированных датасетов для EDA.")
        return {}

    eda_path = os.path.join(run_dir, "EDA_Report.ipynb")
    logger.info(f"[INFO]: Интеллектуальная генерация EDA-ноутбука: {eda_path}")

    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(f"# Автоматический EDA\n**Исходная ML-задача:** {user_query}"))
    
    setup_code = """import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
sns.set_theme(style="whitegrid")
warnings.filterwarnings('ignore')
"""
    cells.append(nbf.v4.new_code_cell(setup_code))

    for i, df in enumerate(datasets):
        if df.empty:
            continue
            
        raw_source_name = (
            df["source"].iloc[0]
            if "source" in df.columns and not df.empty
            else f"dataset_{i}"
        )
        source_name = sanitize_filename(raw_source_name)
        
        search_pattern = os.path.join(run_dir, f"raw/collected_{source_name}.*")
        matching_files = glob.glob(search_pattern)
        
        if not matching_files:
            logger.warning(f"[WARNING]: Файл датасета {source_name} не найден на диске. Пропуск EDA для него.")
            continue
            
        actual_path = matching_files[0]
        rel_path = f"raw/{os.path.basename(actual_path)}"
        
        cells.append(nbf.v4.new_markdown_cell(f"--- \n## Анализ датасета: `{source_name}`"))

        columns = list(df.columns)
        sample_data = df.head(3).to_dict(orient="records") 
        
        prompt = f"""Ты Senior Data Scientist.
        Пользователь собирает данные для решения ML-задачи: "{user_query}"
        Ты анализируешь датасет "{source_name}".
        Путь к файлу: '{rel_path}'
        Колонки: {columns}
        Пример данных: {sample_data}
        
        Твоя задача — написать Python код (pandas, matplotlib, seaborn) для загрузки данных и проведения EDA.
        Ориентируйся на исходную задачу пользователя! Например:
        - Если это предсказание цены (регрессия), построй гистограмму целевой переменной, boxplots цен по категориям и тепловую карту корреляций (только для числовых колонок).
        - Если это классификация или NLP, посмотри распределение классов или длину текста.
        - Найди пропуски и выведи их количество, если они есть.
        
        ВАЖНО:
        1. Сначала напиши код для загрузки файла '{rel_path}' в переменную `df`. Самостоятельно выбери нужный метод (`pd.read_csv`, `pd.read_parquet`, `pd.read_json` и т.д.) исходя из расширения файла. 
        2. После загрузки выведи `display(df.head(3))` и `df.info()`.
        3. Перед выводом тепловой карты корреляций (heatmap), обязательно выбери только числовые колонки: `numeric_df = df.select_dtypes(include='number')`.
        4. Верни СТРОГО только код на Python. Никаких комментариев типа "Вот твой код" и markdown-разметки (```python).
        """
        
        logger.debug(f"[DEBUG]: Запрос к LLM на генерацию EDA для {source_name}...")
        response = llm.invoke([SystemMessage(content=prompt)]).content.strip()
        clean_code = response.replace("```python", "").replace("```", "").strip()
        
        cells.append(nbf.v4.new_code_cell(clean_code))

    nb['cells'] = cells
    with open(eda_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)

    logger.info(f"[INFO]: EDA-ноутбук успешно сгенерирован в {eda_path}")
    
    return {}