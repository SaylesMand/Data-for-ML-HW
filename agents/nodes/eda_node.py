import os
import nbformat as nbf
from langchain_core.messages import SystemMessage
from langchain_mistralai import ChatMistralAI
from agents.state import AgentState, sanitize_filename
from utils.logger import get_logger

logger = get_logger("eda_node")
llm = ChatMistralAI(model="mistral-large-latest", temperature=0.2)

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
        
        csv_path = f"raw/collected_{source_name}.csv" 
        
        cells.append(nbf.v4.new_markdown_cell(f"--- \n## Анализ датасета: `{source_name}`"))
        cells.append(nbf.v4.new_code_cell(f"df = pd.read_csv('{csv_path}')\ndisplay(df.head(3))\ndf.info()"))

        columns = list(df.columns)
        sample_data = df.head(3).to_dict(orient="records") 
        
        prompt = f"""Ты Senior Data Scientist.
        Пользователь собирает данные для решения ML-задачи: "{user_query}"
        Ты анализируешь датасет "{source_name}".
        Колонки: {columns}
        Пример данных: {sample_data}
        
        Твоя задача — написать Python код (pandas, matplotlib, seaborn) для проведения EDA.
        Ориентируйся на исходную задачу пользователя! Например:
        - Если это предсказание цены (регрессия), построй гистограмму целевой переменной, boxplots цен по категориям и тепловую карту корреляций (только для числовых колонок).
        - Если это классификация или NLP, посмотри распределение классов или длину текста.
        - Найди пропуски и выведи их количество, если они есть.
        
        ВАЖНО:
        1. Данные УЖЕ загружены в переменную `df`. Не пиши код для загрузки файлов, сразу работай с переменной `df`.
        2. Перед выводом тепловой карты корреляций (heatmap), обязательно выбери только числовые колонки: `numeric_df = df.select_dtypes(include='number')`.
        3. Верни СТРОГО только код на Python. Никаких комментариев типа "Вот твой код" и markdown-разметки (```python).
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