# skills/data_quality/scripts/detect_issues.py
import argparse
import os
import sys

# Добавляем корень проекта в sys.path для корректных импортов
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Optional
import numpy as np
from utils.logger import get_logger

# Получаем инстанс логгера
logger = get_logger(__name__)


def detect_data_issues(input_csv: str, output_dir: str) -> Optional[str]:
    """
    Анализирует датасет на наличие типичных проблем качества данных
    и генерирует отчет со статистикой и визуализациями на русском языке.
    """
    try:
        logger.info(f"Чтение датасета из '{input_csv}'...")
        df = pd.read_csv(input_csv)

        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, "quality_report.md")
        report_content = [f"# Отчет о качестве данных: {os.path.basename(input_csv)}\n\n"]

        logger.info("Анализ основной информации...")
        report_content.append("## 1. Основная информация\n")
        report_content.append(f"- **Размерность датасета:** {df.shape}\n")

        # --- 1. Пропущенные значения ---
        logger.info("Анализ пропущенных значений...")
        report_content.append("## 2. Пропущенные значения\n")
        missing_data = df.isnull().sum()
        missing_percentage = (missing_data / len(df)) * 100
        missing_df = pd.DataFrame(
            {"Пропущенные значения": missing_data, "Процент (%)": missing_percentage}
        )
        missing_df = missing_df[missing_df["Пропущенные значения"] > 0].sort_values(
            by="Процент (%)", ascending=False
        )

        if not missing_df.empty:
            report_content.append("Следующие колонки содержат пропуски:\n\n")
            report_content.append(missing_df.to_markdown() + "\n\n")

            # Создание и сохранение heatmap
            plt.figure(figsize=(12, 8))
            sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
            plt.title("Тепловая карта пропущенных значений")
            heatmap_path = os.path.join(output_dir, "missing_heatmap.png")
            plt.savefig(heatmap_path)
            plt.close()
            report_content.append(f"![Тепловая карта пропусков](missing_heatmap.png)\n\n")
        else:
            report_content.append("Пропущенных значений не обнаружено.\n\n")

        # --- 2. Дубликаты ---
        logger.info("Анализ дубликатов...")
        report_content.append("## 3. Дубликаты\n")
        num_duplicates = df.duplicated().sum()
        report_content.append(f"- **Количество полных дублей:** {num_duplicates}\n\n")

        # --- 3. Выбросы ---
        logger.info("Анализ выбросов для числовых колонок...")
        report_content.append("## 4. Анализ выбросов (метод IQR)\n")
        numeric_cols = df.select_dtypes(include=np.number).columns
        if len(numeric_cols) > 0:
            plt.figure(figsize=(15, 7))
            sns.boxplot(data=df[numeric_cols])
            plt.title("Диаграммы размаха (Boxplot) для числовых признаков")
            plt.xticks(rotation=45)
            plt.tight_layout()
            boxplot_path = os.path.join(output_dir, "outliers_boxplot.png")
            plt.savefig(boxplot_path)
            plt.close()
            report_content.append(
                f"![Boxplots выбросов](outliers_boxplot.png)\n\n"
            )

            for col in numeric_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                if not outliers.empty:
                    report_content.append(
                        f"- **{col}:** Найдено {len(outliers)} потенциальных выбросов (значения вне диапазона {lower_bound:.2f} - {upper_bound:.2f}).\n"
                    )
            report_content.append("\n")
        else:
            report_content.append("Числовых колонок для анализа выбросов не найдено.\n\n")

        # --- 4. Анализ категориальных данных ---
        logger.info("Анализ категориальных колонок...")
        report_content.append("## 5. Анализ категориальных признаков (Дисбаланс классов)\n")
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns
        if len(categorical_cols) > 0:
            for col in categorical_cols:
                # Показываем распределение для колонок с разумным кол-вом уникальных значений
                if 1 < df[col].nunique() < 50:
                    report_content.append(f"### Распределение для `{col}` (Топ 10):\n")
                    report_content.append(
                        df[col].value_counts().head(10).to_markdown() + "\n\n"
                    )
        else:
            report_content.append("Категориальных колонок для анализа не найдено.\n\n")

        # --- EDA Расширение (Текст) ---
        report_content.append("## 6. Расширенный EDA (Текст)\n")
        text_cols = [col for col in df.columns if df[col].dtype == 'object']
        if text_cols:
            for col in text_cols:
                # Длины текстов
                lengths = df[col].astype(str).apply(len)
                report_content.append(f"### Статистика длин текстов в `{col}`:\n")
                report_content.append(f"- Средняя длина: {lengths.mean():.2f}\n")
                report_content.append(f"- Максимальная длина: {lengths.max()}\n")
                
                # Топ-20 слов
                all_text = " ".join(df[col].astype(str).tolist()).lower()
                words = [w for w in all_text.split() if len(w) > 2] # Простейшая фильтрация
                if words:
                    word_counts = pd.Series(words).value_counts().head(20)
                    report_content.append(f"### Топ-20 слов в `{col}`:\n")
                    report_content.append(word_counts.to_markdown() + "\n\n")
        else:
            report_content.append("Текстовых колонок для расширенного EDA не найдено.\n\n")

        # --- Сохранение отчета ---
        logger.info(f"Сохранение отчета в '{report_path}'")
        with open(report_path, "w", encoding="utf-8") as f:
            f.writelines(report_content)

        logger.info("Успех! Отчет и графики сгенерированы.")
        return report_path

    except Exception as e:
        logger.error(
            f"Произошла ошибка при анализе '{input_csv}': {e}",
            exc_info=True,
        )
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Обнаружение проблем качества данных в CSV файле."
    )
    parser.add_argument(
        "--input_csv", type=str, required=True, help="Путь к входному CSV файлу."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Директория для сохранения отчета и графиков.",
    )

    args = parser.parse_args()

    saved_path = detect_data_issues(args.input_csv, args.output_dir)

    if not saved_path:
        logger.error("Не удалось провести анализ данных.")
        exit(1)
