# skills/data_quality/scripts/compare_datasets.py
import argparse
import os
import sys

# Добавляем корень проекта в sys.path для корректных импортов
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.append(project_root)

import pandas as pd
from typing import Optional
import numpy as np
from utils.logger import get_logger

# Получаем инстанс логгера
logger = get_logger(__name__)


def get_metrics(df: pd.DataFrame, name: str) -> dict:
    """Вычисляет словарь метрик качества для датафрейма."""
    metrics = {
        "Датасет": name,
        "Кол-во строк": len(df),
        "Пропущенные значения": df.isnull().sum().sum(),
        "Дубликаты": df.duplicated().sum(),
    }
    return metrics


def compare_data(before_csv: str, after_csv: str, output_report: str) -> Optional[str]:
    """
    Сравнивает два датасета (до и после очистки) и генерирует
    отчет в формате Markdown на русском языке.
    """
    try:
        logger.info(f"Чтение исходного датасета из '{before_csv}'...")
        df_before = pd.read_csv(before_csv)

        logger.info(f"Чтение очищенного датасета из '{after_csv}'...")
        df_after = pd.read_csv(after_csv)

        # --- Расчет метрик ---
        metrics_before = get_metrics(df_before, "До очистки")
        metrics_after = get_metrics(df_after, "После очистки")

        comparison_df = pd.DataFrame([metrics_before, metrics_after])

        report_content = [
            "# Сравнительный отчет: До и После очистки данных\n\n",
            "## 1. Общие метрики\n\n",
            comparison_df.to_markdown(index=False) + "\n\n",
        ]

        # --- Сравнение числовых характеристик ---
        report_content.append("## 2. Статистика числовых признаков\n")

        numeric_cols_before = set(df_before.select_dtypes(include=np.number).columns)
        numeric_cols_after = set(df_after.select_dtypes(include=np.number).columns)

        common_numeric_cols = sorted(
            list(numeric_cols_before.intersection(numeric_cols_after))
        )
        dropped_numeric_cols = sorted(list(numeric_cols_before - numeric_cols_after))

        if common_numeric_cols:
            stats_before = (
                df_before[common_numeric_cols]
                .describe()
                .loc[["mean", "std", "min", "max"]]
            )
            stats_after = (
                df_after[common_numeric_cols]
                .describe()
                .loc[["mean", "std", "min", "max"]]
            )

            for col in common_numeric_cols:
                report_content.append(f"### Признак `{col}`\n")
                col_stats = pd.concat([stats_before[[col]], stats_after[[col]]], axis=1)
                col_stats.columns = ["До", "После"]
                report_content.append(col_stats.to_markdown() + "\n\n")
        else:
            report_content.append("Числовых колонок для сравнения не найдено.\n")

        if dropped_numeric_cols:
            report_content.append("### Удаленные числовые колонки\n")
            report_content.append(
                "Следующие числовые колонки присутствовали в исходном датасете, но отсутствуют в очищенном:\n"
            )
            for col in dropped_numeric_cols:
                report_content.append(f"- `{col}`\n")
            report_content.append("\n")

        # --- Сохранение отчета ---
        os.makedirs(os.path.dirname(output_report), exist_ok=True)
        logger.info(f"Сохранение сравнительного отчета в '{output_report}'")
        with open(output_report, "w", encoding="utf-8") as f:
            f.writelines(report_content)

        logger.info("Успех! Сравнительный отчет сгенерирован.")
        return output_report

    except Exception as e:
        logger.error(
            f"Произошла ошибка при сравнении датасетов: {e}",
            exc_info=True,
        )
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сравнение двух CSV файлов (до/после очистки) и генерация отчета."
    )
    parser.add_argument(
        "--before_csv",
        type=str,
        required=True,
        help="Путь к исходному CSV файлу.",
    )
    parser.add_argument(
        "--after_csv",
        type=str,
        required=True,
        help="Путь к очищенному CSV файлу.",
    )
    parser.add_argument(
        "--output_report",
        type=str,
        required=True,
        help="Путь для сохранения markdown отчета.",
    )

    args = parser.parse_args()

    saved_path = compare_data(args.before_csv, args.after_csv, args.output_report)

    if not saved_path:
        logger.error("Не удалось сгенерировать сравнительный отчет.")
        exit(1)
