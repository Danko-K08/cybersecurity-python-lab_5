"""Точка входу для лабораторної роботи №5 (варіант 11)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from labs.lab05.analysis import AnalysisError, AnalysisResult, analyze_dataset
from labs.lab05.parsing import RAW_COLUMNS, PageStructureError, parse_page
from shared.student import VARIANT_NUMBER

EXPECTED_VARIANT = 11
THRESHOLD_T = 50
INPUT_FILENAMES = ("page_1.html", "page_2.html")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Варіант 11 (Сільське господарство): парсинг HTML, очищення даних "
            "та статистичний аналіз урожайності ділянок."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Каталог із файлами page_1.html та page_2.html.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Новий або порожній каталог для збереження результатів.",
    )
    return parser


def validate_output_dir(output_dir: Path) -> None:
    """Перевіряє, що цільовий каталог не існує або порожній."""
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise ValueError(
            f"Шлях результатів '{output_dir}' не є каталогом."
        )
    if any(output_dir.iterdir()):
        raise ValueError(
            f"Каталог результатів '{output_dir}' не порожній. "
            "Вкажіть новий або порожній каталог, щоб не перезаписати попередні файли."
        )


def load_raw_records(input_dir: Path) -> list[dict[str, str | int]]:
    """Читає page_1.html та page_2.html у UTF-8 і розбирає їх."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Каталог вхідних даних '{input_dir}' не знайдено.")

    records: list[dict[str, str | int]] = []
    for filename in INPUT_FILENAMES:
        file_path = input_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Відсутній обов'язковий файл '{file_path}'.")
        try:
            html_text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Файл '{file_path}' має некоректне кодування UTF-8."
            ) from exc
        except OSError as exc:
            raise OSError(f"Не вдалося прочитати файл '{file_path}': {exc}") from exc

        records.extend(parse_page(html_text, source_file=filename))

    return records


def write_outputs(output_dir: Path, result: AnalysisResult) -> None:
    """Записує чотири вихідні файли у UTF-8 без індексу pandas."""
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_path = output_dir / "clean.csv"
    rejected_path = output_dir / "rejected.csv"
    group_summary_path = output_dir / "group_summary.csv"
    summary_path = output_dir / "summary.json"

    result.clean_df.to_csv(
        clean_path, index=False, encoding="utf-8", date_format="%Y-%m-%d"
    )
    result.rejected_df.to_csv(rejected_path, index=False, encoding="utf-8")
    result.group_summary_df.to_csv(group_summary_path, index=False, encoding="utf-8")

    summary_json = json.dumps(
        result.summary, indent=2, ensure_ascii=False, allow_nan=False
    )
    summary_path.write_text(summary_json + "\n", encoding="utf-8")


def run_pipeline(input_dir: Path, output_dir: Path) -> int:
    """Послідовно читає, перевіряє, аналізує та зберігає результати."""
    if VARIANT_NUMBER != EXPECTED_VARIANT:
        print(
            f"Помилка конфігурації: очікується варіант {EXPECTED_VARIANT}, "
            f"але в shared/student.py задано {VARIANT_NUMBER}.",
            file=sys.stderr,
        )
        return 1

    try:
        validate_output_dir(output_dir)
        records = load_raw_records(input_dir)
        raw_df = pd.DataFrame(records, columns=RAW_COLUMNS)
        result = analyze_dataset(
            raw_df, variant=VARIANT_NUMBER, threshold=THRESHOLD_T
        )
    except (FileNotFoundError, ValueError, PageStructureError, AnalysisError, OSError) as exc:
        print(f"Помилка виконання: {exc}", file=sys.stderr)
        return 1

    try:
        write_outputs(output_dir, result)
    except (OSError, ValueError) as exc:
        print(
            f"Помилка запису в '{output_dir}': {exc}. Результат неповний.",
            file=sys.stderr,
        )
        return 1

    print(f"Готово. Усі 4 вихідні файли збережено у '{output_dir}'.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_pipeline(args.input_dir, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())