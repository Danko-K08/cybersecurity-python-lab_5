"""Автоматизовані перевірки для лабораторної роботи №5 (варіант 11)."""

import pandas as pd
import pytest

from labs.lab05.analysis import analyze_dataset, clean_records, compute_correlation
from labs.lab05.parsing import RAW_COLUMNS, parse_page


def test_parse_page_ignores_outside_elements() -> None:
    html = """
    <html>
      <body>
        <article class="measurement" data-id="OUT-001">
          <time datetime="2026-10-01">2026-10-01</time>
          <span class="group">group-1</span>
          <span class="x">10</span>
          <span class="y">50</span>
        </article>
        <main id="measurements">
          <article class="measurement featured" data-id="V11-001">
            <h2>Plot <span>1</span></h2>
            <time datetime="2026-10-19">Date: 2026-10-19</time>
            <span class="group"> group-1 </span>
            <span class="x"> 12,5 </span>
            <span class="y"> 55,0 </span>
          </article>
        </main>
      </body>
    </html>
    """
    records = parse_page(html, source_file="page_1.html")

    assert len(records) == 1
    assert records[0] == {
        "source_file": "page_1.html",
        "card_index": 1,
        "record_id": "V11-001",
        "observed_at": "2026-10-19",
        "group": "group-1",
        "x": "12,5",
        "y": "55,0",
    }


def test_cleaning_comma_missing_y_and_invalid_y() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "source_file": "page_1.html",
                "card_index": 1,
                "record_id": "V11-001",
                "observed_at": "2026-10-19",
                "group": "group-1",
                "x": "10,5",
                "y": "52,5",
            },
            {
                "source_file": "page_1.html",
                "card_index": 2,
                "record_id": "V11-002",
                "observed_at": "2026-10-20",
                "group": "group-1",
                "x": "11",
                "y": "—",
            },
            {
                "source_file": "page_1.html",
                "card_index": 3,
                "record_id": "V11-003",
                "observed_at": "2026-10-21",
                "group": "group-1",
                "x": "12",
                "y": "abc",
            },
        ],
        columns=RAW_COLUMNS,
    )

    clean_df, rejected_df, quality = clean_records(raw_df)

    assert len(clean_df) == 2
    assert len(rejected_df) == 1
    assert rejected_df.iloc[0]["record_id"] == "V11-003"
    assert rejected_df.iloc[0]["reason"] == "invalid_y"
    assert clean_df.iloc[0]["x"] == pytest.approx(10.5)
    assert clean_df.iloc[0]["y"] == pytest.approx(52.5)
    assert pd.isna(clean_df.iloc[1]["y"])
    assert quality == {
        "raw_count": 3,
        "rejected_count": 1,
        "duplicate_count": 0,
        "clean_count": 2,
        "missing_y_count": 1,
    }


def test_duplicate_record_id_keeps_first_valid() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "source_file": "page_1.html",
                "card_index": 1,
                "record_id": "V11-001",
                "observed_at": "2026-10-19",
                "group": "group-2",
                "x": "5",
                "y": "40",
            },
            {
                "source_file": "page_2.html",
                "card_index": 1,
                "record_id": "V11-001",
                "observed_at": "2026-10-20",
                "group": "group-2",
                "x": "9",
                "y": "90",
            },
        ],
        columns=RAW_COLUMNS,
    )

    clean_df, rejected_df, quality = clean_records(raw_df)

    assert rejected_df.empty
    assert len(clean_df) == 1
    assert clean_df.iloc[0]["source_file"] == "page_1.html"
    assert clean_df.iloc[0]["y"] == pytest.approx(40.0)
    assert quality["duplicate_count"] == 1
    assert quality["clean_count"] == 1


def test_control_example_section_6_2() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "source_file": "page_1.html",
                "card_index": 1,
                "record_id": "C-1",
                "observed_at": "2026-10-01",
                "group": "group-1",
                "x": "1",
                "y": "10",
            },
            {
                "source_file": "page_1.html",
                "card_index": 2,
                "record_id": "C-2",
                "observed_at": "2026-10-02",
                "group": "group-1",
                "x": "2",
                "y": "",
            },
            {
                "source_file": "page_1.html",
                "card_index": 3,
                "record_id": "C-3",
                "observed_at": "2026-10-03",
                "group": "group-1",
                "x": "3",
                "y": "30",
            },
        ],
        columns=RAW_COLUMNS,
    )

    result = analyze_dataset(raw_df, variant=11, threshold=30)
    row = result.group_summary_df.iloc[0]

    assert row["rows"] == 3
    assert row["known_y"] == 2
    assert row["missing_y"] == 1
    assert row["mean_y"] == pytest.approx(20.0)
    assert row["median_y"] == pytest.approx(20.0)
    assert row["above_count"] == 1

    assert result.summary["numpy_summary"]["mean_y"] == pytest.approx(20.0)
    assert result.summary["numpy_summary"]["std_y"] == pytest.approx(10.0)
    assert result.summary["correlation"]["overall"] == {
        "pairs": 2,
        "r": None,
        "status": "insufficient_data",
    }


def test_negative_linear_correlation() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [3.0, 2.0, 1.0]})
    corr = compute_correlation(df)

    assert corr["pairs"] == 3
    assert corr["status"] == "ok"
    assert corr["r"] == pytest.approx(-1.0)