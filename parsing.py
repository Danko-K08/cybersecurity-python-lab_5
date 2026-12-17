"""Парсинг HTML-сторінок зі спостереженнями у первинні записи."""

from bs4 import BeautifulSoup

RAW_COLUMNS = [
    "source_file",
    "card_index",
    "record_id",
    "observed_at",
    "group",
    "x",
    "y",
]


class PageStructureError(ValueError):
    """Помилка структури HTML-сторінки (відсутній контейнер або картки)."""


def _extract_text(card: object, selector: str) -> str:
    element = card.select_one(selector)
    if element is None:
        return ""
    return element.get_text(" ", strip=True)


def parse_page(html: str, source_file: str) -> list[dict[str, str | int]]:
    """Розбирає текст HTML і повертає список первинних записів без аналізу чисел."""
    soup = BeautifulSoup(html, "html.parser")
    container = soup.select_one("main#measurements")
    if container is None:
        raise PageStructureError(
            f"У файлі '{source_file}' відсутній контейнер main#measurements."
        )

    cards = container.select("article.measurement")
    if not cards:
        raise PageStructureError(
            f"У файлі '{source_file}' не знайдено жодної картки article.measurement "
            "усередині main#measurements."
        )

    records: list[dict[str, str | int]] = []
    for index, card in enumerate(cards, start=1):
        raw_id = card.get("data-id")
        record_id = raw_id.strip() if isinstance(raw_id, str) else ""

        time_el = card.select_one("time")
        raw_datetime = time_el.get("datetime") if time_el is not None else None
        observed_at = raw_datetime.strip() if isinstance(raw_datetime, str) else ""

        records.append(
            {
                "source_file": source_file,
                "card_index": index,
                "record_id": record_id,
                "observed_at": observed_at,
                "group": _extract_text(card, ".group"),
                "x": _extract_text(card, ".x"),
                "y": _extract_text(card, ".y"),
            }
        )

    return records