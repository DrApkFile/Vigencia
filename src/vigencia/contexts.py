from collections.abc import Sequence
from typing import Final

from vigencia.timeqa import Page, Paragraph

PARAGRAPH_SEPARATOR: Final = "\n\n"


def page_title(page: Page) -> str:
    """The page's name as the model sees it: benchmark pages are /wiki/ links, pages added on the site are /added/."""
    return page.link.removeprefix("/wiki/").removeprefix("/added/").replace("_", " ")


def paragraph_block(paragraph: Paragraph, title: str) -> str:
    return f"[{title}] {paragraph.text.strip()}"


def paragraphs_context(paragraphs: Sequence[Paragraph], titles: dict[str, str]) -> str:
    return PARAGRAPH_SEPARATOR.join(paragraph_block(p, titles[p.page_link]) for p in paragraphs)


def whole_page_context(page: Page) -> str:
    title = page_title(page)
    return f"[{title}]\n" + PARAGRAPH_SEPARATOR.join(p.text.strip() for p in page.paragraphs if p.text.strip())


def numbered_page_part(paragraphs: Sequence[tuple[int, Paragraph]]) -> str:
    return PARAGRAPH_SEPARATOR.join(f"({number}) {paragraph.text.strip()}" for number, paragraph in paragraphs)


def page_parts(page: Page, max_chars: int) -> list[list[tuple[int, Paragraph]]]:
    """Split a page into consecutive runs of whole paragraphs, numbered from 1 across the page."""
    parts: list[list[tuple[int, Paragraph]]] = []
    current: list[tuple[int, Paragraph]] = []
    size = 0
    for number, paragraph in enumerate(page.paragraphs, start=1):
        length = len(paragraph.text)
        if not paragraph.text.strip():
            continue
        if current and size + length > max_chars:
            parts.append(current)
            current, size = [], 0
        current.append((number, paragraph))
        size += length
    if current:
        parts.append(current)
    return parts
