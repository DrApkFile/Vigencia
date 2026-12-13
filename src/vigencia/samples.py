import random

from vigencia.config import SEED
from vigencia.timeqa import Question

DEV_GO_NO_GO_SIZE = 300


def whole_page_sample(questions: list[Question], minimum: int, seed: int = SEED) -> list[Question]:
    """Pick pages in seeded order and keep every question on each picked page until at least `minimum` are kept.

    Whole pages keep the extraction cost tied to the questions it serves.
    """
    links = sorted({question.page_link for question in questions})
    random.Random(seed).shuffle(links)
    by_page: dict[str, list[Question]] = {}
    for question in questions:
        by_page.setdefault(question.page_link, []).append(question)
    chosen: list[Question] = []
    for link in links:
        if len(chosen) >= minimum:
            break
        chosen.extend(by_page[link])
    return chosen
