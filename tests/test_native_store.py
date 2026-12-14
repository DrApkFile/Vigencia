"""SelfGraph's own valid time: spells stored as relation versions, ended without a successor, read by window."""

import asyncio
import socket
import time

import pytest

from vigencia.graph import PageTimeline, name_key
from vigencia.native_store import facts_true_in_window, page_spells, read_window, store_timelines_native
from vigencia.question_parse import TimeWindow
from vigencia.store import open_graph, page_entity_id
from vigencia.timeline import DatedFact, ReadPolicy
from vigencia.timeparse import MonthSpan, month_index

POLICY = ReadPolicy()


def _dated(fact_id: str, value: str, start: int | None, end: int | None, ongoing: bool = False) -> DatedFact:
    return DatedFact(fact_id, "Ada", "sports_team", value, start, end, ongoing, "/wiki/Ada#p0", f"Ada and {value} .")


def _timeline(*facts: DatedFact) -> PageTimeline:
    return PageTimeline("/wiki/Ada", "Ada", {name_key("Ada")}, list(facts))


def test_overlapping_facts_of_one_value_merge_and_separate_spells_stay_apart() -> None:
    _, groups = page_spells(
        _timeline(
            _dated("f1", "Barnsley", month_index(2005, 1), month_index(2008, 12)),
            _dated("f2", "Barnsley", month_index(2007, 6), month_index(2011, 12)),
            _dated("f3", "Barnsley", month_index(2014, 1), month_index(2015, 12)),
        ),
        POLICY,
    )
    assert [[(s.span.first, s.span.last, len(s.facts)) for s in g] for g in groups] == [
        [(month_index(2005, 1), month_index(2011, 12), 2), (month_index(2014, 1), month_index(2015, 12), 1)]
    ]


def test_undated_fact_is_left_out_of_valid_time() -> None:
    _, groups = page_spells(_timeline(_dated("f1", "Barnsley", None, None)), POLICY)
    assert groups == []


def _hydradb_up() -> bool:
    try:
        socket.create_connection(("127.0.0.1", 7687), timeout=1).close()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _hydradb_up(), reason="needs HydraDB on 127.0.0.1:7687")
def test_selfgraph_range_read_respects_an_end_with_no_successor_and_a_later_return() -> None:
    timeline = _timeline(
        _dated("f1", "Barnsley", month_index(2005, 1), month_index(2008, 12)),
        _dated("f2", "Leeds", month_index(2009, 1), None, ongoing=True),
        _dated("f3", "Barnsley", month_index(2014, 1), month_index(2015, 12)),
    )

    async def run() -> dict[int, list[str]]:
        async with open_graph(f"test-native-{time.time_ns()}") as graph:
            await store_timelines_native(graph, [timeline], POLICY)
            entity = page_entity_id(timeline.link)
            seen: dict[int, list[str]] = {}
            for year in (2006, 2010, 2014):
                window = TimeWindow("in", MonthSpan(month_index(year, 6), month_index(year, 6)))
                facts = await facts_true_in_window(graph, entity, "sports_team", window)
                seen[year] = sorted(f.value for f in facts)
            chosen = await read_window(
                graph,
                entity,
                "sports_team",
                TimeWindow("in", MonthSpan(month_index(2010, 6), month_index(2010, 6))),
                POLICY,
            )
            seen[0] = [chosen[0].fact.value]
            await graph.drop_namespace()
            return seen

    seen = asyncio.run(run())
    assert seen == {2006: ["Barnsley"], 2010: ["Leeds"], 2014: ["Barnsley", "Leeds"], 0: ["Leeds"]}
