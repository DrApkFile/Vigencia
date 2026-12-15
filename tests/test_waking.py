import asyncio

import pytest
from fastapi.testclient import TestClient

from app import server
from app.server import STATE, app


@pytest.fixture
def cold_site(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(STATE, "graph", None)
    monkeypatch.setattr(STATE, "load_error", None)
    return TestClient(app)  # no context manager, so the graph is never loaded


def test_a_visit_before_the_graph_loads_gets_the_waking_page(cold_site: TestClient) -> None:
    page = cold_site.get("/")
    assert page.status_code == 200
    assert "Vigencia is starting" in page.text
    assert page.headers["cache-control"] == "no-store"


def test_status_says_not_ready_until_the_graph_loads(cold_site: TestClient) -> None:
    status = cold_site.get("/api/status")
    assert status.status_code == 503
    assert status.json() == {"ready": False, "load_error": None}


def test_a_failed_load_is_reported_by_status(cold_site: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(STATE, "load_error", "TimeoutError: HydraDB did not open 127.0.0.1:7687 within 120 seconds")
    assert cold_site.get("/api/status").json()["load_error"].startswith("TimeoutError")


def test_waiting_for_the_graph_port_gives_up_with_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "BOLT_URL", "bolt://127.0.0.1:9")  # nothing listens on the discard port
    with pytest.raises(TimeoutError, match=r"did not open 127\.0\.0\.1:9"):
        asyncio.run(server.wait_for_graph_port(seconds=0.6))
