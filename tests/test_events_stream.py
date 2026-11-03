"""Tests for the WebSocket evidence-chain event stream."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_websocket_streams_evidence_events(client, sample_image: Path):
    """The agent must publish structured events over the WebSocket channel.

    Regression test: the stream used to crash immediately because it called
    the non-existent ``AgentEvent.to_dict()`` instead of the Pydantic v2
    ``model_dump()``.
    """
    with sample_image.open("rb") as fh:
        upload = client.post(
            "/upload", files={"file": (sample_image.name, fh, "image/jpeg")}
        ).json()
    job_id = upload["job_id"]

    with client.websocket_connect(f"/analysis/{job_id}/events") as websocket:
        events = []
        deadline = time.time() + 120
        while time.time() < deadline:
            message = websocket.receive_json()
            if message.get("type") == "ping":
                # Keep-alive frames must not terminate the collection: the
                # agent may legitimately stay silent for a while while a
                # heavy operator runs.
                continue
            events.append(message)
            if message.get("type") == "report_ready":
                break

    assert events, "no events received over the WebSocket"
    assert events[0]["type"] == "job_created"
    assert events[0]["seq"] == 1
    assert "message" in events[0]

    types = {event["type"] for event in events}
    assert "media_identified" in types
    assert "plan_created" in types
    assert "tool_started" in types
    assert "tool_finished" in types
    assert "score_fused" in types
    assert "report_ready" in types

    # Sequence numbers must be strictly increasing.
    seqs = [event["seq"] for event in events]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)


def test_websocket_replays_history_for_late_subscriber(client, sample_image: Path):
    """A client connecting after the job finished still receives the events."""
    with sample_image.open("rb") as fh:
        upload = client.post(
            "/upload", files={"file": (sample_image.name, fh, "image/jpeg")}
        ).json()
    job_id = upload["job_id"]

    for _ in range(120):
        time.sleep(0.4)
        if client.get(f"/analysis/{job_id}").status_code == 200:
            break

    with client.websocket_connect(f"/analysis/{job_id}/events") as websocket:
        # A late subscriber receives the replayed history; skip keep-alive
        # frames until the first real event arrives.
        deadline = time.time() + 30
        message = {}
        while time.time() < deadline:
            message = websocket.receive_json()
            if message.get("type") != "ping":
                break

    assert message, "no event received over the WebSocket"
    assert message["type"] != "ping"
    assert message["seq"] == 1
    assert message["type"] == "job_created"
