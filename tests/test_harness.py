import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from kb.inbox import Inbox
from llm.harness import Harness


def final(content):
    return NS(content=content, tool_calls=None)


def call(name, args, call_id="c1"):
    return NS(
        content=None,
        tool_calls=[NS(id=call_id, function=NS(name=name, arguments=json.dumps(args)))],
    )


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.kwargs_log = []

    async def create(self, **kwargs):
        self.kwargs_log.append(kwargs)
        if not self.script:
            raise AssertionError("fake client script exhausted")
        return NS(choices=[NS(message=self.script.pop(0))])


class FakeClient:
    def __init__(self, script):
        self.chat = NS(completions=FakeCompletions(script))


@pytest.fixture
def harness(cfg, retriever):
    ibox = Inbox(cfg.inbox_dir, cfg.kb_dir, cfg.db_path,
                 rate_per_user_per_hr=5, max_content_chars=2000)
    h = Harness(cfg, retriever, ibox)
    return h


def run(h, script, cfg=None, **kw):
    h.client = FakeClient(script)
    base = dict(user_id="u1", username="alice", channel_id="ch1", message_id="m1")
    base.update(kw)
    return asyncio.run(h.ask("test question", **base))


def test_tool_loop_stages_correction(harness):
    result = run(harness, [
        call("submit_correction", {
            "doc_path": "schedule.md",
            "proposed_text": "Kickoff moved to May 15.",
            "reason": "user corrected it",
        }),
        final("Noted — staged for review."),
    ])
    assert result["reply"] == "Noted — staged for review."
    assert len(result["staged"]) == 1
    assert result["staged"][0]["status"] == "pending"
    assert harness.inbox.list_items("pending")


def test_search_tool_dedups_context(harness):
    result = run(harness, [
        call("search_kb", {"query": "kickoff"}),
        final("searched"),
    ])
    assert result["reply"] == "searched"
    second_call_msgs = harness.client.chat.completions.kwargs_log[1]["messages"]
    assert "tool" in [m.get("role") for m in second_call_msgs]


def test_step_limit_forces_final(harness):
    result = run(harness, [
        call("search_kb", {"query": "a"}, "c1"),
        call("search_kb", {"query": "b"}, "c2"),
        call("search_kb", {"query": "c"}, "c3"),
        final("giving up gracefully"),
    ])
    assert result["reply"] == "giving up gracefully"
    assert any("tool-step limit" in w for w in result["warnings"])


def test_staged_cap(cfg, retriever):
    tight_cfg = replace(cfg, max_staged_per_turn=1)
    ibox = Inbox(cfg.inbox_dir, cfg.kb_dir, cfg.db_path)
    h = Harness(tight_cfg, retriever, ibox)
    h.client = FakeClient([
        call("submit_correction", {"doc_path": "schedule.md", "proposed_text": "one"}, "c1"),
        call("submit_correction", {"doc_path": "schedule.md", "proposed_text": "two"}, "c2"),
        final("done"),
    ])
    result = asyncio.run(h.ask("q", user_id="u1"))
    assert len(result["staged"]) == 1


def test_timeout_handled(harness, monkeypatch):
    async def boom(messages, tools=None):
        raise asyncio.TimeoutError
    monkeypatch.setattr(harness, "_call_once", boom)
    result = asyncio.run(harness.ask("q", user_id="u1"))
    assert "timed out" in result["reply"]


def test_unreachable_handled(harness, monkeypatch):
    async def boom(messages, tools=None):
        raise OSError("connection refused")
    monkeypatch.setattr(harness, "_call_once", boom)
    result = asyncio.run(harness.ask("q", user_id="u1"))
    assert "unreachable" in result["reply"]


def test_unfired_tool_call_heuristic(harness):
    result = run(harness, [
        final("submit_correction(doc_path='schedule.md', proposed_text='Kickoff in May')"),
    ])
    assert any("may have failed" in w for w in result["warnings"])


def test_history_passed_through(harness):
    hist = [{"role": "user", "content": "earlier turn"},
            {"role": "assistant", "content": "earlier reply"}]
    run(harness, [final("ok")], history=hist)
    msgs = harness.client.chat.completions.kwargs_log[0]["messages"]
    assert any("earlier turn" in (m.get("content") or "") for m in msgs)
