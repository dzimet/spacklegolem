import asyncio
import re
from dataclasses import replace
from pathlib import Path

import pytest

import bot as botmod

SRC = (Path(__file__).parents[1] / "bot.py").read_text(encoding="utf-8")


class Recorder:
    def __init__(self):
        self.calls = []

    async def send(self, content, **kw):
        self.calls.append((content, kw))


def test_no_channel_send_outside_safe_send():
    assert re.search(r"\bchannel\.send\(", SRC) is None


def test_no_file_io_in_bot():
    assert "read_text" not in SRC
    assert "open(" not in SRC


def test_direct_send_message_lines_are_static():
    lines = [ln.strip() for ln in SRC.splitlines() if ".send_message(" in ln]
    allowed = {
        'await interaction.response.send_message("This bot is private.", ephemeral=True)',
        'await interaction.response.send_message("Something went wrong.", ephemeral=True)',
        'await interaction.response.send_message("Admin only.", ephemeral=True)',
        'await interaction.response.send_message(f"Pong! {latency_ms}ms")',
    }
    assert set(lines) == allowed


def test_sanitize_strips_mentions():
    out = botmod.sanitize("ping @everyone and @here")
    assert "@everyone" not in out and "@here" not in out


def test_safe_send_chunks_at_1900():
    r = Recorder()
    asyncio.run(botmod.safe_send(r, "x" * 5000))
    assert len(r.calls) == 3
    assert all(len(c) <= 1900 for c, _ in r.calls)


def test_safe_send_blocks_mentions():
    r = Recorder()
    asyncio.run(botmod.safe_send(r, "@everyone lol"))
    content, kw = r.calls[0]
    assert "@everyone" not in content
    assert kw["allowed_mentions"].everyone is False and kw["allowed_mentions"].roles is False


def test_allowed_gate_logic(monkeypatch):
    base = botmod.cfg
    monkeypatch.setattr(botmod, "cfg", replace(base, allowed_user_ids=frozenset({1}),
                                               allowed_guild_ids=frozenset()))
    assert botmod._allowed(1, None) is True
    assert botmod._allowed(2, None) is False
    guild = type("G", (), {"id": 9})()
    assert botmod._allowed(2, guild) is False

    monkeypatch.setattr(botmod, "cfg", replace(base, allowed_user_ids=frozenset({1}),
                                               allowed_guild_ids=frozenset({9})))
    assert botmod._allowed(2, guild) is True
    assert botmod._allowed(2, type("G", (), {"id": 8})()) is False


def test_history_ttl(monkeypatch):
    monkeypatch.setattr(botmod, "cfg", replace(botmod.cfg, history_idle_min=30))
    botmod._history.clear()
    botmod.history_append("chX", "hi", "hello")
    assert len(botmod.history_get("chX")) == 2
    botmod._history["chX"]["last"] -= 3600 * 31
    assert botmod.history_get("chX") == []
