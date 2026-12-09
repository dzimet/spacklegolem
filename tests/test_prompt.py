from dataclasses import replace

from kb.retriever import Chunk
from llm.prompt import SYSTEM, assemble, estimate_tokens


def test_fences_and_provenance(cfg, retriever):
    chunks = retriever.search("kickoff", top_k=4)
    msgs, used = assemble(cfg, [], chunks, "when is kickoff?")
    joined = "\n".join(m["content"] for m in msgs if m["content"])
    assert "<<FENCE" in joined and "<<END_FENCE" in joined
    assert "schedule.md" in joined
    assert msgs[0]["content"] == SYSTEM


def test_chunk_drop_priority(cfg):
    big = [Chunk(f"d{i}.md", "h", "y" * 1500, f"sha{i}") for i in range(4)]
    small_budget = replace(cfg, context_tokens=1600)
    msgs, used = assemble(small_budget, [], big, "q")
    assert len(used) <= 2
    roomy = replace(cfg, context_tokens=4096)
    _, used_full = assemble(roomy, [], big, "q")
    assert len(used_full) == 4


def test_history_keeps_last_four(cfg):
    hist = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "m" * 500}
        for i in range(12)
    ]
    tight = replace(cfg, context_tokens=1500)
    msgs, _ = assemble(tight, hist, [], "final question")
    chat_turns = [m for m in msgs if m["role"] in ("user", "assistant")]
    assert len(chat_turns) >= 4
    last_content = hist[-1]["content"]
    assert any(last_content in (m["content"] or "") for m in chat_turns)


def test_estimate_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 100) < estimate_tokens("a" * 1000)
