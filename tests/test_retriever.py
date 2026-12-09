from kb.retriever import FTS5Retriever, split_markdown


def test_reindex_and_search(retriever):
    assert retriever.count() >= 3
    hits = retriever.search("kickoff")
    assert hits and hits[0].doc_path == "schedule.md"
    assert "April 1" in hits[0].text


def test_search_no_match_and_empty(retriever):
    assert retriever.search("") == []
    assert retriever.search("zzzqqqxy") == []


def test_dedup_identical_chunks(retriever, cfg):
    (cfg.kb_dir / "dupe.md").write_text(
        "# People\n\nAlice maintains the demo server and rotates the tokens.\n",
        encoding="utf-8",
    )
    retriever.reindex()
    hits = retriever.search("Alice demo server tokens", top_k=5)
    shas = {h.sha1 for h in hits}
    assert len(shas) == len(hits)


def test_split_long_section(tmp_path):
    body = "x" * 2000
    pieces = split_markdown(f"# Big\n\n{body}\n")
    assert len(pieces) > 1
    assert all(len(p) <= 800 for _, p in pieces)
