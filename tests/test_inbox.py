import json

import pytest

from kb.inbox import Inbox, StageError


@pytest.fixture
def ibox(cfg):
    return Inbox(cfg.inbox_dir, cfg.kb_dir, cfg.db_path,
                 rate_per_user_per_hr=5, max_content_chars=200)


def _stage(ibox, **kw):
    base = dict(type="correction", content="Kickoff moved to May 15.",
                doc_path="schedule.md", user_id="u1", username="alice")
    base.update(kw)
    return ibox.stage(**base)


def test_stage_ok(ibox):
    item = _stage(ibox, chunk_text="Kickoff is April 1 every year, in the main hall.")
    assert item["status"] == "pending"
    assert (ibox.inbox_dir / f"{item['id']}.json").is_file()


def test_validation(ibox):
    with pytest.raises(StageError):
        _stage(ibox, content="")
    with pytest.raises(StageError):
        _stage(ibox, content="x" * 500)
    with pytest.raises(StageError):
        _stage(ibox, doc_path="nope.md")
    with pytest.raises(StageError):
        _stage(ibox, doc_path="../secret")
    with pytest.raises(StageError):
        _stage(ibox, type="vandalism")


def test_note_needs_no_doc(ibox):
    item = ibox.stage(type="note", content="New fact.", doc_path="new topic",
                      user_id="u1")
    assert item["type"] == "note"


def test_rate_limit_and_persistence(cfg):
    box1 = Inbox(cfg.inbox_dir, cfg.kb_dir, cfg.db_path, rate_per_user_per_hr=2,
                 max_content_chars=200)
    _stage(box1)
    _stage(box1)
    with pytest.raises(StageError):
        _stage(box1)
    box2 = Inbox(cfg.inbox_dir, cfg.kb_dir, cfg.db_path, rate_per_user_per_hr=2,
                 max_content_chars=200)
    with pytest.raises(StageError):
        _stage(box2, user_id="u1")
    _stage(box2, user_id="someone-else")


def test_approve_flow(ibox):
    item = _stage(ibox, chunk_text="Kickoff is April 1 every year, in the main hall.")
    approved = ibox.approve(item["id"], "admin#1")
    assert approved["status"] == "approved"
    md = ibox.inbox_dir / "approved" / f"{item['id']}.md"
    assert md.is_file()
    text = md.read_text(encoding="utf-8")
    assert "status: approved" in text and "May 15" in text
    audit = (ibox.inbox_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert "approve" in audit
    assert json.loads((ibox.inbox_dir / f"{item['id']}.json").read_text())["status"] == "approved"
    with pytest.raises(StageError):
        ibox.approve(item["id"], "admin#1")


def test_source_changed_flag(ibox):
    item = _stage(ibox, chunk_text="Kickoff is April 1 every year, in the main hall.")
    (ibox.kb_dir / "schedule.md").write_text("# Schedule\n\nKickoff moved to June.\n",
                                             encoding="utf-8")
    _, source_changed = ibox.review_diff(item)
    assert source_changed is True


def test_reject(ibox):
    item = _stage(ibox)
    rejected = ibox.reject(item["id"], "admin#1", "not enough evidence")
    assert rejected["status"] == "rejected"
    assert ibox.list_items("pending") == []
