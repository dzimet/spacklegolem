import pytest

from kb.paths import KBPathError, resolve_kb_path


def test_legal_path(kb):
    p = resolve_kb_path(kb, "schedule.md")
    assert p.is_file()
    p2 = resolve_kb_path(kb, "./people.md")
    assert p2.name == "people.md"


def test_dotdot_escape(kb):
    with pytest.raises(KBPathError):
        resolve_kb_path(kb, "../etc/passwd")
    with pytest.raises(KBPathError):
        resolve_kb_path(kb, "a/../../etc/passwd")


def test_absolute_escape(kb):
    with pytest.raises(KBPathError):
        resolve_kb_path(kb, "/etc/passwd")


def test_empty(kb):
    with pytest.raises(KBPathError):
        resolve_kb_path(kb, "   ")


def test_symlink_escape(tmp_path, kb):
    secret = tmp_path / "secret.txt"
    secret.write_text("leak", encoding="utf-8")
    link = kb / "innocent.md"
    link.symlink_to(secret)
    with pytest.raises(KBPathError):
        resolve_kb_path(kb, "innocent.md")
