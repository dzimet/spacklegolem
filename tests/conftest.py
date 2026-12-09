import os
import tempfile
from pathlib import Path

import pytest

from config import Config
from kb.retriever import FTS5Retriever

_TMP = Path(tempfile.mkdtemp(prefix="kbtest-env-"))
os.environ.update({
    "KB_DIR": str(_TMP / "kb"),
    "INBOX_DIR": str(_TMP / "inbox"),
    "DB_PATH": str(_TMP / "db.sqlite"),
    "ALLOWED_USER_IDS": "",
    "ALLOWED_GUILD_IDS": "",
    "LLAMA_BASE_URL": "http://127.0.0.1:9/v1",
})


def make_kb(root: Path) -> Path:
    kb = root / "kb"
    kb.mkdir(parents=True, exist_ok=True)
    (kb / "schedule.md").write_text(
        "# Schedule\n\nKickoff is April 1 every year, in the main hall.\n\n"
        "## Budget\n\nThe project budget is 100 units, approved annually.\n",
        encoding="utf-8",
    )
    (kb / "people.md").write_text(
        "# People\n\nAlice maintains the demo server and rotates the tokens.\n",
        encoding="utf-8",
    )
    return kb


@pytest.fixture
def kb(tmp_path):
    return make_kb(tmp_path)


@pytest.fixture
def cfg(tmp_path, kb):
    return Config(
        llama_base_url="http://127.0.0.1:9/v1",
        llama_model="fake",
        llama_api_key="",
        kb_dir=kb,
        inbox_dir=tmp_path / "inbox",
        db_path=tmp_path / "idx.sqlite",
        allowed_user_ids=frozenset(),
        allowed_guild_ids=frozenset(),
        allowed_channel_ids=frozenset(),
        admin_role_id=None,
        context_tokens=4096,
        output_reserve_tokens=512,
        llama_timeout_s=1.0,
        max_concurrent_llm=1,
        max_queue_depth=3,
        max_tool_steps=3,
        history_max_turns=10,
        history_idle_min=30,
        rate_per_user_per_hr=5,
        max_staged_per_turn=2,
        max_content_chars=2000,
        embed_base_url="http://127.0.0.1:8081/v1",
    )


@pytest.fixture
def retriever(cfg):
    r = FTS5Retriever(cfg.kb_dir, cfg.db_path)
    r.reindex()
    return r
