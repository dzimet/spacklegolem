import difflib
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .paths import KBPathError, resolve_kb_path

VALID_TYPES = {"correction", "note"}


class StageError(Exception):
    pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Inbox:
    def __init__(
        self,
        inbox_dir: Path,
        kb_dir: Path,
        db_path: Path,
        *,
        rate_per_user_per_hr: int = 5,
        max_content_chars: int = 2000,
    ):
        self.inbox_dir = Path(inbox_dir)
        self.kb_dir = Path(kb_dir)
        self.db_path = Path(db_path)
        self.rate_per_user_per_hr = rate_per_user_per_hr
        self.max_content_chars = max_content_chars
        (self.inbox_dir / "approved").mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        conn.execute("CREATE TABLE IF NOT EXISTS rate(user_id TEXT, ts REAL)")
        conn.commit()
        conn.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _audit(self, event: str, actor: str, target_id: str, reason: str = "") -> None:
        line = {"event": event, "actor": actor, "target_id": target_id,
                "ts": _now_iso(), "reason": reason}
        with (self.inbox_dir / "audit.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    def _check_rate(self, user_id: str) -> None:
        conn = self._connect()
        try:
            n = conn.execute(
                "SELECT COUNT(*) FROM rate WHERE user_id=? AND ts>?",
                (str(user_id), time.time() - 3600),
            ).fetchone()[0]
            if n >= self.rate_per_user_per_hr:
                raise StageError(
                    f"user rate limit reached ({self.rate_per_user_per_hr}/hour)"
                )
            conn.execute("INSERT INTO rate(user_id, ts) VALUES(?,?)", (str(user_id), time.time()))
            conn.commit()
        finally:
            conn.close()

    def stage(
        self,
        *,
        type: str,
        content: str,
        user_id: str,
        username: str = "",
        channel_id: str = "",
        message_id: str = "",
        doc_path: str | None = None,
        chunk_text: str | None = None,
        chunk_sha1: str | None = None,
        reason: str = "",
    ) -> dict:
        if type not in VALID_TYPES:
            raise StageError(f"invalid type {type!r}")
        content = (content or "").strip()
        if not content:
            raise StageError("content is empty")
        if len(content) > self.max_content_chars:
            raise StageError(f"content exceeds {self.max_content_chars} chars")
        if type == "correction":
            try:
                resolved = resolve_kb_path(self.kb_dir, doc_path or "")
            except KBPathError as e:
                raise StageError(str(e))
            if not resolved.is_file():
                raise StageError(f"target doc not found: {doc_path!r}")
        self._check_rate(user_id)

        item_id = None
        for _ in range(5):
            cand = uuid.uuid4().hex[:8]
            if not (self.inbox_dir / f"{cand}.json").exists():
                item_id = cand
                break
        if item_id is None:
            raise StageError("could not allocate unique id")

        item = {
            "id": item_id,
            "type": type,
            "doc_path": doc_path if type == "correction" else None,
            "topic": doc_path if type == "note" else None,
            "content": content[: self.max_content_chars],
            "reason": reason,
            "status": "pending",
            "chunk_sha1": chunk_sha1,
            "chunk_text": (chunk_text or "")[: self.max_content_chars] or None,
            "provenance": {
                "user_id": str(user_id),
                "username": username,
                "channel_id": channel_id,
                "message_id": message_id,
                "ts": _now_iso(),
            },
        }
        (self.inbox_dir / f"{item_id}.json").write_text(
            json.dumps(item, indent=2), encoding="utf-8"
        )
        return item

    def get(self, item_id: str) -> dict | None:
        path = self.inbox_dir / f"{item_id}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list_items(self, status: str | None = None) -> list[dict]:
        items = []
        for path in sorted(self.inbox_dir.glob("*.json")):
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if status is None or item.get("status") == status:
                items.append(item)
        items.sort(key=lambda i: i.get("provenance", {}).get("ts", ""))
        return items

    def review_diff(self, item: dict) -> tuple[str, bool]:
        stored = item.get("chunk_text") or ""
        current = ""
        source_changed = False
        if item.get("doc_path"):
            try:
                resolved = resolve_kb_path(self.kb_dir, item["doc_path"])
                if resolved.is_file():
                    current = resolved.read_text(encoding="utf-8", errors="replace")
            except KBPathError:
                current = ""
            if stored and stored not in current:
                source_changed = True
        diff = "\n".join(
            difflib.unified_diff(
                stored.splitlines(),
                item["content"].splitlines(),
                fromfile="current",
                tofile="proposed",
                lineterm="",
            )
        )
        return diff or "(no diff)", source_changed

    def approve(self, item_id: str, actor: str) -> dict:
        item = self._require_pending(item_id)
        diff, source_changed = self.review_diff(item)
        item["status"] = "approved"
        item["reviewed_at"] = _now_iso()
        item["source_changed"] = source_changed
        (self.inbox_dir / f"{item_id}.json").write_text(
            json.dumps(item, indent=2), encoding="utf-8"
        )
        md = [
            "---",
            f"id: {item['id']}",
            f"type: {item['type']}",
            f"doc_path: {item.get('doc_path') or item.get('topic')}",
            "status: approved",
            f"source_changed: {str(source_changed).lower()}",
            f"requested_by: {item['provenance'].get('username')} "
            f"({item['provenance'].get('user_id')})",
            f"requested_at: {item['provenance'].get('ts')}",
            f"approved_by: {actor}",
            f"approved_at: {item['reviewed_at']}",
            "---",
            "",
            "## Proposed change",
            "",
            "```diff",
            diff,
            "```",
            "",
            "## Full text",
            "",
            item["content"],
            "",
        ]
        if item.get("reason"):
            md += ["## Reason", "", item["reason"], ""]
        (self.inbox_dir / "approved" / f"{item_id}.md").write_text(
            "\n".join(md), encoding="utf-8"
        )
        self._audit("approve", actor, item_id)
        return item

    def reject(self, item_id: str, actor: str, reason: str = "") -> dict:
        item = self._require_pending(item_id)
        item["status"] = "rejected"
        item["reviewed_at"] = _now_iso()
        item["reject_reason"] = reason
        (self.inbox_dir / f"{item_id}.json").write_text(
            json.dumps(item, indent=2), encoding="utf-8"
        )
        self._audit("reject", actor, item_id, reason)
        return item

    def _require_pending(self, item_id: str) -> dict:
        item = self.get(item_id)
        if item is None:
            raise StageError(f"no such item: {item_id!r}")
        if item.get("status") != "pending":
            raise StageError(f"item {item_id} is not pending ({item.get('status')})")
        return item
