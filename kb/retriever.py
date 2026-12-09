import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

CHUNK_LIMIT = 800
CHUNK_OVERLAP = 100
MAX_QUERY_TERMS = 8


@dataclass(frozen=True)
class Chunk:
    doc_path: str
    heading: str
    text: str
    sha1: str


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def split_markdown(text: str, heading: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    current = heading
    buf: list[str] = []

    def flush():
        body = "".join(buf).strip()
        if body:
            for i in range(0, max(len(body), 1), CHUNK_LIMIT - CHUNK_OVERLAP):
                piece = body[i : i + CHUNK_LIMIT]
                if piece.strip():
                    out.append((current, piece.strip()))
                if i + CHUNK_LIMIT >= len(body):
                    break

    for line in text.splitlines(keepends=True):
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            buf = []
            current = m.group(2).strip()
        else:
            buf.append(line)
    flush()
    return out


class FTS5Retriever:
    def __init__(self, kb_dir: Path, db_path: Path):
        self.kb_dir = Path(kb_dir)
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts "
            "USING fts5(text, doc_path UNINDEXED, heading UNINDEXED, sha1 UNINDEXED)"
        )
        return conn

    def reindex(self) -> int:
        conn = self._connect()
        try:
            conn.execute("DELETE FROM chunks_fts")
            count = 0
            for path in sorted(self.kb_dir.rglob("*.md")):
                rel = str(path.relative_to(self.kb_dir))
                text = path.read_text(encoding="utf-8", errors="replace")
                for heading, piece in split_markdown(text):
                    conn.execute(
                        "INSERT INTO chunks_fts(text, doc_path, heading, sha1) VALUES (?,?,?,?)",
                        (piece, rel, heading, _sha(piece)),
                    )
                    count += 1
            conn.commit()
            return count
        finally:
            conn.close()

    def doc_text(self, doc_path: str) -> str:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT text FROM chunks_fts WHERE doc_path=? ORDER BY rowid", (doc_path,)
            ).fetchall()
        finally:
            conn.close()
        return "\n\n".join(r[0] for r in rows)

    def count(self) -> int:
        conn = self._connect()
        try:
            return conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        finally:
            conn.close()

    def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        terms = list(dict.fromkeys(re.findall(r"\w+", query)))[:MAX_QUERY_TERMS]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT doc_path, heading, text, sha1 FROM chunks_fts "
                "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, top_k * 4),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()
        seen: set[str] = set()
        chunks: list[Chunk] = []
        for doc_path, heading, text, sha in rows:
            if sha in seen:
                continue
            seen.add(sha)
            chunks.append(Chunk(doc_path=doc_path, heading=heading, text=text, sha1=sha))
            if len(chunks) >= top_k:
                break
        return chunks
