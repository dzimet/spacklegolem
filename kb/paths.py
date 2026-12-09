from pathlib import Path


class KBPathError(ValueError):
    pass


def resolve_kb_path(kb_dir: Path, rel: str) -> Path:
    if not rel or not rel.strip():
        raise KBPathError("empty path")
    kb = kb_dir.resolve()
    candidate = (kb / rel).resolve()
    if candidate != kb and kb not in candidate.parents:
        raise KBPathError(f"path escapes KB: {rel!r}")
    return candidate
