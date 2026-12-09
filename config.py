import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(Exception):
    pass


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}")


def _ids(name: str) -> frozenset[int]:
    return frozenset(int(x) for x in os.getenv(name, "").replace(",", " ").split())


LOOPBACK = ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True)
class Config:
    llama_base_url: str
    llama_model: str
    llama_api_key: str
    kb_dir: Path
    inbox_dir: Path
    db_path: Path
    allowed_user_ids: frozenset[int]
    allowed_guild_ids: frozenset[int]
    allowed_channel_ids: frozenset[int]
    admin_role_id: int | None
    context_tokens: int
    output_reserve_tokens: int
    llama_timeout_s: float
    max_concurrent_llm: int
    max_queue_depth: int
    max_tool_steps: int
    history_max_turns: int
    history_idle_min: int
    rate_per_user_per_hr: int
    max_staged_per_turn: int
    max_content_chars: int
    embed_base_url: str

    @classmethod
    def from_env(cls) -> "Config":
        base = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")
        host = base.split("//", 1)[-1].split("/")[0].rsplit(":", 1)[0]
        if host not in LOOPBACK and os.getenv("ALLOW_INSECURE_LLM_URL") != "1":
            raise ConfigError(
                f"LLAMA_BASE_URL host {host!r} is not loopback; set ALLOW_INSECURE_LLM_URL=1 "
                "only if you know what you are doing"
            )
        cfg = cls(
            llama_base_url=base,
            llama_model=os.getenv("LLAMA_MODEL", "local-model"),
            llama_api_key=os.getenv("LLAMA_API_KEY", ""),
            kb_dir=Path(os.getenv("KB_DIR", "./kb")),
            inbox_dir=Path(os.getenv("INBOX_DIR", "./inbox")),
            db_path=Path(os.getenv("DB_PATH", "./kb_index.sqlite")),
            allowed_user_ids=_ids("ALLOWED_USER_IDS"),
            allowed_guild_ids=_ids("ALLOWED_GUILD_IDS"),
            allowed_channel_ids=_ids("ALLOWED_CHANNEL_IDS"),
            admin_role_id=_int("ADMIN_ROLE_ID", None),
            context_tokens=_int("CONTEXT_TOKENS", 4096),
            output_reserve_tokens=_int("OUTPUT_RESERVE_TOKENS", 512),
            llama_timeout_s=float(_int("LLAMA_TIMEOUT_S", 90)),
            max_concurrent_llm=_int("MAX_CONCURRENT_LLM", 1),
            max_queue_depth=_int("MAX_QUEUE_DEPTH", 3),
            max_tool_steps=_int("MAX_TOOL_STEPS", 3),
            history_max_turns=_int("HISTORY_MAX_TURNS", 10),
            history_idle_min=_int("HISTORY_IDLE_MIN", 30),
            rate_per_user_per_hr=_int("RATE_PER_USER_PER_HR", 5),
            max_staged_per_turn=_int("MAX_STAGED_PER_TURN", 2),
            max_content_chars=_int("MAX_CONTENT_CHARS", 2000),
            embed_base_url=os.getenv("EMBED_BASE_URL", "http://127.0.0.1:8081/v1").rstrip("/"),
        )
        if cfg.context_tokens <= cfg.output_reserve_tokens:
            raise ConfigError("CONTEXT_TOKENS must exceed OUTPUT_RESERVE_TOKENS")
        if cfg.max_tool_steps < 1:
            raise ConfigError("MAX_TOOL_STEPS must be >= 1")
        return cfg
