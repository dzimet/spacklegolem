# Spackle Golem

A Discord bot that answers questions from a local markdown knowledge base using
llama.cpp (via `llama-server`), and stages corrections/notes through an
inbox that only a human can approve. The model can **propose** changes; it can
never write to the KB directly.

## How it works
```
chat/mention  ->  retrieve (FTS5/BM25 over kb/)  ->  llama-server (tool loop)
                                                        |  submit_correction / add_note
                                                        v
                                            inbox/  (pending JSON + SQLite)
                                                        |  /approve  (human, with diff)
                                                        v
                                            approved/<id>.md   (KB untouched)
```

## Prereqs
- Python 3.11+
- `llama-server` (from llama.cpp) serving an OpenAI-compatible endpoint with
  tool calling enabled. See `scripts/smoke_llama.py`.

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # fill in DISCORD_TOKEN + your IDs
# Point KB_DIR at your own markdown directory (KB content is intentionally not committed).
```

### Run llama-server (example)
```bash
# chat + tools, loopback only
llama-server -m <chat.gguf> --port 8080 -c 8192 --jinja \
  -ngl 99 --host 127.0.0.1

# embeddings sidecar (optional, for a later build)
llama-server -m <embed.gguf> --port 8081 --embedding --host 127.0.0.1
```
The bot talks to `http://127.0.0.1:8080/v1`. Set `LLAMA_MODEL` to whatever
`/v1/models` reports (defaults to `local-model`). If the server uses `--api-key`,
set `LLAMA_API_KEY`.

**Verified model:** `qwen3.8-flash-next` (IQ4_XS, 196k ctx, q8_0 KV) passed
`scripts/smoke_llama.py` on 2026-12-09 — tool calls parse with valid JSON args.

### Start the bot
```bash
.venv/bin/python -u bot.py
```
On startup it indexes `kb/` into `kb_index.sqlite`. `/ask` and @mentions answer
from the KB; if the model server is down it degrades gracefully instead of
crashing.

## Safety model (enforced, not suggested)
- **Read-only KB.** All KB access goes through `kb/paths.py`, which resolves and
  rejects any path that escapes `KB_DIR` (traversal/symlink). The bot never
  writes to `kb/`.
- **Human gate.** `submit_correction`/`add_note` only create `pending` inbox
  items. Approving (`/approve <id>`) shows a **diff** first and writes
  `approved/<id>.md`; it still does not touch `kb/`.
- **Outbound sanitizer.** Every bot message goes through `safe_send`: strips
  `@everyone`/`@here`, forces `AllowedMentions.none()`, and chunks at 1900 chars.
- **Timeouts.** Every call to `llama-server` is wrapped in `asyncio.timeout`.
- **Access lock.** `ALLOWED_USER_IDS` / `ALLOWED_GUILD_IDS` / `ALLOWED_CHANNEL_IDS`
  are fail-closed; empty = respond to nobody.

## Commands
| Command | Who | Does |
|---|---|---|
| `/ask <question>` | allowed users | answer from KB |
| `/inbox` | admin | list pending items |
| `/approve <id>` | admin | show diff + confirm button |
| `/reject <id>` | admin | discard a pending item |
| `/reindex` | admin | rebuild the search index |

@mentioning or DMing the bot is equivalent to `/ask`.

## Testing
```bash
.venv/bin/python -m pytest -q
```
The suite runs the full harness against a **fake** LLM client (no model
needed), plus path-traversal, sanitizer, inbox, and token-budget checks.
`scripts/smoke_llama.py` is the separate, real-server capability gate.

## Tuning
Budget knobs live in `.env` (see `.env.example`). Size `CONTEXT_TOKENS` to your
model/context; the retriever drops chunks 4->2->0 then trims history on
overflow rather than silently truncating.

## License

Copyright (c) 2026 David Zimet. All rights reserved — see [LICENSE](LICENSE).
No redistribution or derivative works without written permission. An open-source
license may be adopted for future releases.
