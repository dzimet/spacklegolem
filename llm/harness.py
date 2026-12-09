import asyncio
import json

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI

from kb.inbox import StageError
from .prompt import assemble

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "Search the knowledge base for documents beyond the provided excerpts.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_correction",
            "description": (
                "Propose a correction to an existing knowledge-base document. Stages the "
                "proposal for human review; does NOT change the KB. doc_path must be copied "
                "verbatim from a chunk fence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_path": {"type": "string"},
                    "proposed_text": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["doc_path", "proposed_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_note",
            "description": "Propose a note capturing new information for a topic. Stages for human review.",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string"}, "text": {"type": "string"}},
                "required": ["topic", "text"],
            },
        },
    },
]

_HEURISTIC_PAIRS = [
    ("submit_correction", "proposed_text"),
    ("submit_correction", "doc_path"),
    ("add_note", "topic"),
]


class Harness:
    def __init__(self, cfg, retriever, inbox):
        self.cfg = cfg
        self.retriever = retriever
        self.inbox = inbox
        self.client = AsyncOpenAI(base_url=cfg.llama_base_url,
                                  api_key=cfg.llama_api_key or "not-needed")
        self.sem = asyncio.Semaphore(cfg.max_concurrent_llm)

    async def ask(
        self,
        text: str,
        *,
        user_id: str,
        username: str = "",
        channel_id: str = "",
        message_id: str = "",
        history: list[dict] | None = None,
    ) -> dict:
        history = history or []
        retrieved = self.retriever.search(text, top_k=4)
        messages, used = assemble(self.cfg, history, retrieved, text)
        context_sha1s = {c.sha1 for c in used}
        staged: list[dict] = []
        warnings: list[str] = []

        async with self.sem:
            try:
                for _ in range(self.cfg.max_tool_steps):
                    msg = await self._call_once(messages, tools=TOOLS)
                    if not msg.tool_calls:
                        content = (msg.content or "").strip()
                        if self._unfired_tool_call(content):
                            warnings.append(
                                "\u26a0\ufe0f I may have failed to record that — check /inbox"
                            )
                        return {"reply": content or "(no reply)", "staged": staged,
                                "warnings": warnings}
                    messages.append(self._assistant_tool_msg(msg))
                    for tc in msg.tool_calls:
                        result = self._execute(
                            tc.function.name, tc.function.arguments,
                            context_sha1s, user_id, username, channel_id, message_id, staged,
                        )
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result)}
                        )
                final = await self._call_once(messages, tools=None)
                content = (final.content or "").strip()
                warnings.append("tool-step limit reached; answer may be incomplete")
                return {"reply": content or "(no reply)", "staged": staged, "warnings": warnings}
            except asyncio.TimeoutError:
                return {"reply": "The model timed out — try again in a moment.",
                        "staged": staged, "warnings": warnings + ["timeout"]}
            except (APIConnectionError, APITimeoutError, OSError):
                return {"reply": "The model server is unreachable right now.",
                        "staged": staged, "warnings": warnings + ["unreachable"]}
            except APIError as e:
                return {"reply": f"The model server returned an error ({type(e).__name__}).",
                        "staged": staged, "warnings": warnings + [f"api_error:{type(e).__name__}"]}

    async def _call_once(self, messages: list[dict], tools: list[dict] | None):
        kwargs: dict = {"model": self.cfg.llama_model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        async with asyncio.timeout(self.cfg.llama_timeout_s):
            resp = await self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message

    def _assistant_tool_msg(self, msg) -> dict:
        calls = [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ]
        return {"role": "assistant", "content": msg.content or "", "tool_calls": calls}

    def _execute(self, name, raw_args, context_sha1s, user_id, username,
                 channel_id, message_id, staged) -> dict:
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return {"error": "malformed tool arguments"}
        try:
            if name == "search_kb":
                seen = set(context_sha1s)
                out = []
                for c in self.retriever.search(args.get("query", ""), top_k=5):
                    if c.sha1 in seen:
                        continue
                    seen.add(c.sha1)
                    out.append({"doc_path": c.doc_path, "heading": c.heading,
                                "snippet": c.text[:300]})
                    if len(out) >= 5:
                        break
                return {"results": out}
            if name == "submit_correction":
                if len(staged) >= self.cfg.max_staged_per_turn:
                    return {"error": "staged cap reached this conversation turn"}
                doc_path = args.get("doc_path", "")
                item = self.inbox.stage(
                    type="correction",
                    content=args.get("proposed_text", ""),
                    doc_path=doc_path,
                    reason=args.get("reason", ""),
                    chunk_text=self.retriever.doc_text(doc_path) or None,
                    user_id=user_id, username=username,
                    channel_id=channel_id, message_id=message_id,
                )
                staged.append(item)
                return {"ok": True, "id": item["id"], "status": "pending"}
            if name == "add_note":
                if len(staged) >= self.cfg.max_staged_per_turn:
                    return {"error": "staged cap reached this conversation turn"}
                item = self.inbox.stage(
                    type="note",
                    content=args.get("text", ""),
                    doc_path=args.get("topic", "untitled"),
                    user_id=user_id, username=username,
                    channel_id=channel_id, message_id=message_id,
                )
                staged.append(item)
                return {"ok": True, "id": item["id"], "status": "pending"}
            return {"error": f"unknown tool {name!r}"}
        except StageError as e:
            return {"error": str(e)}

    @staticmethod
    def _unfired_tool_call(content: str) -> bool:
        return any(n in content and k in content for n, k in _HEURISTIC_PAIRS)
