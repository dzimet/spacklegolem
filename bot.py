import os
import time
from collections import deque
from contextlib import asynccontextmanager

import discord
from discord import app_commands
from discord.ext import commands
from dotenv import load_dotenv

from config import Config, ConfigError
from kb.inbox import Inbox, StageError
from kb.retriever import FTS5Retriever
from llm.harness import Harness

load_dotenv()

try:
    cfg = Config.from_env()
except ConfigError as e:
    raise SystemExit(f"Config error: {e}")

TOKEN = os.getenv("DISCORD_TOKEN")

intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix="!", intents=intents)

retriever = FTS5Retriever(cfg.kb_dir, cfg.db_path)
inbox = Inbox(
    cfg.inbox_dir, cfg.kb_dir, cfg.db_path,
    rate_per_user_per_hr=cfg.rate_per_user_per_hr,
    max_content_chars=cfg.max_content_chars,
)
harness = Harness(cfg, retriever, inbox)

_history: dict[str, dict] = {}
_pending = 0


class Busy(Exception):
    pass


# ---------------------------------------------------------------- allowlists

def _allowed(user_id: int, guild) -> bool:
    if cfg.allowed_user_ids and user_id in cfg.allowed_user_ids:
        return True
    if guild is None:
        return False
    return bool(cfg.allowed_guild_ids) and guild.id in cfg.allowed_guild_ids


def _is_admin(interaction: discord.Interaction) -> bool:
    user = interaction.user
    if not isinstance(user, discord.Member):
        return False
    if cfg.admin_role_id and any(r.id == cfg.admin_role_id for r in user.roles):
        return True
    return user.guild_permissions.administrator


async def gate(interaction: discord.Interaction) -> bool:
    if _allowed(interaction.user.id, interaction.guild):
        return True
    await interaction.response.send_message("This bot is private.", ephemeral=True)
    return False


@bot.tree.error
async def on_app_error(interaction: discord.Interaction, error: app_commands.AppCommandError):
    if isinstance(error, app_commands.CheckFailure):
        return
    print(f"App command error: {error}")
    if not interaction.response.is_done():
        await interaction.response.send_message("Something went wrong.", ephemeral=True)


@bot.check
async def gate_prefix(ctx: commands.Context) -> bool:
    return _allowed(ctx.author.id, ctx.guild)


# ---------------------------------------------------------------- safe output

def sanitize(text: str) -> str:
    return text.replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")


async def safe_send(target, text: str, **kw) -> None:
    text = sanitize(str(text)) or "(empty)"
    if len(text) <= 1900:
        await target.send(text, allowed_mentions=discord.AllowedMentions.none(), **kw)
        return
    for i in range(0, len(text), 1900):
        await target.send(text[i : i + 1900], allowed_mentions=discord.AllowedMentions.none())


# ---------------------------------------------------------------- queue/history

@asynccontextmanager
async def queue_slot():
    global _pending
    if _pending >= cfg.max_queue_depth:
        raise Busy
    _pending += 1
    try:
        yield
    finally:
        _pending -= 1


def history_get(key: str) -> list[dict]:
    entry = _history.get(key)
    if not entry:
        return []
    if time.time() - entry["last"] > cfg.history_idle_min * 60:
        del _history[key]
        return []
    return list(entry["turns"])


def history_append(key: str, user_text: str, reply: str) -> None:
    entry = _history.setdefault(
        key, {"turns": deque(maxlen=cfg.history_max_turns * 2), "last": 0}
    )
    entry["turns"].append({"role": "user", "content": user_text})
    entry["turns"].append({"role": "assistant", "content": reply})
    entry["last"] = time.time()


async def run_ask(text: str, user, channel, message_id: str) -> dict:
    key = f"{channel.id}"
    hist = history_get(key)
    result = await harness.ask(
        text,
        user_id=str(user.id),
        username=str(user),
        channel_id=str(channel.id),
        message_id=str(message_id),
        history=hist,
    )
    history_append(key, text, result["reply"])
    return result


async def deliver(target, result: dict) -> None:
    await safe_send(target, result["reply"])
    for item in result["staged"]:
        embed = discord.Embed(
            title=f"Staged: {item['type']}", color=discord.Color.gold()
        )
        embed.add_field(name="ID", value=item["id"], inline=True)
        embed.add_field(name="Target", value=item.get("doc_path") or item.get("topic") or "-", inline=True)
        embed.add_field(name="Status", value=item["status"], inline=True)
        embed.add_field(name="Proposed", value=item["content"][:900], inline=False)
        try:
            await target.send(embed=embed, allowed_mentions=discord.AllowedMentions.none())
        except discord.HTTPException:
            pass
    if result["warnings"]:
        await safe_send(target, "\n".join(result["warnings"]))


# ---------------------------------------------------------------- triggers

def trigger_ok(message: discord.Message) -> bool:
    if message.content.startswith(bot.command_prefix):
        return False
    if isinstance(message.channel, discord.DMChannel):
        return True
    if bot.user in message.mentions:
        return True
    return message.channel.id in cfg.allowed_channel_ids


def trigger_text(message: discord.Message) -> str:
    text = message.content
    if bot.user in message.mentions:
        text = text.replace(bot.user.mention, "", 1)
    return text.strip()


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    await bot.process_commands(message)
    if not trigger_ok(message) or not _allowed(message.author.id, message.guild):
        return
    text = trigger_text(message)
    if not text:
        return
    try:
        async with queue_slot():
            async with message.channel.typing():
                result = await run_ask(text, message.author, message.channel, str(message.id))
    except Busy:
        await safe_send(message.channel, "I'm at capacity — try again in a moment.")
        return
    await deliver(message.channel, result)


# ---------------------------------------------------------------- slash commands

@app_commands.check(gate)
@bot.tree.command(name="ping", description="Check bot latency")
async def ping(interaction: discord.Interaction):
    latency_ms = round(bot.latency * 1000)
    await interaction.response.send_message(f"Pong! {latency_ms}ms")


@app_commands.check(gate)
@bot.tree.command(name="ask", description="Ask the knowledge base a question")
@app_commands.describe(question="Your question")
async def ask(interaction: discord.Interaction, question: str):
    await interaction.response.defer(thinking=True)
    try:
        async with queue_slot():
            result = await run_ask(question, interaction.user, interaction.channel, str(interaction.id))
    except Busy:
        await interaction.followup.send("I'm at capacity — try again in a moment.")
        return
    await deliver(interaction.followup, result)


# ---------------------------------------------------------------- admin

class ReviewView(discord.ui.View):
    def __init__(self, item_id: str, actor: str):
        super().__init__(timeout=120)
        self.item_id = item_id
        self.actor = actor

    @discord.ui.button(label="Confirm approve", style=discord.ButtonStyle.success)
    async def confirm(self, interaction: discord.Interaction, button: discord.ui.Button):
        try:
            inbox.approve(self.item_id, self.actor)
        except StageError as e:
            await interaction.response.edit_message(content=f"Cannot approve: {e}")
            return
        await interaction.response.edit_message(
            content=f"Approved {self.item_id} — written to approved/{self.item_id}.md"
        )

    @discord.ui.button(label="Keep pending", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.edit_message(content=f"{self.item_id} left pending.")


async def admin_gate(interaction: discord.Interaction) -> bool:
    if not _is_admin(interaction):
        await interaction.response.send_message("Admin only.", ephemeral=True)
        return False
    return True


@app_commands.check(gate)
@app_commands.check(admin_gate)
@bot.tree.command(name="inbox", description="List inbox submissions (admin)")
@app_commands.describe(status="pending | approved | rejected")
@app_commands.choices(status=[
    app_commands.Choice(name="pending", value="pending"),
    app_commands.Choice(name="approved", value="approved"),
    app_commands.Choice(name="rejected", value="rejected"),
])
async def inbox_cmd(interaction: discord.Interaction, status: app_commands.Choice[str] = None):
    await interaction.response.defer(ephemeral=True)
    items = inbox.list_items(status.value if status else "pending")
    if not items:
        await safe_send(interaction.followup, "No items.", ephemeral=True)
        return
    lines = [
        f"`{i['id']}` {i['type']:<10} {(i.get('doc_path') or i.get('topic') or '-'):<30} {i['status']}"
        for i in items[:25]
    ]
    await safe_send(interaction.followup, "\n".join(lines), ephemeral=True)


@app_commands.check(gate)
@app_commands.check(admin_gate)
@bot.tree.command(name="approve", description="Review and approve an inbox item (admin)")
@app_commands.describe(item_id="Item id from /inbox")
async def approve(interaction: discord.Interaction, item_id: str):
    await interaction.response.defer(ephemeral=True)
    item = inbox.get(item_id)
    if not item:
        await safe_send(interaction.followup, f"No such item: {item_id}", ephemeral=True)
        return
    diff, source_changed = inbox.review_diff(item)
    banner = "**SOURCE CHANGED — re-verify manually**\n" if source_changed else ""
    embed = discord.Embed(title=f"Review {item['id']} ({item['type']})",
                          color=discord.Color.orange())
    embed.add_field(name="Target", value=item.get("doc_path") or item.get("topic") or "-", inline=True)
    embed.add_field(name="Requested by", value=item["provenance"].get("username", "?"), inline=True)
    embed.add_field(name="Diff (current -> proposed)", value=f"```diff\n{diff[:880]}```", inline=False)
    await interaction.followup.send(
        f"{banner}Confirm approve `{item_id}`?", embed=embed, ephemeral=True,
        allowed_mentions=discord.AllowedMentions.none(),
        view=ReviewView(item_id, str(interaction.user)),
    )


@app_commands.check(gate)
@app_commands.check(admin_gate)
@bot.tree.command(name="reject", description="Reject an inbox item (admin)")
@app_commands.describe(item_id="Item id from /inbox", reason="Why")
async def reject(interaction: discord.Interaction, item_id: str, reason: str = ""):
    await interaction.response.defer(ephemeral=True)
    try:
        inbox.reject(item_id, str(interaction.user), reason)
    except StageError as e:
        await safe_send(interaction.followup, str(e), ephemeral=True)
        return
    await safe_send(interaction.followup, f"Rejected {item_id}.", ephemeral=True)


@app_commands.check(gate)
@app_commands.check(admin_gate)
@bot.tree.command(name="reindex", description="Rebuild the FTS5 index (admin)")
async def reindex(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)
    n = retriever.reindex()
    await safe_send(interaction.followup, f"Reindexed: {n} chunks.", ephemeral=True)


@bot.event
async def on_ready():
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")
    if not cfg.allowed_user_ids and not cfg.allowed_guild_ids:
        print("WARNING: no allowlists set — bot is fail-closed and will respond to NOBODY. "
              "Set ALLOWED_USER_IDS or ALLOWED_GUILD_IDS in .env")
    if retriever.count() == 0:
        n = retriever.reindex()
        print(f"Indexed KB: {n} chunks from {cfg.kb_dir}")
    try:
        synced = await bot.tree.sync()
        print(f"Synced {len(synced)} slash command(s)")
    except Exception as e:
        print(f"Failed to sync commands: {e}")


if __name__ == "__main__":
    if not TOKEN:
        raise SystemExit("Missing DISCORD_TOKEN. Copy .env.example to .env and set your token.")
    bot.run(TOKEN)
