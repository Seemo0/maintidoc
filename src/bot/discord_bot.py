import os
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import discord
from discord.ext import commands
import httpx
from dotenv import load_dotenv

from src.config import EXTRACTED_DIR, ROOT_DIR

load_dotenv(ROOT_DIR / ".env", override=True)

API_URL = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8010")
DEFAULT_API_KEY = os.getenv("MAINTIDOC_BOT_API_KEY", "key-admin-all")
DISCORD_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "")


def _headers() -> dict[str, str]:
    return {"X-API-Key": DEFAULT_API_KEY}


intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)


@bot.event
async def on_ready():
    print(f"Bot Discord MaintiDoc connecté en tant que {bot.user}")


@bot.command(name="start")
async def cmd_start(ctx: commands.Context):
    await ctx.send(
        "Bienvenue sur **MaintiDoc Bot (Discord)** !\n"
        "Commandes disponibles :\n"
        "`!ask <question>` — Question documentaire (joignez une image si besoin)\n"
        "`!analyze [question]` — Analyser une photo d'équipement jointe\n"
        "`!history <ID>` — Historique d'un équipement (ex: `IMP-CASA-01`)\n"
        "`!tickets <ID>` — Tickets ouverts\n"
        "`!create_ticket <ID> <description>` — Préparer un ticket\n"
        "`!approve` — Approuver le ticket en attente\n"
        "`!cancel` — Annuler le ticket en attente"
    )


async def _call_ask(ctx: commands.Context, question: str):
    image_path = None
    if ctx.message.attachments:
        att = ctx.message.attachments[0]
        out_dir = EXTRACTED_DIR / "discord"
        out_dir.mkdir(parents=True, exist_ok=True)
        local_path = out_dir / f"{ctx.message.id}_{att.filename}"
        await att.save(local_path)
        image_path = str(local_path)

    thread_id = f"dc-{ctx.channel.id}"
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(
            f"{API_URL}/ask",
            headers=_headers(),
            json={"question": question, "image_path": image_path, "thread_id": thread_id},
        )
    if r.status_code != 200:
        await ctx.send(f"Erreur ({r.status_code}) : {r.text[:1800]}")
        return
    data = r.json()
    if data["status"] == "approval_required":
        brouillon = data["interrupt"].get("brouillon", {})
        await ctx.send(
            f"⚠️ **Approbation requise :**\n```json\n{brouillon}\n```\nRépondez `!approve` ou `!cancel`."
        )
    else:
        await ctx.send(data["reponse"][:1900])


@bot.command(name="ask")
async def cmd_ask(ctx: commands.Context, *, question: str = ""):
    if not question and not ctx.message.attachments:
        await ctx.send("Usage : `!ask <votre question>` (avec photo optionnelle).")
        return
    await _call_ask(ctx, question or "Analyse cette photo d'équipement.")


@bot.command(name="analyze")
async def cmd_analyze(ctx: commands.Context, *, question: str = ""):
    if not ctx.message.attachments:
        await ctx.send("Usage : `!analyze [question]` en joignant une photo.")
        return
    await _call_ask(ctx, question or "Analyse cette photo d'équipement et identifie le problème.")


@bot.command(name="create_ticket")
async def cmd_create_ticket(ctx: commands.Context, *, details: str):
    await _call_ask(ctx, f"Préparer un ticket : {details}")


@bot.command(name="history")
async def cmd_history(ctx: commands.Context, equipment_id: str):
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"{API_URL}/history/{equipment_id}", headers=_headers())
    await ctx.send(f"```json\n{r.text[:1800]}\n```")


@bot.command(name="tickets")
async def cmd_tickets(ctx: commands.Context, equipment_id: str):
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"{API_URL}/tickets/{equipment_id}", headers=_headers())
    await ctx.send(f"```json\n{r.text[:1800]}\n```")


async def _decide(ctx: commands.Context, approved: bool):
    thread_id = f"dc-{ctx.channel.id}"
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            f"{API_URL}/tickets/decision",
            headers=_headers(),
            json={"thread_id": thread_id, "approved": approved},
        )
    await ctx.send(r.json().get("reponse", r.text)[:1900])


@bot.command(name="approve")
async def cmd_approve(ctx: commands.Context):
    await _decide(ctx, True)


@bot.command(name="cancel")
async def cmd_cancel(ctx: commands.Context):
    await _decide(ctx, False)


def main():
    if not DISCORD_TOKEN:
        raise SystemExit("Renseignez DISCORD_BOT_TOKEN dans .env pour lancer le bot Discord.")
    bot.run(DISCORD_TOKEN)


if __name__ == "__main__":
    main()
