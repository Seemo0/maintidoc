import os
from pathlib import Path
import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from src.config import EXTRACTED_DIR, ROOT_DIR

load_dotenv(ROOT_DIR / ".env", override=True)

API_URL = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8010")
DEFAULT_API_KEY = os.getenv("MAINTIDOC_BOT_API_KEY", "key-admin-all")
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")


def _headers() -> dict[str, str]:
    return {"X-API-Key": DEFAULT_API_KEY}


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Bienvenue sur MaintiDoc Bot !\n"
        "Commandes disponibles :\n"
        "/ask <question> — Question documentaire\n"
        "/analyze — Envoyez une photo avec légende pour l'analyser\n"
        "/history <ID> — Historique d'un équipement (ex: IMP-CASA-01)\n"
        "/tickets <ID> — Tickets ouverts\n"
        "/create_ticket <ID> <description> — Préparer un ticket\n"
        "/approve — Approuver le ticket en attente\n"
        "/cancel — Annuler le ticket en attente"
    )


async def _call_ask(update: Update, question: str, image_path: str | None = None):
    thread_id = f"tg-{update.effective_chat.id}"
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(
            f"{API_URL}/ask",
            headers=_headers(),
            json={"question": question, "image_path": image_path, "thread_id": thread_id},
        )
    if r.status_code != 200:
        await update.message.reply_text(f"Erreur ({r.status_code}) : {r.text}")
        return
    data = r.json()
    if data["status"] == "approval_required":
        brouillon = data["interrupt"].get("brouillon", {})
        await update.message.reply_text(
            f"⚠️ Approbation requise :\n{brouillon}\n\nRépondez /approve ou /cancel."
        )
    else:
        await update.message.reply_text(data["reponse"][:4000])


async def cmd_ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = " ".join(context.args).strip()
    if not q:
        await update.message.reply_text("Usage : /ask <votre question>")
        return
    await _call_ask(update, q)


async def cmd_create_ticket(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = " ".join(context.args).strip()
    if not q:
        await update.message.reply_text("Usage : /create_ticket <ID> <description>")
        return
    await _call_ask(update, f"Préparer un ticket : {q}")


async def cmd_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage : /history <ID> (ex: /history IMP-CASA-01)")
        return
    eq_id = context.args[0]
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"{API_URL}/history/{eq_id}", headers=_headers())
    await update.message.reply_text(r.text[:4000])


async def cmd_tickets(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage : /tickets <ID> (ex: /tickets IMP-CASA-01)")
        return
    eq_id = context.args[0]
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"{API_URL}/tickets/{eq_id}", headers=_headers())
    await update.message.reply_text(r.text[:4000])


async def _decide(update: Update, approved: bool):
    thread_id = f"tg-{update.effective_chat.id}"
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            f"{API_URL}/tickets/decision",
            headers=_headers(),
            json={"thread_id": thread_id, "approved": approved},
        )
    await update.message.reply_text(r.json().get("reponse", r.text)[:4000])


async def cmd_approve(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _decide(update, True)


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _decide(update, False)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    photo = update.message.photo[-1]
    tg_file = await photo.get_file()
    out_dir = EXTRACTED_DIR / "telegram"
    out_dir.mkdir(parents=True, exist_ok=True)
    local_path = out_dir / f"{photo.file_unique_id}.jpg"
    await tg_file.download_to_drive(str(local_path))
    caption = update.message.caption or "Analyse cette photo d'équipement."
    await _call_ask(update, caption, image_path=str(local_path))


def main():
    if not BOT_TOKEN:
        raise SystemExit("Renseignez TELEGRAM_BOT_TOKEN dans .env pour lancer le bot Telegram.")
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("ask", cmd_ask))
    app.add_handler(CommandHandler("create_ticket", cmd_create_ticket))
    app.add_handler(CommandHandler("history", cmd_history))
    app.add_handler(CommandHandler("tickets", cmd_tickets))
    app.add_handler(CommandHandler("approve", cmd_approve))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    print("Bot Telegram MaintiDoc démarré...")
    app.run_polling()


if __name__ == "__main__":
    main()
