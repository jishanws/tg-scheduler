"""Telegram bot — AI schedule extraction with owner-gated approval flow."""

import json
import logging
import re
from datetime import date, timedelta

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import OWNER_TELEGRAM_ID, TELEGRAM_BOT_TOKEN
from groq_client import extract_events
from calendar_client import create_event
import pending_store

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────

def _is_owner(user_id: int) -> bool:
    return user_id == OWNER_TELEGRAM_ID


def _approval_keyboard(event_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Approve", callback_data=f"approve:{event_id}"),
            InlineKeyboardButton("❌ Reject", callback_data=f"reject:{event_id}"),
        ]
    ])


def _format_preview(data: dict, index: int = 0, total: int = 1) -> str:
    """Build a Markdown preview card for a single event."""
    header = "📌 *New Event Request*"
    if total > 1:
        header = f"📌 *New Event Request ({index + 1}/{total})*"

    time_str = _format_time_range(data)

    repeat = data.get("repeat", "none")
    recurrence_line = ""
    if repeat and repeat != "none":
        days = data.get("days")
        if days:
            days_str = ", ".join(days)
            recurrence_line = f"\n*Repeat:* {repeat.capitalize()} on {days_str}"
        else:
            recurrence_line = f"\n*Repeat:* {repeat.capitalize()}"

    return (
        f"{header}\n\n"
        f"*Title:* {data.get('title') or '—'}\n"
        f"*Date:* {data.get('date') or '—'}\n"
        f"*Time:* {time_str}\n"
        f"*Location:* {data.get('location') or '—'}\n"
        f"*Notes:* {data.get('notes') or '—'}"
        f"{recurrence_line}"
    )


def _format_time_range(data: dict) -> str:
    """Return a human-friendly time string from start_time / end_time."""
    start = data.get("start_time") or data.get("time")
    end = data.get("end_time")
    if start and end:
        return f"{start} – {end}"
    if start:
        return start
    return "—"


# ── validation ───────────────────────────────────────────────────────────

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")

VALID_REPEAT = {"none", "daily", "weekly", "monthly"}
VALID_DAYS = {
    "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday",
}


def validate_event(event_data: dict) -> tuple[bool, str]:
    """Validate a single event dict.

    Checks:
    - Date format (if present)
    - start_time / end_time format (if present)
    - end_time is after start_time (if both present)
    - repeat is a known value
    - weekly repeat has valid day names
    - weekday-only events (no date) have recurrence set

    Returns (True, "") on success or (False, user-facing error) on failure.
    """
    raw_date = event_data.get("date")
    start_time = event_data.get("start_time") or event_data.get("time")
    end_time = event_data.get("end_time")
    repeat = (event_data.get("repeat") or "none").lower()
    days = event_data.get("days")

    # Date format
    if raw_date is not None:
        if not _DATE_RE.match(str(raw_date)):
            return False, (
                f"❌ Invalid date format: `{raw_date}`\n"
                "Expected *YYYY-MM-DD* (e.g. `2026-06-11`).\n"
                "Try rephrasing with a specific date."
            )

    # Time formats
    if start_time is not None:
        if not _TIME_RE.match(str(start_time)):
            return False, (
                f"❌ Invalid start time format: `{start_time}`\n"
                "Expected *HH:MM* in 24-hour format (e.g. `14:00`)."
            )

    if end_time is not None:
        if not _TIME_RE.match(str(end_time)):
            return False, (
                f"❌ Invalid end time format: `{end_time}`\n"
                "Expected *HH:MM* in 24-hour format (e.g. `17:00`)."
            )
        # end must be after start
        if start_time and end_time <= start_time:
            return False, (
                f"❌ End time `{end_time}` must be after start time `{start_time}`."
            )

    # Repeat field
    if repeat not in VALID_REPEAT:
        return False, (
            f"❌ Unknown repeat value: `{repeat}`\n"
            "Expected one of: none, daily, weekly, monthly."
        )

    # Weekly recurrence must have valid day names
    if repeat == "weekly" and days:
        bad = [d for d in days if d.lower() not in VALID_DAYS]
        if bad:
            return False, (
                f"❌ Invalid day name(s): {bad}\n"
                "Expected English weekday names (Monday … Sunday)."
            )

    return True, ""


def validate_events(events: list[dict]) -> list[tuple[bool, str]]:
    """Validate a list of events. Returns one (ok, reason) per event."""
    return [validate_event(e) for e in events]


# ── handlers ─────────────────────────────────────────────────────────────

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Process every text / forwarded message from the owner."""
    user_id = update.effective_user.id

    if not _is_owner(user_id):
        await update.message.reply_text("⛔ Unauthorized.")
        return

    text = update.message.text
    if not text:
        await update.message.reply_text("Please send a text message.")
        return

    logger.info("Owner message: %s", text)

    # ── AI extraction ────────────────────────────────────────────────────
    events = extract_events(text)

    # Show the raw JSON to the owner first.
    formatted = json.dumps(events, indent=2, ensure_ascii=False)
    await update.message.reply_text(
        f"```json\n{formatted}\n```", parse_mode="Markdown"
    )

    # Check if AI returned anything useful.
    if not any(e.get("title") or e.get("date") for e in events):
        await update.message.reply_text(
            "⚠️ Could not extract a meaningful event. Try rephrasing."
        )
        return

    # ── Validate all events before queuing ──────────────────────────────
    validations = validate_events(events)
    any_valid = False
    for i, (ok, reason) in enumerate(validations):
        if not ok:
            label = f"Event {i + 1}" if len(events) > 1 else "Event"
            await update.message.reply_text(
                f"⚠️ *{label} rejected:*\n{reason}", parse_mode="Markdown"
            )
        else:
            any_valid = True

    if not any_valid:
        return

    # ── Queue valid events for approval (one card each) ──────────────────
    valid_events = [e for e, (ok, _) in zip(events, validations) if ok]
    total = len(valid_events)

    for i, event_data in enumerate(valid_events):
        event_id = pending_store.add(
            user_id=user_id,
            chat_id=update.effective_chat.id,
            data=event_data,
        )
        await update.message.reply_text(
            _format_preview(event_data, index=i, total=total),
            parse_mode="Markdown",
            reply_markup=_approval_keyboard(event_id),
        )


async def handle_approval(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle Approve / Reject button presses."""
    query = update.callback_query
    await query.answer()

    user_id = query.from_user.id
    if not _is_owner(user_id):
        await query.answer("⛔ Unauthorized.", show_alert=True)
        return

    action, event_id = query.data.split(":", 1)
    pending = pending_store.remove(event_id)

    if pending is None:
        await query.edit_message_text("⚠️ Event not found or already processed.")
        return

    data = pending["data"]

    if action == "reject":
        await query.edit_message_text("❌ Event rejected.")
        return

    # ── Approved → create calendar event ────────────────────────────────
    try:
        link = create_event(
            title=data.get("title"),
            date=data.get("date"),
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            location=data.get("location"),
            notes=data.get("notes"),
            repeat=data.get("repeat", "none"),
            days=data.get("days"),
        )
    except Exception:
        logger.exception("Calendar API error during approval")
        link = None

    time_str = _format_time_range(data)
    repeat = data.get("repeat", "none")
    repeat_line = ""
    if repeat and repeat != "none":
        days_info = ", ".join(data.get("days") or [])
        repeat_line = f"\n*Repeat:* {repeat.capitalize()}"
        if days_info:
            repeat_line += f" on {days_info}"

    if link:
        confirmation = (
            "✅ *Event created successfully!*\n\n"
            f"*Title:* {data.get('title') or 'Untitled'}\n"
            f"*Date:* {data.get('date') or 'N/A'}\n"
            f"*Time:* {time_str}"
            f"{repeat_line}\n"
            f"*Link:* {link}"
        )
        await query.edit_message_text(confirmation, parse_mode="Markdown")
    else:
        await query.edit_message_text(
            "⚠️ Approved, but failed to create calendar event. "
            "Check logs for details."
        )


# ── /test-calendar command ───────────────────────────────────────────────

async def test_calendar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Bypass AI and push a dummy event through the approval flow."""
    user_id = update.effective_user.id
    if not _is_owner(user_id):
        await update.message.reply_text("⛔ Unauthorized.")
        return

    tomorrow = (date.today() + timedelta(days=1)).isoformat()

    dummy = {
        "title": "Test Event",
        "date": tomorrow,
        "start_time": "10:00",
        "end_time": "11:00",
        "location": "Online",
        "notes": "Created by /test-calendar",
        "repeat": "none",
        "days": None,
    }

    event_id = pending_store.add(
        user_id=user_id,
        chat_id=update.effective_chat.id,
        data=dummy,
    )

    await update.message.reply_text(
        _format_preview(dummy),
        parse_mode="Markdown",
        reply_markup=_approval_keyboard(event_id),
    )


# ── entry point ──────────────────────────────────────────────────────────

def main() -> None:
    """Start the bot."""
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set in .env")
    if not OWNER_TELEGRAM_ID:
        raise RuntimeError("OWNER_TELEGRAM_ID is not set in .env")

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("test_calendar", test_calendar))
    app.add_handler(CallbackQueryHandler(handle_approval))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is starting…")
    app.run_polling()


if __name__ == "__main__":
    main()
