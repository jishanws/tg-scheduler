"""Google Calendar client — creates events from extracted schedule data."""

import logging
import os
from datetime import datetime, timedelta

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/calendar"]

# Paths relative to project root.
_DIR = os.path.dirname(os.path.abspath(__file__))
CREDENTIALS_FILE = os.path.join(_DIR, "credentials.json")
TOKEN_FILE = os.path.join(_DIR, "token.json")

# Recurrence weekday codes used by RFC 5545 / Google Calendar RRULE
_RRULE_DAY = {
    "monday": "MO", "tuesday": "TU", "wednesday": "WE", "thursday": "TH",
    "friday": "FR", "saturday": "SA", "sunday": "SU",
}


def _get_calendar_service():
    """Authenticate and return a Google Calendar API service object.

    On first run, opens a browser for OAuth consent and saves the
    refresh token to *token.json* so subsequent runs are headless.
    """
    creds = None

    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CREDENTIALS_FILE):
                raise FileNotFoundError(
                    f"Missing {CREDENTIALS_FILE}. Download it from Google Cloud Console."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)

        with open(TOKEN_FILE, "w") as token:
            token.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


def _build_rrule(repeat: str, days: list[str] | None) -> str | None:
    """Build an RFC 5545 RRULE string or return None for non-recurring events."""
    repeat = (repeat or "none").lower()
    if repeat == "none":
        return None
    if repeat == "daily":
        return "RRULE:FREQ=DAILY"
    if repeat == "weekly":
        if days:
            day_codes = ",".join(
                _RRULE_DAY.get(d.lower(), d[:2].upper()) for d in days
            )
            return f"RRULE:FREQ=WEEKLY;BYDAY={day_codes}"
        return "RRULE:FREQ=WEEKLY"
    if repeat == "monthly":
        return "RRULE:FREQ=MONTHLY"
    return None


def create_event(
    title: str | None,
    date: str | None,
    time: str | None = None,          # legacy single-time param
    location: str | None = None,
    notes: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    repeat: str = "none",
    days: list[str] | None = None,
) -> str | None:
    """Create a Google Calendar event and return its HTML link.

    Supports:
    - Single time (``start_time``), auto end = start + 1 hour.
    - Time range (``start_time`` + ``end_time``).
    - Recurring events via ``repeat`` / ``days``.
    - Legacy ``time`` parameter mapped to ``start_time`` for backward compat.

    Returns ``None`` on any failure so the bot can degrade gracefully.
    """
    try:
        # Back-compat: old callers pass `time=` instead of `start_time=`.
        if time and not start_time:
            start_time = time

        # ── Resolve start datetime ────────────────────────────────────────
        if not date:
            if repeat == "none":
                logger.warning("No date provided; skipping calendar event.")
                return None
            # Recurring with no start → use today as anchor.
            from datetime import date as _date
            date = _date.today().isoformat()

        if start_time:
            start_dt = datetime.fromisoformat(f"{date}T{start_time}")
        else:
            start_dt = datetime.fromisoformat(date)

        # ── Resolve end datetime ─────────────────────────────────────────
        if end_time:
            end_dt = datetime.fromisoformat(f"{date}T{end_time}")
            # Guard: end must be after start (e.g. overnight edge case)
            if end_dt <= start_dt:
                end_dt = start_dt + timedelta(hours=1)
        else:
            end_dt = start_dt + timedelta(hours=1)

        # ── Build event body ─────────────────────────────────────────────
        event_body: dict = {
            "summary": title or "Untitled Event",
            "start": {
                "dateTime": start_dt.isoformat(),
                "timeZone": "Asia/Dhaka",
            },
            "end": {
                "dateTime": end_dt.isoformat(),
                "timeZone": "Asia/Dhaka",
            },
        }

        if location:
            event_body["location"] = location
        if notes:
            event_body["description"] = notes

        # ── Recurrence ───────────────────────────────────────────────────
        rrule = _build_rrule(repeat, days)
        if rrule:
            event_body["recurrence"] = [rrule]

        # ── Insert into primary calendar ─────────────────────────────────
        service = _get_calendar_service()
        created = (
            service.events()
            .insert(calendarId="primary", body=event_body)
            .execute()
        )

        link = created.get("htmlLink")
        logger.info("Calendar event created: %s", link)
        return link

    except Exception:
        logger.exception("Failed to create Google Calendar event")
        return None
