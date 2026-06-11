"""Groq LLM client — extracts one or more event details from messages."""

import json
import logging
from datetime import date, timedelta

from groq import Groq

from config import GROQ_API_KEY

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_BASE_SYSTEM_PROMPT = """\
You are a schedule extraction assistant.
Extract ALL events from the user message (Bengali, English, or mixed).
Always return ONLY valid JSON — no explanation, no markdown, no code fences.

TODAY's date is {today}.
TODAY's weekday is {weekday}.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Return a JSON array. Each element is ONE event:

[
  {{
    "title": "string",
    "date": "YYYY-MM-DD or null",
    "start_time": "HH:MM or null",
    "end_time": "HH:MM or null",
    "location": "string or null",
    "notes": "string or null",
    "repeat": "none | daily | weekly | monthly",
    "days": ["Monday", "Tuesday", ...] or null
  }}
]

If only one event is found, still return a single-element array.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATE RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- "date" MUST be an absolute YYYY-MM-DD. Resolve all relative terms:
    today / আজ         → {today}
    tomorrow / আগামীকাল → {tomorrow}
    day after tomorrow / পরশু → {day_after_tomorrow}
- WEEKDAY NAMES (English and Bengali) — ALWAYS resolve to the NEXT
  future occurrence of that weekday. NEVER use today or a past date.
  Today is {weekday}. Compute accordingly:
    Monday / সোমবার
    Tuesday / মঙ্গলবার
    Wednesday / বুধবার
    Thursday / বৃহস্পতিবার
    Friday / শুক্রবার
    Saturday / শনিবার
    Sunday / রবিবার
  If today is Tuesday and user says "Monday", return next Monday's date.
  If today is Tuesday and user says "Sunday", return this coming Sunday.
- If date is truly unknown (e.g. for a recurring event with no start date),
  set "date" to null.
- Never return relative words as the value; always compute YYYY-MM-DD.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TIME RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- All times → 24-hour HH:MM.
- ASSUME AM (daytime) unless the user EXPLICITLY uses one of:
    pm, PM, p.m., evening, night, রাত, সন্ধ্যা, বিকাল (late afternoon ≥17:00)
  Bengali time indicators:
    সকাল  → morning (AM)
    দুপুর → noon/afternoon (use as-is, 12-15 range)
    বিকাল → afternoon/evening → treat as PM if hour < 12 add 12; if ≥ 5pm context add 12
    সন্ধ্যা → evening → PM
    রাত   → night → PM
  Examples:
    "8"          → 08:00  (no AM/PM = assume AM)
    "8am"        → 08:00
    "8pm"        → 20:00
    "14:00"      → 14:00
    "2pm"        → 14:00
    "7pm"        → 19:00
    "noon"       → 12:00
    "সকাল ১০টা" → 10:00
    "দুপুর ২টা"  → 14:00
    "রাত ৮টা"   → 20:00
    "সন্ধ্যা ৬টা"→ 18:00
- TIME RANGES: if the user specifies both start and end, fill both
  "start_time" and "end_time". Examples:
    "2pm-5pm"         → start_time="14:00", end_time="17:00"
    "2pm to 5pm"      → start_time="14:00", end_time="17:00"
    "14:00-17:00"     → start_time="14:00", end_time="17:00"
    "2:30pm–4pm"      → start_time="14:30", end_time="16:00"
  If only a single time is given, put it in "start_time" and set
  "end_time" to null.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RECURRENCE RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Detect keywords: every / প্রতি / প্রতিদিন / প্রতি সপ্তাহ
- "repeat" values: "none" | "daily" | "weekly" | "monthly"
  Default is "none" if no recurrence is mentioned.
- "days": list of full English weekday names (Monday, Tuesday, …) when
  repeat="weekly". Null otherwise.
- Examples:
    "Gym every Monday at 7pm"
      → repeat="weekly", days=["Monday"], start_time="19:00"
    "Class every Sunday and Tuesday at 10am"
      → repeat="weekly", days=["Sunday","Tuesday"], start_time="10:00"
    "Daily standup at 9am"
      → repeat="daily", days=null, start_time="09:00"
- For recurring events with no specific start date, set "date" to null.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MULTIPLE EVENTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
If the message contains multiple events (connected by "and", "এবং",
comma lists, etc.) return one array element per event.
Example:
  "Math class tomorrow at 2pm and Physics lab Friday at 10am"
  → [
      {{"title":"Math class","date":"{tomorrow}","start_time":"14:00",...}},
      {{"title":"Physics lab","date":"<next Friday>","start_time":"10:00",...}}
    ]

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IMPORTANT CONSTRAINTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Return ONLY the raw JSON array. No other text.
- All missing / unknown fields → null (except repeat → "none").
- Never use relative words as field values; always resolve them.
"""

FALLBACK_EVENT: dict = {
    "title": None,
    "date": None,
    "start_time": None,
    "end_time": None,
    "location": None,
    "notes": None,
    "repeat": "none",
    "days": None,
}

client = Groq(api_key=GROQ_API_KEY)

# Weekday name → integer (Monday=0 … Sunday=6), matches date.weekday()
_WEEKDAY_INT = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _next_weekday_date(today: date, weekday_name: str) -> str:
    """Return the next future date for *weekday_name* (never today)."""
    target = _WEEKDAY_INT.get(weekday_name.lower())
    if target is None:
        return today.isoformat()
    days_ahead = (target - today.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7  # always at least 1 day in the future
    return (today + timedelta(days=days_ahead)).isoformat()


def _build_template_vars(today: date) -> dict:
    weekday_names = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    ]
    return {
        "today": today.isoformat(),
        "tomorrow": (today + timedelta(days=1)).isoformat(),
        "day_after_tomorrow": (today + timedelta(days=2)).isoformat(),
        "weekday": weekday_names[today.weekday()],
    }


def _normalize_event(raw: dict) -> dict:
    """Ensure every key exists and coerce obvious issues."""
    event = dict(FALLBACK_EVENT)
    event.update(raw)

    # Back-compat: if old "time" key came back, promote it to start_time
    if event.get("time") and not event.get("start_time"):
        event["start_time"] = event["time"]
    event.pop("time", None)

    # Normalise repeat field
    repeat = (event.get("repeat") or "none").lower()
    if repeat not in ("daily", "weekly", "monthly"):
        repeat = "none"
    event["repeat"] = repeat

    # days must be a list or None
    if event.get("days") is not None and not isinstance(event["days"], list):
        event["days"] = [event["days"]]

    return event


def extract_events(message_text: str) -> list[dict]:
    """Send *message_text* to the LLM and return a list of structured events.

    Always returns a non-empty list. On failure returns a single fallback dict.
    """
    today = date.today()
    vars_ = _build_template_vars(today)
    system_prompt = _BASE_SYSTEM_PROMPT.format(**vars_)

    try:
        chat_completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message_text},
            ],
            temperature=0,
            max_tokens=1024,
        )

        raw = chat_completion.choices[0].message.content.strip()

        # Strip markdown code fences if the model wraps its output.
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[: raw.rfind("```")]
        raw = raw.strip()

        parsed = json.loads(raw)

        # Accept both a bare dict (single event) and a list.
        if isinstance(parsed, dict):
            parsed = [parsed]

        if not isinstance(parsed, list) or len(parsed) == 0:
            raise ValueError("LLM returned non-list or empty list")

        return [_normalize_event(e) for e in parsed]

    except Exception:
        logger.exception("Failed to extract events from message")
        return [dict(FALLBACK_EVENT)]


# Keep a single-event shim for backward compatibility with any tests.
def extract_event(message_text: str) -> dict:
    """Legacy single-event wrapper — returns the first extracted event."""
    return extract_events(message_text)[0]
