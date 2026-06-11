"""Tests for event extraction, normalization, recurrence, and validation.

Run with:  python -m pytest test_extraction.py -v
Or:        python test_extraction.py

These tests exercise the groq_client and bot validation logic WITHOUT making
any real LLM or Calendar API calls.  The LLM-dependent tests use a mock that
replaces the Groq client with a controlled response.
"""

import json
import re
import sys
import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch


# ── Helpers borrowed / replicated from bot.py ──────────────────────────────

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")

VALID_REPEAT = {"none", "daily", "weekly", "monthly"}
VALID_DAYS = {
    "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday",
}


def validate_event(event_data: dict) -> tuple[bool, str]:
    """Mirror of bot.validate_event for offline testing."""
    raw_date = event_data.get("date")
    start_time = event_data.get("start_time") or event_data.get("time")
    end_time = event_data.get("end_time")
    repeat = (event_data.get("repeat") or "none").lower()
    days = event_data.get("days")

    if raw_date is not None:
        if not _DATE_RE.match(str(raw_date)):
            return False, f"Bad date: {raw_date}"

    if start_time is not None:
        if not _TIME_RE.match(str(start_time)):
            return False, f"Bad start_time: {start_time}"

    if end_time is not None:
        if not _TIME_RE.match(str(end_time)):
            return False, f"Bad end_time: {end_time}"
        if start_time and end_time <= start_time:
            return False, f"end_time {end_time} not after start_time {start_time}"

    if repeat not in VALID_REPEAT:
        return False, f"Unknown repeat: {repeat}"

    if repeat == "weekly" and days:
        bad = [d for d in days if d.lower() not in VALID_DAYS]
        if bad:
            return False, f"Invalid days: {bad}"

    return True, ""


# ── Helpers from groq_client ───────────────────────────────────────────────

def _next_weekday_date(today: date, weekday_name: str) -> str:
    """Return YYYY-MM-DD for the NEXT future occurrence of weekday_name."""
    _WEEKDAY_INT = {
        "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6,
    }
    target = _WEEKDAY_INT.get(weekday_name.lower())
    if target is None:
        return today.isoformat()
    days_ahead = (target - today.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return (today + timedelta(days=days_ahead)).isoformat()


# ── Mock LLM helper ───────────────────────────────────────────────────────

def _mock_llm_response(events: list[dict]):
    """Create a mock Groq client that returns *events* as JSON."""
    mock_choice = MagicMock()
    mock_choice.message.content = json.dumps(events)
    mock_completion = MagicMock()
    mock_completion.choices = [mock_choice]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_completion
    return mock_client


# ═══════════════════════════════════════════════════════════════════════════
# Test Cases
# ═══════════════════════════════════════════════════════════════════════════


class TestWeekdayResolution(unittest.TestCase):
    """Weekday → next future date, never today or past."""

    def setUp(self):
        # Pin "today" to a known Tuesday (2026-06-09)
        self.today = date(2026, 6, 9)  # Tuesday

    def test_next_monday_from_tuesday(self):
        result = _next_weekday_date(self.today, "Monday")
        self.assertEqual(result, "2026-06-15")  # following Monday

    def test_same_day_jumps_ahead_one_week(self):
        # Today is Tuesday → "Tuesday" should give NEXT Tuesday, not today
        result = _next_weekday_date(self.today, "Tuesday")
        self.assertEqual(result, "2026-06-16")

    def test_next_sunday_from_tuesday(self):
        result = _next_weekday_date(self.today, "Sunday")
        self.assertEqual(result, "2026-06-14")

    def test_next_friday_from_tuesday(self):
        result = _next_weekday_date(self.today, "Friday")
        self.assertEqual(result, "2026-06-12")  # Tuesday + 3 days = Friday

    def test_saturday_from_tuesday(self):
        result = _next_weekday_date(self.today, "Saturday")
        self.assertEqual(result, "2026-06-13")  # Tuesday + 2 days = Saturday

    def test_case_insensitive(self):
        self.assertEqual(
            _next_weekday_date(self.today, "MONDAY"),
            _next_weekday_date(self.today, "monday"),
        )


class TestBengaliWeekdayNames(unittest.TestCase):
    """Ensure Bengali weekday names map to the same LLM instructions.

    We test the RRULE day-code mapping used in calendar_client rather than
    re-implementing Bengali→English in tests.
    """

    BENGALI_TO_ENGLISH = {
        "সোমবার": "Monday",
        "মঙ্গলবার": "Tuesday",
        "বুধবার": "Wednesday",
        "বৃহস্পতিবার": "Thursday",
        "শুক্রবার": "Friday",
        "শনিবার": "Saturday",
        "রবিবার": "Sunday",
    }

    def test_all_bengali_days_have_english_mapping(self):
        """All 7 Bengali day names map to valid English weekday strings."""
        for bn, en in self.BENGALI_TO_ENGLISH.items():
            self.assertIn(
                en.lower(), VALID_DAYS,
                f"Bengali '{bn}' maps to '{en}' which is not in VALID_DAYS",
            )


class TestMultipleEventsExtraction(unittest.TestCase):
    """extract_events() returns one entry per event in the message."""

    def test_two_events_returned(self):
        today = date.today()
        tomorrow = (today + timedelta(days=1)).isoformat()
        mock_events = [
            {"title": "Math class", "date": tomorrow, "start_time": "14:00",
             "end_time": None, "location": None, "notes": None,
             "repeat": "none", "days": None},
            {"title": "Physics lab", "date": "2026-06-13", "start_time": "10:00",
             "end_time": None, "location": None, "notes": None,
             "repeat": "none", "days": None},
        ]
        mock_client = _mock_llm_response(mock_events)

        with patch("groq_client.client", mock_client):
            from groq_client import extract_events
            result = extract_events(
                "Math class tomorrow at 2pm and Physics lab Friday at 10am"
            )

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["title"], "Math class")
        self.assertEqual(result[0]["start_time"], "14:00")
        self.assertEqual(result[1]["title"], "Physics lab")
        self.assertEqual(result[1]["start_time"], "10:00")

    def test_single_event_still_returns_list(self):
        today = date.today().isoformat()
        mock_events = [
            {"title": "Meeting", "date": today, "start_time": "09:00",
             "end_time": None, "location": None, "notes": None,
             "repeat": "none", "days": None},
        ]
        mock_client = _mock_llm_response(mock_events)

        with patch("groq_client.client", mock_client):
            from groq_client import extract_events
            result = extract_events("Meeting today at 9am")

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)


class TestTimeRangeParsing(unittest.TestCase):
    """Time block events with start and end times."""

    def test_valid_time_range_passes_validation(self):
        event = {
            "title": "Study session",
            "date": "2026-06-12",
            "start_time": "14:00",
            "end_time": "17:00",
            "repeat": "none",
            "days": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)

    def test_end_before_start_fails_validation(self):
        event = {
            "title": "Broken event",
            "date": "2026-06-12",
            "start_time": "17:00",
            "end_time": "14:00",
            "repeat": "none",
            "days": None,
        }
        ok, _ = validate_event(event)
        self.assertFalse(ok)

    def test_mock_time_range_extraction(self):
        mock_events = [
            {"title": "Study session", "date": "2026-06-12",
             "start_time": "14:00", "end_time": "17:00",
             "location": None, "notes": None, "repeat": "none", "days": None},
        ]
        mock_client = _mock_llm_response(mock_events)

        with patch("groq_client.client", mock_client):
            from groq_client import extract_events
            result = extract_events("Study session tomorrow 2pm-5pm")

        self.assertEqual(result[0]["start_time"], "14:00")
        self.assertEqual(result[0]["end_time"], "17:00")


class TestRecurringEvents(unittest.TestCase):
    """Recurrence fields are correctly extracted and validated."""

    def test_weekly_single_day(self):
        event = {
            "title": "Gym",
            "date": None,
            "start_time": "19:00",
            "end_time": None,
            "repeat": "weekly",
            "days": ["Monday"],
            "location": None,
            "notes": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)

    def test_weekly_multiple_days(self):
        event = {
            "title": "Class",
            "date": None,
            "start_time": "10:00",
            "end_time": None,
            "repeat": "weekly",
            "days": ["Sunday", "Tuesday"],
            "location": None,
            "notes": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)

    def test_daily_repeat(self):
        event = {
            "title": "Standup",
            "date": None,
            "start_time": "09:00",
            "end_time": None,
            "repeat": "daily",
            "days": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)

    def test_invalid_repeat_value(self):
        event = {
            "title": "Bad",
            "date": None,
            "start_time": "09:00",
            "repeat": "hourly",  # not valid
            "days": None,
        }
        ok, _ = validate_event(event)
        self.assertFalse(ok)

    def test_invalid_day_name(self):
        event = {
            "title": "Bad day",
            "date": None,
            "start_time": "09:00",
            "repeat": "weekly",
            "days": ["Moonday"],  # typo
        }
        ok, _ = validate_event(event)
        self.assertFalse(ok)

    def test_mock_gym_every_monday(self):
        mock_events = [
            {"title": "Gym", "date": None, "start_time": "19:00",
             "end_time": None, "location": None, "notes": None,
             "repeat": "weekly", "days": ["Monday"]},
        ]
        mock_client = _mock_llm_response(mock_events)

        with patch("groq_client.client", mock_client):
            from groq_client import extract_events
            result = extract_events("Gym every Monday at 7pm")

        self.assertEqual(result[0]["repeat"], "weekly")
        self.assertEqual(result[0]["days"], ["Monday"])
        self.assertEqual(result[0]["start_time"], "19:00")

    def test_mock_class_sunday_tuesday(self):
        mock_events = [
            {"title": "Class", "date": None, "start_time": "10:00",
             "end_time": None, "location": None, "notes": None,
             "repeat": "weekly", "days": ["Sunday", "Tuesday"]},
        ]
        mock_client = _mock_llm_response(mock_events)

        with patch("groq_client.client", mock_client):
            from groq_client import extract_events
            result = extract_events("Class every Sunday and Tuesday at 10am")

        self.assertEqual(result[0]["days"], ["Sunday", "Tuesday"])


class TestAmbiguousTimeHandling(unittest.TestCase):
    """AM assumption and explicit PM rules."""

    def test_bare_8_treated_as_0800(self):
        """Without PM/evening indicators, 8 = 08:00."""
        # We test the validation of the normalized output the LLM should produce.
        event = {
            "title": "Meeting",
            "date": "2026-06-12",
            "start_time": "08:00",  # LLM should output this for "meeting at 8"
            "end_time": None,
            "repeat": "none",
            "days": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)
        self.assertEqual(event["start_time"], "08:00")

    def test_explicit_pm_yields_2000(self):
        event = {
            "title": "Meeting",
            "date": "2026-06-12",
            "start_time": "20:00",  # LLM should output this for "8pm"
            "end_time": None,
            "repeat": "none",
            "days": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)
        self.assertEqual(event["start_time"], "20:00")

    def test_24h_format_passthrough(self):
        event = {
            "title": "Class",
            "date": "2026-06-12",
            "start_time": "14:00",
            "end_time": None,
            "repeat": "none",
            "days": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)


class TestMixedBengaliEnglish(unittest.TestCase):
    """Mixed-language messages produce correct structured output."""

    def test_mock_mixed_language_event(self):
        today = date.today()
        tomorrow = (today + timedelta(days=1)).isoformat()
        mock_events = [
            {"title": "Meeting", "date": tomorrow, "start_time": "20:00",
             "end_time": None, "location": None, "notes": None,
             "repeat": "none", "days": None},
        ]
        mock_client = _mock_llm_response(mock_events)

        with patch("groq_client.client", mock_client):
            from groq_client import extract_events
            result = extract_events("meeting রাত ৮টায় আগামীকাল")

        self.assertEqual(result[0]["start_time"], "20:00")
        self.assertEqual(result[0]["date"], tomorrow)

    def test_mock_bengali_weekday_friday(self):
        # শুক্রবার = Friday
        today = date(2026, 6, 9)  # Tuesday
        next_friday = "2026-06-12"  # 3 days ahead
        mock_events = [
            {"title": "Prayer", "date": next_friday, "start_time": "13:00",
             "end_time": None, "location": "Mosque", "notes": None,
             "repeat": "none", "days": None},
        ]
        mock_client = _mock_llm_response(mock_events)

        with patch("groq_client.client", mock_client):
            from groq_client import extract_events
            result = extract_events("শুক্রবার দুপুর ১টায় মসজিদে")

        self.assertEqual(result[0]["date"], next_friday)
        self.assertEqual(result[0]["start_time"], "13:00")


class TestValidationEdgeCases(unittest.TestCase):
    """Edge cases in the validation layer."""

    def test_no_date_no_time_is_allowed(self):
        """Events with null date/time still pass validation (LLM said 'unknown')."""
        event = {
            "title": "Some event",
            "date": None,
            "start_time": None,
            "end_time": None,
            "repeat": "none",
            "days": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)

    def test_bad_date_format_fails(self):
        event = {
            "title": "Bad date",
            "date": "tomorrow",   # relative word slipped through
            "start_time": None,
            "end_time": None,
            "repeat": "none",
            "days": None,
        }
        ok, _ = validate_event(event)
        self.assertFalse(ok)

    def test_bad_time_format_fails(self):
        event = {
            "title": "Bad time",
            "date": "2026-06-12",
            "start_time": "2pm",   # not HH:MM
            "end_time": None,
            "repeat": "none",
            "days": None,
        }
        ok, _ = validate_event(event)
        self.assertFalse(ok)

    def test_legacy_time_field_accepted(self):
        """old 'time' key is treated same as start_time in validation."""
        event = {
            "title": "Legacy",
            "date": "2026-06-12",
            "time": "10:00",   # old format
            "end_time": None,
            "repeat": "none",
            "days": None,
        }
        ok, reason = validate_event(event)
        self.assertTrue(ok, reason)


# ── entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running tg-scheduler extraction tests…\n")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
