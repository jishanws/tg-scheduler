"""In-memory pending event store with approval workflow."""

import uuid
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# { event_id: { "user_id": int, "chat_id": int, "data": dict } }
_pending: dict[str, dict] = {}


def add(user_id: int, chat_id: int, data: dict) -> str:
    """Queue a single event for approval. Returns a unique event ID."""
    event_id = uuid.uuid4().hex[:12]
    _pending[event_id] = {
        "user_id": user_id,
        "chat_id": chat_id,
        "data": data,
    }
    logger.info("Pending event %s stored for user %s", event_id, user_id)
    return event_id


def add_many(user_id: int, chat_id: int, events: list[dict]) -> list[str]:
    """Queue multiple events for approval. Returns list of event IDs."""
    return [add(user_id=user_id, chat_id=chat_id, data=e) for e in events]


def get(event_id: str) -> Optional[dict]:
    """Retrieve a pending event by ID, or None if not found."""
    return _pending.get(event_id)


def remove(event_id: str) -> Optional[dict]:
    """Remove and return a pending event, or None if not found."""
    return _pending.pop(event_id, None)
