# tg-scheduler

AI-powered Telegram scheduler that converts natural language messages into Google Calendar events.

## Features

- **Telegram bot interface** — send a plain-text message, get a calendar event
- **Google Calendar integration** — events land directly in your primary calendar
- **Groq-powered event extraction** — uses `llama-3.3-70b-versatile` via Groq API
- **English and Bengali support** — fully bilingual prompts and parsing
- **Multiple event extraction** — one message can produce several events
- **Recurring events** — daily, weekly (specific days), and monthly recurrence
- **Time block support** — specify start *and* end times (e.g. `2pm–5pm`)
- **Approval workflow** — every event is previewed with ✅ / ❌ buttons before creation
- **Owner-only access control** — only the configured Telegram user ID can interact with the bot

## Example Inputs

| Input | Language |
|---|---|
| `Demo class tomorrow at 2pm` | English |
| `Gym every Monday at 7pm` | English (recurring) |
| `Math class tomorrow at 2pm and Physics lab Friday at 10am` | English (multi-event) |
| `Study session tomorrow 2pm-5pm` | English (time block) |
| `আগামীকাল দুপুর ২টায় ডেমো ক্লাস` | Bengali |
| `প্রতি সোমবার রাত ৮টায় ইংরেজি ক্লাস` | Bengali (recurring) |

## Architecture

```
Telegram Message
    │
    ▼
AI Extraction (Groq / Llama 3.3)
    │
    ▼
Validation (date, time, recurrence)
    │
    ▼
Approval Queue (inline keyboard preview)
    │
    ▼
Google Calendar API
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Telegram interface | [python-telegram-bot](https://github.com/python-telegram-bot/python-telegram-bot) ≥ 21.0 |
| AI / LLM | [Groq API](https://console.groq.com/) (`llama-3.3-70b-versatile`) |
| Calendar | [Google Calendar API v3](https://developers.google.com/calendar) |
| Auth | OAuth 2.0 via `google-auth-oauthlib` |
| Config | `python-dotenv` |

## Project Structure

```
tg-scheduler/
├── bot.py              # Telegram handlers, validation, approval flow
├── groq_client.py      # LLM prompt, event extraction, normalisation
├── calendar_client.py  # Google Calendar API integration
├── pending_store.py    # In-memory approval queue
├── config.py           # Environment variable loader
├── test_extraction.py  # Unit tests (no live API calls required)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/tg-scheduler.git
cd tg-scheduler
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your values:

```env
TELEGRAM_BOT_TOKEN=your_bot_token_here     # From @BotFather
GROQ_API_KEY=your_groq_api_key_here        # From console.groq.com
OWNER_TELEGRAM_ID=123456789                # Your Telegram user ID
```

### 5. Set up Google Calendar credentials

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a project and enable the **Google Calendar API**
3. Create an **OAuth 2.0 Desktop** client ID
4. Download the credentials and save as `credentials.json` in the project root
5. On first run the bot will open a browser for OAuth consent — this generates `token.json` automatically

> **Note:** `credentials.json` and `token.json` are gitignored and must never be committed.

### 6. Run the bot

```bash
python bot.py
```

### Running Tests

No API keys required for the test suite — all external calls are mocked.

```bash
python -m pytest test_extraction.py -v
# or
python test_extraction.py
```

## Security Notes

- All secrets are loaded from `.env` via `python-dotenv` — never hardcoded
- `credentials.json` and `token.json` are listed in `.gitignore`
- The bot rejects all messages from users who are not the configured owner

## Disclaimer

This project is a personal learning and portfolio project. It is not intended for production use and is provided as-is without warranty.
