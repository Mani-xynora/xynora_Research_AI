# AI Research Employee

A production-ready AI research system that searches the web, analyzes uploaded documents, and generates professional reports.

## Features

- **Web Search** — Query Tavily and get structured results
- **Document Upload** — Upload PDF/DOCX files with text extraction
- **Unified Search** — Search both the web and uploaded documents
- **Report Generation** — Multi-agent pipeline (search → analyze → fact-check → write → review)
- **Export** — Download reports as PDF or Markdown
- **Chat** — Context-aware Q&A using your documents
- **Preferences** — Key-value store for user settings

## Requirements

- Python 3.12+
- Tavily API key (https://tavily.com)
- Gemini API key (https://aistudio.google.com/app/apikey)

## Quick Start

```bash
# Clone and enter the project
cd researcher_agnet

# Create virtual environment
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/Mac: source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env with your Tavily and Gemini API keys

# Start the API server
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for interactive API documentation.

## Docker

```bash
docker-compose up --build
```

## Project Structure

```
researcher_agnet/
├── app/                     # FastAPI application
│   ├── main.py              # Entry point with middleware & exception handlers
│   ├── config.py            # App settings
│   ├── database.py          # Async SQLAlchemy (aiosqlite)
│   ├── exceptions.py        # Custom exception classes & handlers
│   ├── logging_config.py    # Structured logging with request IDs
│   ├── middleware.py         # Request ID middleware
│   ├── models/
│   │   ├── db_models.py     # SQLAlchemy ORM models
│   │   └── schemas.py       # Pydantic request/response schemas
│   ├── routers/
│   │   ├── search.py        # Web / document / combined search
│   │   ├── documents.py     # Upload / list / delete documents
│   │   ├── reports.py       # Generate / list / export reports
│   │   ├── chat.py          # Context-aware chat
│   │   └── preferences.py   # Key-value preference store
│   └── services/
│       ├── document_service.py  # File processing & extraction
│       ├── search_service.py    # Search orchestration
│       ├── report_service.py    # Report generation pipeline
│       └── export_service.py    # PDF / Markdown export
├── agents/                  # Multi-agent pipeline
├── tools/                   # Web search, LLM, PDF generation
├── config/                  # YAML configuration
├── tests/                   # pytest test suite
├── data/                    # SQLite database (auto-created)
├── uploads/                 # Uploaded files
├── output/                  # Exported reports
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## API Endpoints

### Search
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/search/web?q=...` | Search the web |
| GET | `/api/search/documents?q=...` | Search uploaded documents |
| GET | `/api/search/combined?q=...` | Search both sources |

### Documents
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/documents/upload` | Upload PDF/DOCX |
| GET | `/api/documents` | List all documents |
| GET | `/api/documents/{id}` | Get document metadata |
| DELETE | `/api/documents/{id}` | Delete a document |

### Reports
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/reports/generate` | Generate a research report |
| GET | `/api/reports` | List reports (paginated) |
| GET | `/api/reports/{id}` | Get report with full content |
| GET | `/api/reports/{id}/export/pdf` | Download as PDF |
| GET | `/api/reports/{id}/export/markdown` | Download as Markdown |

### Chat
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/chat` | Chat with document context |

### Preferences
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/preferences` | List all preferences |
| GET | `/api/preferences/{key}` | Get a preference |
| PUT | `/api/preferences/{key}` | Create or update |
| DELETE | `/api/preferences/{key}` | Delete a preference |

### System
| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/` | API info |

## Configuration

Edit `config/settings.yaml` to tune search, LLM, and report defaults.
See `.env.example` for all environment variables.

### Environment Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `TAVILY_API_KEY` | Yes | Web search via Tavily |
| `GEMINI_API_KEY` | Yes | Gemini LLM (via the `google-genai` SDK) |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | For Google login | Google OAuth 2.0 |
| `PASSWORD_RESET_SECRET` | Yes | Signs password-reset tokens and the OAuth state cookie |
| `APP_URL` | For Google login | Public URL of the app; must be HTTPS in production |
| `CORS_ORIGINS` | No | Comma-separated allowed browser origins |
| `MAX_UPLOAD_SIZE_MB` | No | Maximum upload size (default `50`) |

### Google OAuth Setup

1. Create OAuth 2.0 credentials (Web application) in the
   [Google Cloud Console](https://console.cloud.google.com).
2. Add the authorized redirect URI: `{APP_URL}/api/auth/google/callback`.
3. Set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `APP_URL` in `.env`.
4. Google requires the redirect URI to match exactly and rejects non-localhost
   HTTP redirect URIs, so `APP_URL` must be HTTPS in production. The scheme also
   controls the `Secure` flag on auth cookies.

### Gemini Setup

1. Get an API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Set `GEMINI_API_KEY` in `.env`.
3. The default model is `gemini-3.5-flash-lite` (see `config/settings.yaml`).

### Production Security Notes

- Never commit `.env`; it contains real API keys and secrets. Use `.env.example`
  as a template and keep it in place.
- Set a strong `PASSWORD_RESET_SECRET` (and optionally a dedicated
  `SESSION_SECRET` for OAuth state signing).
- Serve over HTTPS so auth cookies carry the `Secure` flag; use
  `COOKIE_SECURE=true` if TLS terminates at a reverse proxy.
- Restrict `CORS_ORIGINS` to your real frontend origin(s).
- The app uses file-based SQLite by default; for multi-instance deployments use
  a shared/managed database.

## Development

```bash
# Run tests
pytest -v

# Run with hot reload
uvicorn app.main:app --reload --port 8000
```

## CLI Usage

The project also includes a CLI for ad-hoc research:

```bash
python main.py "What are the latest advances in LLM agents?"
python main.py --analyze "Your research topic"
python main.py --analyze --pdf --author "Your Name" "Research topic"
```

## License

MIT
