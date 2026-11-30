import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

# Load backend/.env or project root .env if present
_backend_dir = Path(__file__).resolve().parent.parent.parent
load_dotenv(_backend_dir / ".env")
load_dotenv(_backend_dir.parent / ".env")

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://localhost:5173",
    "https://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]

_PLACEHOLDER_SUFFIX = "_api_key_here"


def _parse_cors_origins() -> list[str]:
    raw = (os.getenv("CORS_ORIGINS") or "").strip()
    if not raw:
        return DEFAULT_CORS_ORIGINS
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return origins or DEFAULT_CORS_ORIGINS


def _clean_key(value: str | None) -> str | None:
    """Return a usable API key, or None for empty / `.env.example` placeholder values."""
    key = (value or "").strip()
    if not key or (key.startswith("your_") and key.endswith(_PLACEHOLDER_SUFFIX)):
        return None
    return key


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


class Settings(BaseModel):
    PROJECT_NAME: str = "SAHAAY AI"
    VERSION: str = "0.2.0"
    API_V1_PREFIX: str = "/api"
    CORS_ORIGINS: list[str] = _parse_cors_origins()

    # Provider keys (never logged, never returned to clients)
    SARVAM_API_KEY: str | None = os.getenv("SARVAM_API_KEY")
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY")

    # Model overrides: set in .env so a deprecated model never breaks a demo
    GEMINI_MODEL: str | None = os.getenv("GEMINI_MODEL")
    ANTHROPIC_MODEL: str | None = os.getenv("ANTHROPIC_MODEL")
    WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "base")

    # Request limits (protect the server from oversized uploads)
    MAX_IMAGE_MB: int = _int_env("MAX_IMAGE_MB", 8)
    MAX_AUDIO_MB: int = _int_env("MAX_AUDIO_MB", 10)
    MAX_AUDIO_SECONDS: int = _int_env("MAX_AUDIO_SECONDS", 60)

    @property
    def max_image_bytes(self) -> int:
        return self.MAX_IMAGE_MB * 1024 * 1024

    @property
    def max_audio_bytes(self) -> int:
        return self.MAX_AUDIO_MB * 1024 * 1024

    def gemini_key(self) -> str | None:
        return _clean_key(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or self.GEMINI_API_KEY)

    def anthropic_key(self) -> str | None:
        return _clean_key(os.getenv("ANTHROPIC_API_KEY") or self.ANTHROPIC_API_KEY)

    def sarvam_key(self) -> str | None:
        return _clean_key(os.getenv("SARVAM_API_KEY") or self.SARVAM_API_KEY)


settings = Settings()
