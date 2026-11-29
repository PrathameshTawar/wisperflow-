import pytest

from app.core.config import settings

_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "SARVAM_API_KEY")


@pytest.fixture(autouse=True)
def hermetic_provider_config(monkeypatch):
    """Tests must never call real cloud providers, even if a developer has keys in backend/.env."""
    for name in _KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for attr in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "SARVAM_API_KEY", "GEMINI_MODEL", "ANTHROPIC_MODEL"):
        monkeypatch.setattr(settings, attr, None)
