"""Speech pipeline tests that need no model download (fake Whisper, mocked Sarvam)."""
import io
import types
import wave

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services import speech_service as ss

client = TestClient(app)


def _wav(seconds: float, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(int(sr * seconds), dtype=np.int16).tobytes())
    return buf.getvalue()


class FakeWhisper:
    def transcribe(self, audio, **kwargs):
        segments = [types.SimpleNamespace(text=" namaste "), types.SimpleNamespace(text="  ")]
        info = types.SimpleNamespace(language="hi", language_probability=0.91, duration=len(audio) / 16000)
        return segments, info


@pytest.fixture
def fake_whisper(monkeypatch):
    monkeypatch.setattr(ss.speech_service, "model", FakeWhisper())
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setattr(settings, "SARVAM_API_KEY", None)


def test_local_transcription_path_with_fake_model(fake_whisper):
    res = client.post(
        "/api/speech/transcribe",
        files={"file": ("a.wav", _wav(1.0), "audio/wav")},
        data={"language": "hi", "engine": "whisper"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["text"] == "namaste"
    assert data["language"] == "hi"
    assert data["duration"] == 1.0


def test_audio_longer_than_limit_is_rejected(monkeypatch, fake_whisper):
    monkeypatch.setattr(settings, "MAX_AUDIO_SECONDS", 1)
    res = client.post(
        "/api/speech/transcribe",
        files={"file": ("long.wav", _wav(3.0), "audio/wav")},
        data={"engine": "whisper"},
    )
    assert res.status_code == 400
    assert res.json()["detail"] == "Invalid or unreadable audio."


def test_oversized_audio_upload_returns_413(monkeypatch):
    monkeypatch.setattr(settings, "MAX_AUDIO_MB", 1)
    res = client.post(
        "/api/speech/transcribe",
        files={"file": ("big.wav", b"0" * (2 * 1024 * 1024), "audio/wav")},
    )
    assert res.status_code == 413


def test_invalid_engine_and_language_rejected():
    files = {"file": ("a.wav", _wav(0.2), "audio/wav")}
    assert client.post("/api/speech/transcribe", files=files, data={"engine": "evil"}).status_code == 422
    assert client.post("/api/speech/transcribe", files=files, data={"language": "../../etc"}).status_code == 422


def test_sarvam_failure_falls_back_to_whisper_without_leaking_key(monkeypatch, fake_whisper):
    secret = "sarvam-secret-key-123"
    monkeypatch.setenv("SARVAM_API_KEY", secret)

    real_client = httpx.Client

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda req: httpx.Response(503, json={"error": "down"}))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(ss.httpx, "Client", factory)
    res = client.post("/api/speech/transcribe", files={"file": ("a.wav", _wav(1.0), "audio/wav")}, data={"engine": "auto"})
    assert res.status_code == 200
    assert res.json()["engine"].startswith("faster-whisper")
    assert secret not in res.text


def test_sarvam_stt_does_not_fabricate_confidence(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "k")
    real_client = httpx.Client

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(
            lambda req: httpx.Response(200, json={"transcript": "नमस्ते", "language_code": "hi-IN"})
        )
        return real_client(*args, **kwargs)

    monkeypatch.setattr(ss.httpx, "Client", factory)
    res = client.post("/api/speech/transcribe", files={"file": ("a.wav", _wav(1.0), "audio/wav")}, data={"engine": "sarvam"})
    data = res.json()
    assert data["text"] == "नमस्ते"
    assert data["language"] == "hi"
    assert data["language_probability"] is None and data["duration"] is None


def test_tts_input_validation():
    assert client.post("/api/speech/tts", json={"text": "x" * 5000}).status_code == 422
    assert client.post("/api/speech/tts", json={"text": "hi", "speaker": "bad speaker!"}).status_code == 422
    assert client.post("/api/speech/tts", json={"text": "hi", "lang": "not-a-lang"}).status_code == 422
