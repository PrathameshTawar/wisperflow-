"""Regression tests for the last-mile safety and security guarantees."""
import base64
import io

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core import safety
from app.core.config import settings
from app.main import app
from app.services import vision_service as vs

client = TestClient(app)
FAKE_GEMINI_KEY = "AIzaSyFAKE_KEY_FOR_TESTS_0123456789"


def _jpeg(size=(320, 240), color=(120, 120, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def gemini_enabled(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_GEMINI_KEY)
    monkeypatch.setattr(settings, "GEMINI_MODEL", "test-model")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


_REAL_HTTPX_CLIENT = httpx.Client


def _mock_gemini(monkeypatch, handler):
    """Route the service's httpx.Client through a mock transport (no network)."""

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_HTTPX_CLIENT(*args, **kwargs)

    monkeypatch.setattr(vs.httpx, "Client", factory)


# ---------- output guard: unit tests ----------

@pytest.mark.parametrize("text", [
    "A door is about 2 meters away.",
    "The shop is 10 m ahead.",
    "Take 3 steps forward.",
    "It is roughly five feet from you.",
    "दरवाज़ा 2 मीटर आगे है।",
    "A wall is a meter away.",
])
def test_guard_blocks_metric_distances(text):
    safe, reasons = safety.enforce_narration_safety(text)
    assert safe == ""
    assert reasons == [safety.BLOCKED_REASON_DISTANCE]


@pytest.mark.parametrize("text", [
    "The path is clear.",
    "It is safe to walk ahead.",
    "There are no obstacles.",
    "Nothing in your way.",
    "रास्ता साफ है।",
])
def test_guard_blocks_false_safety_claims(text):
    safe, reasons = safety.enforce_narration_safety(text)
    assert safe == ""
    assert reasons == [safety.BLOCKED_REASON_SAFETY]


def test_guard_keeps_safe_sentences_and_drops_only_bad_ones():
    safe, reasons = safety.enforce_narration_safety(
        "A door is directly ahead, about 2 meters away. A chair is on your left, very close."
    )
    assert safe == "A chair is on your left, very close."
    assert len(reasons) == 1


@pytest.mark.parametrize("text", [
    "A sign reads Room 12 and Exit 5.",
    "Paracetamol 500mg, expires 08/2027.",
    "A person is on your right, nearby.",
])
def test_guard_does_not_flag_normal_text(text):
    assert safety.enforce_narration_safety(text) == (text, [])


# ---------- VLM path end-to-end (mocked provider) ----------

def test_vlm_narration_is_filtered_before_reaching_user(monkeypatch, gemini_enabled):
    def handler(request: httpx.Request) -> httpx.Response:
        text = "A door is 2 meters ahead. The path is clear. A chair is on your left."
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    _mock_gemini(monkeypatch, handler)
    res = client.post("/api/vision/detect", files={"file": ("f.jpg", _jpeg(), "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["narration"] == "A chair is on your left."
    assert set(data["narration_filtered"]) == {"metric_distance", "false_safety_claim"}
    assert data["vision_engine"] == "test-model"


def test_vlm_narration_that_is_entirely_unsafe_falls_back_to_local(monkeypatch, gemini_enabled):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "It is safe to walk."}]}}]})

    _mock_gemini(monkeypatch, handler)
    data = client.post("/api/vision/detect", files={"file": ("f.jpg", _jpeg(), "image/jpeg")}).json()
    assert "safe to walk" not in data["narration"].lower()
    assert data["vision_engine"] == "yolov8n-local"


# ---------- secret leakage ----------

@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_api_key_never_leaks_on_provider_errors(monkeypatch, gemini_enabled, status):
    def handler(request: httpx.Request) -> httpx.Response:
        # Key must travel in a header, never in the URL (URLs appear in httpx error text and logs).
        assert FAKE_GEMINI_KEY not in str(request.url)
        assert request.headers["x-goog-api-key"] == FAKE_GEMINI_KEY
        return httpx.Response(status, json={"error": "boom"})

    _mock_gemini(monkeypatch, handler)
    res = client.post("/api/vision/detect", files={"file": ("f.jpg", _jpeg(), "image/jpeg")})
    assert res.status_code == 200  # graceful fallback to local engine
    assert FAKE_GEMINI_KEY not in res.text
    assert res.json()["vlm_error"] == f"test-model: HTTP {status}"


def test_api_key_never_leaks_on_timeout(monkeypatch, gemini_enabled):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    _mock_gemini(monkeypatch, handler)
    res = client.post("/api/vision/detect", files={"file": ("f.jpg", _jpeg(), "image/jpeg")})
    assert FAKE_GEMINI_KEY not in res.text
    assert res.json()["vlm_error"] == "test-model: timeout"


def test_status_reports_configured_model_not_a_hardcoded_one(monkeypatch, gemini_enabled):
    assert client.get("/api/vision/status").json()["active_engine"] == "test-model"


# ---------- input validation & limits ----------

def test_invalid_mode_and_language_are_rejected():
    files = {"file": ("f.jpg", _jpeg(), "image/jpeg")}
    assert client.post("/api/vision/detect", files=files, data={"mode": "hack"}).status_code == 422
    assert client.post("/api/vision/detect", files=files, data={"language": "xx"}).status_code == 422


def test_oversized_upload_returns_413(monkeypatch):
    monkeypatch.setattr(settings, "MAX_IMAGE_MB", 1)
    big = b"\xff\xd8" + b"0" * (2 * 1024 * 1024)
    res = client.post("/api/vision/detect", files={"file": ("big.jpg", big, "image/jpeg")})
    assert res.status_code == 413


def test_oversized_base64_returns_413(monkeypatch):
    monkeypatch.setattr(settings, "MAX_IMAGE_MB", 1)
    payload = base64.b64encode(b"0" * (2 * 1024 * 1024)).decode()
    res = client.post("/api/vision/detect-base64", json={"image_base64": payload})
    assert res.status_code == 413


def test_bad_base64_returns_400_not_500():
    res = client.post("/api/vision/detect-base64", json={"image_base64": "***not base64***"})
    assert res.status_code == 400


def test_ocr_confidence_bounds_enforced():
    assert client.post("/api/vision/analyze-ocr-text", json={"raw_text": "x", "confidence": 250}).status_code == 422
    assert client.post("/api/vision/analyze-ocr-text", json={"raw_text": "x" * 20_000}).status_code == 422


def test_server_errors_do_not_echo_exception_text():
    res = client.post("/api/vision/detect", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert res.status_code == 400
    assert res.json()["detail"] == "Invalid or unsupported image."


# ---------- sign service regressions ----------

def test_sign_confidence_is_not_clamped_up_to_threshold():
    from app.services.sign_service import sign_service

    resp = sign_service._recognized_response("YES", confidence=0.97, score_type="heuristic_contour")
    assert resp["confidence"] == 0.96  # upper cap only; no artificial floor


def test_offline_mode_skips_vlm_even_when_key_configured(monkeypatch, gemini_enabled):
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Cloud"}]}}]})

    _mock_gemini(monkeypatch, handler)
    res = client.post(
        "/api/vision/detect-base64",
        json={"image_base64": base64.b64encode(_jpeg()).decode(), "offline_mode": True},
    )
    assert res.status_code == 200
    assert called is False
    assert res.json()["vision_engine"] == "yolov8n-local"


def test_anthropic_vlm_filters_unsafe_text_and_never_leaks_key(monkeypatch):
    fake_ant_key = "sk-ant-fake-key-for-tests-98765"
    monkeypatch.setenv("ANTHROPIC_API_KEY", fake_ant_key)
    monkeypatch.setattr(settings, "ANTHROPIC_MODEL", "claude-test-model")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == fake_ant_key
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "Door is 3 meters ahead. Table is nearby."}]},
        )

    _mock_gemini(monkeypatch, ok_handler)
    res = client.post("/api/vision/detect", files={"file": ("f.jpg", _jpeg(), "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["narration"] == "Table is nearby."
    assert data["narration_filtered"] == [safety.BLOCKED_REASON_DISTANCE]
    assert data["vision_engine"] == "claude-test-model"

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid"})

    _mock_gemini(monkeypatch, err_handler)
    res_err = client.post("/api/vision/detect", files={"file": ("f.jpg", _jpeg(), "image/jpeg")})
    assert res_err.status_code == 200
    assert fake_ant_key not in res_err.text
    assert res_err.json()["vlm_error"] == "claude-test-model: HTTP 401"


def test_vlm_ocr_mode_returns_text(monkeypatch, gemini_enabled):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Paracetamol 500mg Exp 08/2027"}]}}]},
        )

    _mock_gemini(monkeypatch, handler)
    res = client.post(
        "/api/vision/detect",
        files={"file": ("label.jpg", _jpeg(), "image/jpeg")},
        data={"mode": "ocr", "language": "hi"},
    )
    assert res.status_code == 200
    assert "Paracetamol" in res.json()["narration"]


def test_sign_upload_limits_and_bad_image(monkeypatch):
    res_bad = client.post("/api/sign/detect-frame", files={"file": ("bad.jpg", b"not-img", "image/jpeg")})
    assert res_bad.status_code == 400
    monkeypatch.setattr(settings, "MAX_IMAGE_MB", 1)
    big = b"\xff\xd8" + b"0" * (2 * 1024 * 1024)
    assert client.post("/api/sign/detect-frame", files={"file": ("big.jpg", big, "image/jpeg")}).status_code == 413
