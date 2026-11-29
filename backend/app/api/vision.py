import logging
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.deps import decode_base64_image, read_limited
from app.core.config import settings
from app.services.vision_service import vision_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/vision", tags=["Drishti Vision"])

VisionMode = Literal["scene", "ocr", "currency"]
Language = Literal["en", "hi", "mr", "ta", "te", "bn"]


class Base64ImageRequest(BaseModel):
    image_base64: str = Field(min_length=1)
    mode: VisionMode = "scene"
    question: str | None = Field(default=None, max_length=500)
    language: Language = "en"
    offline_mode: bool = False


class OCRTextRequest(BaseModel):
    raw_text: str = Field(max_length=10_000)
    confidence: float | None = Field(default=None, ge=0, le=100)


async def _analyze(
    image_bytes: bytes,
    mode: str,
    question: str | None,
    language: str,
    offline_mode: bool = False,
) -> dict:
    """Run CPU/network-bound analysis off the event loop so one slow request cannot freeze the server."""
    try:
        return await run_in_threadpool(
            vision_service.analyze_frame,
            image_bytes,
            mode=mode,
            question=question,
            language=language,
            offline_mode=offline_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image.") from exc
    except Exception as exc:
        logger.exception("Vision analysis failed")
        raise HTTPException(status_code=500, detail="Image analysis failed.") from exc


@router.get("/status")
def get_vision_status():
    """Return active vision engine (Gemini/Claude VLM or local YOLOv8n fallback)."""
    return vision_service.get_status()


@router.post("/detect")
async def detect_from_upload(
    file: UploadFile = File(...),
    mode: VisionMode = Form("scene"),
    question: str | None = Form(None, max_length=500),
    language: Language = Form("en"),
    offline_mode: bool = Form(False),
):
    """Analyze an uploaded camera image for scene description, objects, or experimental currency."""
    contents = await read_limited(file, settings.max_image_bytes)
    return await _analyze(contents, mode, question, language, offline_mode=offline_mode)


@router.post("/detect-base64")
async def detect_from_base64(payload: Base64ImageRequest):
    """Analyze a base64 encoded video frame from the web client."""
    raw_bytes = decode_base64_image(payload.image_base64, settings.max_image_bytes)
    return await _analyze(
        raw_bytes,
        payload.mode,
        payload.question,
        payload.language,
        offline_mode=payload.offline_mode,
    )


@router.post("/analyze-ocr-text")
def analyze_ocr(payload: OCRTextRequest):
    """Analyze OCR text from documents or medicine labels and extract critical entities."""
    return vision_service.analyze_document_text(payload.raw_text, ocr_confidence=payload.confidence)
