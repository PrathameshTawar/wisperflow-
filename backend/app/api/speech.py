import logging
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.deps import read_limited
from app.core.config import settings
from app.services.speech_service import speech_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/speech", tags=["SAHAAY Speech (Sarvam & Whisper)"])


class TTSRequest(BaseModel):
    text: str = Field(max_length=2000)
    lang: str = Field(default="hi-IN", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    speaker: str = Field(default="anushka", pattern=r"^[a-zA-Z]{3,20}$")


@router.get("/status")
def get_speech_status():
    """Return status and readiness of Sarvam AI & faster-whisper speech engines."""
    return speech_service.get_status()


@router.post("/transcribe")
async def transcribe_speech(
    file: UploadFile = File(...),
    language: str | None = Form(None, pattern=r"^([a-z]{2}(-[A-Z]{2})?|auto|unknown)$"),
    engine: Literal["auto", "sarvam", "whisper"] = Form("auto"),
):
    """
    Transcribe recorded microphone audio (webm/ogg/wav/mp4) using Sarvam AI (saarika:v2.5)
    when SARVAM_API_KEY is set, with automatic fallback to local faster-whisper.
    """
    audio_bytes = await read_limited(file, settings.max_audio_bytes)
    try:
        return await run_in_threadpool(speech_service.transcribe_audio, audio_bytes, language=language, engine=engine)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid or unreadable audio.") from exc
    except Exception as exc:
        logger.exception("Speech transcription failed")
        raise HTTPException(status_code=500, detail="Speech transcription failed.") from exc


@router.post("/tts")
async def synthesize_speech(payload: TTSRequest):
    """
    Generate natural Indian-language speech via Sarvam AI Bulbul v2 (speaker: anushka).
    Returns audio_b64=None and provider='browser-fallback' if SARVAM_API_KEY is unset.
    """
    return await run_in_threadpool(
        speech_service.synthesize_speech, text=payload.text, lang=payload.lang, speaker=payload.speaker
    )
