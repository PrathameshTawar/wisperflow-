import logging

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.deps import decode_base64_image, read_limited
from app.core.config import settings
from app.services.sign_service import sign_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/sign", tags=["Samvaad Gesture Demo"])


class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float


class SignPredictRequest(BaseModel):
    landmarks: list[LandmarkPoint] = Field(max_length=100)


class Base64SignRequest(BaseModel):
    image_base64: str = Field(min_length=1)


class GestureSequenceRequest(BaseModel):
    gestures: list[str] = Field(max_length=50)


async def _predict_image(image_bytes: bytes) -> dict:
    try:
        return await run_in_threadpool(sign_service.predict_from_image, image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image.") from exc
    except Exception as exc:
        logger.exception("Gesture detection failed")
        raise HTTPException(status_code=500, detail="Gesture detection failed.") from exc


@router.post("/predict")
def predict_sign(request: SignPredictRequest):
    """Gesture-to-speech demo: map 21 hand landmark points to 8 sample gestures."""
    lm_list = [{"x": p.x, "y": p.y, "z": p.z} for p in request.landmarks]
    return sign_service.predict_from_landmarks(lm_list)


@router.post("/detect-frame-base64")
async def detect_sign_base64(payload: Base64SignRequest):
    """Gesture-to-speech demo: detect 1 of 8 sample hand poses from a base64 camera frame."""
    raw_bytes = decode_base64_image(payload.image_base64, settings.max_image_bytes)
    return await _predict_image(raw_bytes)


@router.post("/detect-frame")
async def detect_sign_file(file: UploadFile = File(...)):
    """Gesture-to-speech demo: detect sample hand gesture from an uploaded image file."""
    contents = await read_limited(file, settings.max_image_bytes)
    return await _predict_image(contents)


@router.post("/sequence-sentence")
def compose_sentence(payload: GestureSequenceRequest):
    """Assemble sample gesture sequence into a bilingual phrase."""
    return sign_service.assemble_sentence(payload.gestures)


@router.get("/vocabulary")
def get_vocabulary():
    """Retrieve the 8 sample gestures supported by the gesture-to-speech demo."""
    return sign_service.vocabulary
