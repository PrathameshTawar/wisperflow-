import base64
import io
import logging
import os
import re
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image

from app.core.config import settings
from app.core.safety import enforce_narration_safety

logger = logging.getLogger(__name__)

VLM_TIMEOUT_SECONDS = 15.0
VLM_MAX_TOKENS = 180
VLM_MAX_IMAGE_WIDTH = 800
DEFAULT_GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]
DEFAULT_ANTHROPIC_MODELS = ["claude-sonnet-4-5", "claude-3-5-haiku-latest"]

LANG_NAMES = {
    "en": "English",
    "hi": "simple Hindi (Devanagari or easy spoken Hindi)",
    "mr": "simple Marathi",
    "ta": "simple Tamil",
    "te": "simple Telugu",
    "bn": "simple Bengali",
}

VLM_SCENE_PROMPT = """You are Drishti, a voice-first visual assistant for a blind or low-vision user in India.
Look at this camera frame and answer the user's request concisely so it can be read aloud in 1 to 2 short sentences in {lang_name}.

Strict safety & honesty rules:
1. Describe what you clearly see: people, furniture, doors, stairs, signboards, printed labels, vehicles, or general surroundings.
2. Describe positions using ONLY 'on your left', 'directly ahead', or 'on your right'.
3. Describe closeness using ONLY 'very close', 'nearby', or 'far', and frame it as approximate visual cues — NEVER guess distances in meters or feet.
4. NEVER claim a path is 'clear' or 'safe' — you cannot reliably detect potholes, glass doors, or fast-moving hazards.
5. If the image is blurry, too dark, or unreadable, say so honestly instead of guessing.
6. For medicine labels or printed documents: read the visible text first, state clearly if a medicine name, dosage, or expiry date is blurry or unreadable instead of guessing, never give dosage advice or present this as medical verification, and always advise confirming with a pharmacist or caregiver.
{question_line}"""

class VisionService:
    def __init__(self):
        self.model = None
        self._init_model()

    def _init_model(self):
        """Loads lightweight YOLOv8n model (80 COCO classes) for local detection."""
        try:
            import tempfile
            if not os.environ.get("YOLO_CONFIG_DIR"):
                appdata = os.environ.get("APPDATA", "")
                if appdata:
                    cfg_file = Path(appdata) / "Ultralytics" / "settings.json"
                    try:
                        cfg_file.parent.mkdir(parents=True, exist_ok=True)
                        with open(cfg_file, "a", encoding="utf-8"):
                            pass
                    except OSError:
                        os.environ["YOLO_CONFIG_DIR"] = str(Path(tempfile.gettempdir()) / "sahaay_ultralytics")
            from ultralytics import YOLO
            backend_weights = Path(__file__).resolve().parent.parent.parent / "yolov8n.pt"
            model_ref = str(backend_weights) if backend_weights.exists() else "yolov8n.pt"
            self.model = YOLO(model_ref)
            logger.info("Drishti: YOLOv8n model initialized successfully.")
        except Exception as e:
            logger.warning("Drishti: YOLO model unavailable, using VLM/no detections: %s", e)
            self.model = None

    def _get_vlm_provider(self) -> str | None:
        if settings.gemini_key():
            return "gemini"
        if settings.anthropic_key():
            return "anthropic"
        return None

    @staticmethod
    def _active_engine_label(provider: str | None) -> str:
        if provider == "gemini":
            return (os.getenv("GEMINI_MODEL") or settings.GEMINI_MODEL or DEFAULT_GEMINI_MODELS[0]).strip()
        if provider == "anthropic":
            return (os.getenv("ANTHROPIC_MODEL") or settings.ANTHROPIC_MODEL or DEFAULT_ANTHROPIC_MODELS[0]).strip()
        return "yolov8n-local"

    def get_status(self) -> dict[str, Any]:
        vlm = self._get_vlm_provider()
        return {
            "yolo_loaded": self.model is not None,
            "vlm_provider": vlm,
            "active_engine": self._active_engine_label(vlm),
        }

    def decode_image(self, image_bytes: bytes) -> np.ndarray:
        if not image_bytes:
            raise ValueError("Empty image payload.")
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            frame = np.array(image)
            return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise ValueError("Invalid or unsupported image file.") from e

    @staticmethod
    def _safe_error(model_name: str, exc: Exception) -> str:
        """Short, secret-free error label. Never include str(exc): httpx embeds the full request URL."""
        if isinstance(exc, httpx.HTTPStatusError):
            return f"{model_name}: HTTP {exc.response.status_code}"
        if isinstance(exc, httpx.TimeoutException):
            return f"{model_name}: timeout"
        if isinstance(exc, httpx.HTTPError):
            return f"{model_name}: network error"
        return f"{model_name}: {type(exc).__name__}"

    @staticmethod
    def _encode_for_vlm(frame: np.ndarray) -> str | None:
        """Downscale and JPEG-encode a frame for a low-latency VLM call."""
        h, w, _ = frame.shape
        if w > VLM_MAX_IMAGE_WIDTH:
            scale = VLM_MAX_IMAGE_WIDTH / w
            frame = cv2.resize(frame, (VLM_MAX_IMAGE_WIDTH, int(h * scale)))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

    @staticmethod
    def _build_prompt(question: str | None, language: str, mode: str) -> str:
        lang_name = LANG_NAMES.get(language, "English")
        if mode == "ocr" and not question:
            q_line = "User wants you to read visible text, medicine labels, dosage, expiry date, or signboards clearly."
        elif question:
            q_line = f'User\'s spoken question: "{question.strip()}"'
        else:
            q_line = "User wants to know what is currently in front of the camera."
        return VLM_SCENE_PROMPT.format(lang_name=lang_name, question_line=q_line)

    @staticmethod
    def _call_gemini(client: httpx.Client, api_key: str, model_name: str, prompt: str, b64_img: str) -> str:
        # The key goes in a header, never the URL: URLs end up in exception messages and logs.
        resp = client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
            headers={"x-goog-api-key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": VLM_MAX_TOKENS},
            },
        )
        resp.raise_for_status()
        candidates = resp.json().get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return " ".join(p.get("text", "") for p in parts).strip()

    @staticmethod
    def _call_anthropic(client: httpx.Client, api_key: str, model_name: str, prompt: str, b64_img: str) -> str:
        resp = client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": model_name,
                "max_tokens": VLM_MAX_TOKENS,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_img}},
                        {"type": "text", "text": prompt},
                    ],
                }],
            },
        )
        resp.raise_for_status()
        blocks = resp.json().get("content") or []
        return " ".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

    def _describe_with_vlm(
        self,
        frame: np.ndarray,
        question: str | None = None,
        language: str = "en",
        mode: str = "scene",
    ) -> dict[str, Any] | None:
        """Call Gemini or Claude Vision if configured. Returns {text, engine[, error]} or None."""
        provider = self._get_vlm_provider()
        if not provider:
            return None

        b64_img = self._encode_for_vlm(frame)
        if b64_img is None:
            return None
        prompt = self._build_prompt(question, language, mode)

        if provider == "gemini":
            api_key, call = settings.gemini_key() or "", self._call_gemini
            override, defaults = (os.getenv("GEMINI_MODEL") or settings.GEMINI_MODEL), DEFAULT_GEMINI_MODELS
        else:
            api_key, call = settings.anthropic_key() or "", self._call_anthropic
            override, defaults = (os.getenv("ANTHROPIC_MODEL") or settings.ANTHROPIC_MODEL), DEFAULT_ANTHROPIC_MODELS
        models_to_try = [override.strip()] if override and override.strip() else defaults

        last_err: str | None = None
        with httpx.Client(timeout=VLM_TIMEOUT_SECONDS) as client:
            for model_name in models_to_try:
                try:
                    text = call(client, api_key, model_name, prompt, b64_img)
                    if text:
                        return {"text": text, "engine": model_name}
                except Exception as exc:
                    last_err = self._safe_error(model_name, exc)
                    logger.warning("Drishti %s VLM failed: %s", provider, last_err)
        return {"text": "", "engine": "yolov8n-local", "error": last_err}

    def analyze_frame(
        self,
        image_bytes: bytes,
        mode: str = "scene",
        question: str | None = None,
        language: str = "en",
        offline_mode: bool = False,
    ) -> dict[str, Any]:
        """
        Analyze a camera frame using VLM (Gemini/Claude when API key configured) + YOLOv8n boxes,
        or local YOLOv8n (80 COCO classes) fallback.
        """
        frame = self.decode_image(image_bytes)
        height, width, _ = frame.shape
        detections: list[dict[str, Any]] = []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        is_dark = mean_brightness < 40.0

        # 1. Experimental Currency mode
        if mode == "currency":
            currency_result = self.detect_currency(frame)
            if currency_result:
                detections.append(currency_result)
            narration = self._generate_narration(detections, mode="currency", is_dark=is_dark)
            return {
                "detections": detections,
                "obstacle_alert": False,
                "proximity_score": 0.0,
                "narration": narration,
                "vision_engine": "experimental-hsv-heuristic",
                "is_dark": is_dark,
                "dimensions": {"width": width, "height": height}
            }

        # 2. Fast local YOLOv8n detection (for bounding box overlay & sonar proximity)
        if self.model is not None:
            try:
                results = self.model(frame, conf=0.28, verbose=False)[0]
                for box in results.boxes:
                    cls_id = int(box.cls[0].item())
                    label = self.model.names[cls_id]
                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                    obj_width = x2 - x1
                    obj_height = y2 - y1
                    area_ratio = (obj_width * obj_height) / (width * height)
                    center_x = (x1 + x2) / 2

                    if center_x < width * 0.33:
                        position = "on your left"
                        sector = "left"
                    elif center_x > width * 0.67:
                        position = "on your right"
                        sector = "right"
                    else:
                        position = "directly ahead"
                        sector = "center"

                    if area_ratio > 0.25:
                        proximity = "very close"
                        is_obstacle = True
                    elif area_ratio > 0.10:
                        proximity = "nearby"
                        is_obstacle = True
                    else:
                        proximity = "far"
                        is_obstacle = False

                    detections.append({
                        "label": label,
                        "confidence": round(confidence, 2),
                        "bbox": [x1, y1, x2, y2],
                        "position": position,
                        "sector": sector,
                        "proximity": proximity,
                        "is_obstacle": is_obstacle,
                        "area_ratio": round(area_ratio, 3)
                    })

                detections.sort(key=lambda d: (d["area_ratio"], d["confidence"]), reverse=True)
            except Exception:
                logger.exception("YOLO inference error")

        # 3. Try Vision-Language Model (full scene, signboard & question answering) if API key present
        vlm_res = None if offline_mode else self._describe_with_vlm(frame, question=question, language=language, mode=mode)
        vlm_error = None
        narration_filtered: list[str] = []
        if vlm_res and vlm_res.get("text"):
            # Enforce the "no metric distances / no 'path is clear'" rule in code, not just in the prompt.
            narration, narration_filtered = enforce_narration_safety(vlm_res["text"])
            vision_engine = vlm_res["engine"]
            if not narration:
                narration = self._generate_narration(detections, mode="scene", is_dark=is_dark)
                vision_engine = "yolov8n-local"
        else:
            if vlm_res and vlm_res.get("error"):
                vlm_error = vlm_res["error"]
            narration = self._generate_narration(detections, mode="scene", is_dark=is_dark)
            vision_engine = "yolov8n-local"

        # 4. Proximity score (0.0 = far/none, 1.0 = very close)
        max_proximity_score = 0.0
        if detections:
            obstacle_areas = [d["area_ratio"] for d in detections if d.get("is_obstacle")]
            if obstacle_areas:
                max_proximity_score = min(1.0, max(obstacle_areas) * 3.0)

        return {
            "detections": detections,
            "obstacle_alert": any(d.get("is_obstacle") and d.get("proximity") == "very close" for d in detections),
            "proximity_score": round(max_proximity_score, 2),
            "proximity_experimental": True,
            "proximity_note": "Experimental size-based visual cue only; never a physical distance measurement or mobility guarantee.",
            "narration": narration,
            "vision_engine": vision_engine,
            "vlm_error": vlm_error,
            "narration_filtered": narration_filtered,
            "is_dark": is_dark,
            "dimensions": {"width": width, "height": height}
        }

    def detect_currency(self, frame: np.ndarray) -> dict[str, Any] | None:
        """
        EXPERIMENTAL color-heuristic Indian Rupee (INR) estimator.
        Requires a rectangular note-shaped edge contour (aspect ratio ~1.6-2.8)
        and internal print detail so solid walls or colored shirts do not trigger.
        """
        h, w, _ = frame.shape
        frame_area = float(h * w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=2)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        note_box = None
        best_area = 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if area < frame_area * 0.05:
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.03 * peri, True)
            if 4 <= len(approx) <= 6:
                bx, by, bw, bh = cv2.boundingRect(c)
                if bw > 0 and bh > 0:
                    ratio = max(bw, bh) / float(min(bw, bh))
                    if 1.6 <= ratio <= 2.8 and area > best_area:
                        best_area = area
                        note_box = (bx, by, bw, bh)

        if not note_box:
            return None

        bx, by, bw, bh = note_box
        roi = frame[by:by + bh, bx:bx + bw]
        # Require printed ink detail inside the rectangle
        if float(cv2.Laplacian(gray[by:by + bh, bx:bx + bw], cv2.CV_64F).var()) < 25.0:
            return None

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h_mean = float(np.mean(hsv[:, :, 0]))
        s_mean = float(np.mean(hsv[:, :, 1]))
        v_mean = float(np.mean(hsv[:, :, 2]))

        detected_note = None
        if 40 <= h_mean <= 85 and 25 <= s_mean <= 115:
            detected_note = "₹500 Indian Rupee Note (Experimental Guess)"
        elif 12 <= h_mean <= 28 and s_mean > 100:
            detected_note = "₹200 Indian Rupee Note (Experimental Guess)"
        elif 120 <= h_mean <= 155 and 30 <= s_mean <= 130:
            detected_note = "₹100 Indian Rupee Note (Experimental Guess)"
        elif 90 <= h_mean <= 118 and s_mean > 75:
            detected_note = "₹50 Indian Rupee Note (Experimental Guess)"
        elif 29 <= h_mean <= 45 and s_mean > 85:
            detected_note = "₹20 Indian Rupee Note (Experimental Guess)"
        elif 5 <= h_mean <= 15 and 50 <= s_mean <= 140 and v_mean < 145:
            detected_note = "₹10 Indian Rupee Note (Experimental Guess)"

        if detected_note:
            return {
                "label": detected_note,
                "confidence": 0.65,
                "bbox": [bx, by, bx + bw, by + bh],
                "position": "directly ahead",
                "sector": "center",
                "proximity": "very close",
                "is_obstacle": False,
                "is_currency": True,
                "experimental": True,
                "area_ratio": round(float(bw * bh) / frame_area, 3)
            }
        return None

    def analyze_document_text(self, raw_text: str, ocr_confidence: float | None = None) -> dict[str, Any]:
        """
        Extracts medical and document entities from OCR text without guessing unclear fields.
        Reads raw extracted text first, then highlights detected fields with uncertainty warnings.
        """
        lines = [line.strip() for line in raw_text.split("\n") if line.strip()]
        alnum_count = sum(ch.isalnum() for ch in raw_text)
        low_confidence = ocr_confidence is not None and ocr_confidence < 45.0
        is_unclear = (alnum_count < 3) or low_confidence

        expiry_match = re.search(
            r'(exp(?:iry)?\.?|use by|best before)[:.\s]*([0-9]{1,2}[\/\-\.][0-9]{2,4})',
            raw_text,
            re.IGNORECASE,
        )
        mfg_match = re.search(
            r'(mfg\.?|mfd\.?)[:.\s]*([0-9]{1,2}[\/\-\.][0-9]{2,4})',
            raw_text,
            re.IGNORECASE,
        )
        dosage_match = re.search(
            r'([0-9]+(?:\.[0-9]+)?\s*(?:mg|ml|mcg|g|tablets?|capsules?))',
            raw_text,
            re.IGNORECASE,
        )
        price_match = re.search(r'(?:rs\.?|inr|mrp\.?|₹)\s*([0-9]+(?:\.[0-9]{1,2})?)', raw_text, re.IGNORECASE)
        warning_match = re.search(r'(caution|warning|schedule [a-z]|keep out of reach).*', raw_text, re.IGNORECASE)

        entities: dict[str, str] = {}
        if not is_unclear:
            if expiry_match:
                entities["expiry"] = expiry_match.group(0)
            if mfg_match:
                entities["mfg"] = mfg_match.group(0)
            if dosage_match:
                entities["dosage"] = dosage_match.group(0)
            if price_match:
                entities["price"] = f"₹{price_match.group(1)}"
            if warning_match:
                entities["warning"] = warning_match.group(0)

        preview = " ".join(lines[:4])[:220] if lines else ""
        has_medical_cues = bool(
            entities.get("dosage")
            or entities.get("expiry")
            or entities.get("warning")
            or re.search(r'\b(tablet|capsule|syrup|medicine|rx|paracetamol|dose|pharma)\b', raw_text, re.IGNORECASE)
        )

        if is_unclear:
            speech_summary = (
                "The label text is unclear or blurry. Move closer in brighter light, hold steady, "
                "and say try again. Do not guess or use unclear text for medical verification."
            )
            if preview:
                speech_summary = f"Unclear partial text: {preview}. " + speech_summary
        else:
            parts = [f"Text read: {preview}."]
            if "dosage" in entities:
                parts.append(f"Dosage text: {entities['dosage']}.")
            elif has_medical_cues:
                parts.append("Dosage was not clearly detected.")
            if "expiry" in entities:
                parts.append(f"Expiry text: {entities['expiry']}.")
            elif has_medical_cues:
                parts.append("Expiry date was not clearly detected.")
            if "warning" in entities:
                parts.append(f"Warning text: {entities['warning']}.")
            if "price" in entities:
                parts.append(f"Price text: {entities['price']}.")

            if ocr_confidence is not None and ocr_confidence < 70.0:
                parts.append("Some characters had moderate OCR confidence; verify important details carefully.")
            if has_medical_cues:
                parts.append("Always confirm dosage and expiry with a pharmacist or caregiver.")
            parts.append("Assistive reading only, not a medical verification tool.")
            speech_summary = " ".join(parts)

        return {
            "full_text": raw_text,
            "lines": lines,
            "entities": entities,
            "unclear": is_unclear,
            "ocr_confidence": round(float(ocr_confidence), 1) if ocr_confidence is not None else None,
            "is_medical_verification": False,
            "medical_disclaimer": "Assistive reading only — always confirm with a pharmacist or caregiver.",
            "speech_summary": speech_summary
        }

    def _generate_narration(self, detections: list[dict[str, Any]], mode: str = "scene", is_dark: bool = False) -> str:
        if mode == "currency":
            if detections:
                return f"Experimental color guess: this may be a {detections[0]['label'].replace(' (Experimental Guess)', '')}. Please verify by touch."
            return "Could not match a note color. This currency check is experimental—please verify by touch."

        if not detections:
            if is_dark:
                return "It is quite dark, and the local detector cannot recognize any objects right now."
            return "I don't recognize any of the 80 standard objects in front of the camera right now."

        descriptions = []
        for d in detections[:4]:
            label = d["label"]
            pos = d["position"]
            if d["proximity"] == "very close":
                descriptions.append(f"a {label} {pos}, appearing very close by size")
            elif d["proximity"] == "nearby":
                descriptions.append(f"a {label} {pos}, appearing nearby")
            else:
                descriptions.append(f"a {label} {pos}, appearing far")

        if len(descriptions) == 1:
            text = f"I see {descriptions[0]}."
        elif len(descriptions) == 2:
            text = f"I see {descriptions[0]} and {descriptions[1]}."
        else:
            text = "I see " + ", ".join(descriptions[:-1]) + f", and {descriptions[-1]}."

        if is_dark:
            text += " Note: lighting is dim."
        return text

vision_service = VisionService()
