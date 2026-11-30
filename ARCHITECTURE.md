# SAHAAY AI — Architecture

## Overview

```mermaid
flowchart LR
    subgraph Browser["Browser (React 19 + TypeScript + Vite)"]
        UI[App UI<br/>Drishti / Samvaad] --> Cam[Camera + Mic<br/>MediaDevices]
        UI --> Speak[Browser TTS<br/>or Sarvam audio]
        UI --> OCR[Tesseract.js<br/>on-device OCR]
    end
    subgraph API["FastAPI backend"]
        R[Routers<br/>vision / sign / speech] --> V[VisionService]
        R --> S[SignService]
        R --> SP[SpeechService]
        V --> G[Safety guard<br/>core/safety.py]
    end
    Cam -- "JPEG / audio (limits + timeouts)" --> R
    V -- optional --> VLM["Gemini / Claude"]
    V --> YOLO[YOLOv8n local]
    SP -- optional --> Sarvam[Sarvam STT/TTS]
    SP --> Whisper[faster-whisper local]
    OCR -- text --> R
```

## Graceful degradation (the core design idea)

Every cloud capability has a local fallback, so the demo keeps working without keys or connectivity:

| Capability | Preferred (key set) | Fallback (no key / failure) |
|---|---|---|
| Scene description | Gemini or Claude vision | YOLOv8n detections, templated narration |
| Speech-to-text | Sarvam `saarika:v2.5` | `faster-whisper` (CPU, int8) |
| Text-to-speech | Sarvam `bulbul:v2` | Browser `speechSynthesis` |
| Label / medicine OCR | VLM | Tesseract.js + regex entity parser |

## Request flow: a Drishti frame

1. Browser captures a frame every ~5.5 s and POSTs it (20 s timeout) to `/api/vision/detect-base64`.
2. `deps.decode_base64_image` enforces the size limit (413) and strict base64 (400).
3. The route runs `VisionService.analyze_frame` in a threadpool.
4. YOLOv8n produces boxes, sectors (left/ahead/right) and a *qualitative* proximity cue from box area.
5. If a VLM key is configured, the frame is described by the VLM (key in header; errors reduced to short codes).
6. `core/safety.enforce_narration_safety` strips metric distances and "path is clear/safe" claims. If nothing remains, the local narration is used.
7. The browser speaks the result, de-duplicated with a cooldown.

## Design decisions

- **Qualitative distance only.** A single camera cannot give trustworthy metric distance, and a wrong number is worse than none for a blind user. The rule is enforced in code, not only in the prompt.
- **Honest scope.** Samvaad is an 8-gesture heuristic demo (OpenCV contours), not ISL recognition; scores are labelled `heuristic_*`, not probabilities.
- **Config in one place.** `core/config.py` owns env parsing, key hygiene (placeholder detection) and limits; services never read keys directly.
- **Privacy by default.** Spoken consent on first launch, withdrawable by voice; without keys nothing leaves the device except calls to the local backend.

## Known limitations / next steps

- Presentation panels live in `apps/web/src/components/` (`ConsentView`, `HomeView`, `DrishtiView`, `SamvaadView`, `ErrorView`, `SettingsSheet`) with UI translations in `i18n.ts`; next step is extracting camera/audio hooks (`useCamera`, `useVisionLoop`, `useVoiceRecorder`) out of `App.tsx`.
- Gesture and currency heuristics need a real-photo evaluation set across lighting and skin tones (see `ml/evaluation/`).
- Add `response_model`s so OpenAPI documents every response shape.
