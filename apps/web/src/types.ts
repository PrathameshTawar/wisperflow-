export interface HealthData {
  status: string;
  app: string;
  version: string;
  timestamp: string;
  services: {
    api: string;
    drishti_vision: string;
    samvaad_sign: string;
    whisper_speech?: string;
  };
}

export interface Detection {
  label: string;
  confidence: number;
  bbox: [number, number, number, number];
  position: string;
  sector: string;
  proximity: string;
  is_obstacle: boolean;
  is_currency?: boolean;
}

export interface VisionResponse {
  detections: Detection[];
  obstacle_alert: boolean;
  proximity_score?: number;
  proximity_experimental?: boolean;
  proximity_note?: string;
  narration: string;
  vision_engine?: string;
  vlm_error?: string | null;
  narration_filtered?: string[];
  dimensions: { width: number; height: number };
}

export interface OCREntities {
  dosage?: string;
  expiry?: string;
  mfg?: string;
  price?: string;
  warning?: string;
}

export interface OCRResponse {
  full_text: string;
  lines: string[];
  entities: OCREntities;
  unclear?: boolean;
  ocr_confidence?: number | null;
  is_medical_verification?: boolean;
  medical_disclaimer?: string;
  speech_summary: string;
}

export interface SignPrediction {
  recognized: boolean;
  gesture: string;
  confidence: number;
  score_type?: string;
  threshold?: number;
  phrase_en: string;
  phrase_hi: string;
  category: string;
  description: string;
  message?: string;
  bbox?: [number, number, number, number];
  fingers_detected?: number;
}
