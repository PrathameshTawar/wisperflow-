import React, { useState, useEffect, useRef, useCallback } from 'react';
import { 
  Eye, 
  HandMetal, 
  Mic, 
  MicOff, 
  Volume2, 
  RefreshCw, 
  CheckCircle2, 
  Languages, 
  Sparkles, 
  Maximize2, 
  SunMoon, 
  Layers, 
  ArrowRight,
  Camera,
  CameraOff,
  AlertTriangle,
  Upload,
  Play,
  RotateCcw,
  Smartphone,
  SwitchCamera,
  FileText,
  Radio,
  Pill,
  Trash2
} from 'lucide-react';
import './App.css';

interface HealthData {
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

interface Detection {
  label: string;
  confidence: number;
  bbox: [number, number, number, number];
  position: string;
  sector: string;
  proximity: string;
  is_obstacle: boolean;
  is_currency?: boolean;
}

interface VisionResponse {
  detections: Detection[];
  obstacle_alert: boolean;
  proximity_score?: number;
  narration: string;
  vision_engine?: string;
  vlm_error?: string | null;
  dimensions: { width: number; height: number };
}

interface OCREntities {
  dosage?: string;
  expiry?: string;
  mfg?: string;
  price?: string;
  warning?: string;
}

interface OCRResponse {
  full_text: string;
  lines: string[];
  entities: OCREntities;
  unclear?: boolean;
  ocr_confidence?: number | null;
  is_medical_verification?: boolean;
  medical_disclaimer?: string;
  speech_summary: string;
}

interface SignPrediction {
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

const LANGUAGES = [
  { code: 'en', label: 'English', native: 'English', speechCode: 'en-IN' },
  { code: 'hi', label: 'Hindi', native: 'हिन्दी', speechCode: 'hi-IN' },
  { code: 'ta', label: 'Tamil', native: 'தமிழ்', speechCode: 'ta-IN' },
  { code: 'te', label: 'Telugu', native: 'తెలుగు', speechCode: 'te-IN' },
  { code: 'bn', label: 'Bengali', native: 'বাংলা', speechCode: 'bn-IN' },
  { code: 'mr', label: 'Marathi', native: 'मराठी', speechCode: 'mr-IN' },
];

const CONSENT_STORAGE_KEY = 'sahaay_consent_v1';

const CONSENT_SPOKEN_EN =
  'Notice: SAHAAY AI is an assistance tool only and never replaces a white cane, guide dog, or mobility training. When a cloud AI key is enabled, captured camera frames and voice audio are sent to Google, Anthropic, or Sarvam servers. Tap Yes, I Agree or say Yes to continue.';

const CONSENT_SPOKEN_HI =
  'सूचना: सहाय एआई केवल एक सहायक टूल है और सफेद छड़ी या गाइड डॉग की जगह नहीं ले सकता। क्लाउड एआई सक्रिय होने पर कैमरा और आवाज़ का डेटा बाहरी सर्वर पर भेजा जाता है। जारी रखने के लिए हाँ बोलें या Agree दबाएँ।';

const readInitialConsent = (): boolean => {
  try {
    return localStorage.getItem(CONSENT_STORAGE_KEY) === 'accepted';
  } catch {
    return false;
  }
};

export function App() {
  const [hasConsented, setHasConsented] = useState<boolean>(readInitialConsent);
  const [showConsentModal, setShowConsentModal] = useState<boolean>(() => !readInitialConsent());
  const hasConsentedRef = useRef(hasConsented);
  const pendingConsentActionRef = useRef<(() => void) | null>(null);
  const consentAutoSpokenRef = useRef(false);

  useEffect(() => {
    hasConsentedRef.current = hasConsented;
  }, [hasConsented]);

  const [activeTab, setActiveTab] = useState<'overview' | 'drishti' | 'samvaad'>('overview');
  const [health, setHealth] = useState<HealthData | null>(null);
  const [healthStatus, setHealthStatus] = useState<'loading' | 'online' | 'offline'>('loading');
  const [latency, setLatency] = useState<number | null>(null);
  const [highContrast, setHighContrast] = useState(false);
  const [largeFont, setLargeFont] = useState(false);
  const [selectedLang, setSelectedLang] = useState('en');
  
  // Voice & Mic State (Sarvam AI + Whisper AI + Browser Web Speech)
  const [micEngine, setMicEngine] = useState<'auto' | 'whisper' | 'browser'>('auto');
  const [sarvamAvailable, setSarvamAvailable] = useState(false);
  const [activeSpeechEngine, setActiveSpeechEngine] = useState<string | null>(null);
  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [voiceTranscript, setVoiceTranscript] = useState('');
  const [detectedSpeechLang, setDetectedSpeechLang] = useState<string | null>(null);
  const [voiceAnnouncement, setVoiceAnnouncement] = useState('Welcome to SAHAAY AI — India’s voice-first accessibility platform.');
  const [micError, setMicError] = useState<string | null>(null);
  const recognitionRef = useRef<any>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const whisperStopTimerRef = useRef<any>(null);
  const currentAudioRef = useRef<HTMLAudioElement | null>(null);
  const isSarvamSpeakingRef = useRef(false);

  // Sonar Proximity Audio
  const [sonarBeepEnabled, setSonarBeepEnabled] = useState(true);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const lastBeepTimeRef = useRef<number>(0);

  // Drishti Vision State
  const [drishtiSubMode, setDrishtiSubMode] = useState<'vision' | 'currency' | 'ocr'>('vision');
  const drishtiSubModeRef = useRef<'vision' | 'currency' | 'ocr'>('vision');
  const [autoVisionSpeak, setAutoVisionSpeak] = useState(true);
  const [vlmProvider, setVlmProvider] = useState<string | null>(null);
  const [visionQuestion, setVisionQuestion] = useState('');
  const [isVisionCameraActive, setIsVisionCameraActive] = useState(false);
  const isVisionCameraActiveRef = useRef(false);
  const [visionFacingMode, setVisionFacingMode] = useState<'user' | 'environment'>('environment');
  const [visionResult, setVisionResult] = useState<VisionResponse | null>(null);
  const [ocrResult, setOcrResult] = useState<OCRResponse | null>(null);
  const [isAnalyzingVision, setIsAnalyzingVision] = useState(false);
  const [visionCameraError, setVisionCameraError] = useState<string | null>(null);
  const [visionActionError, setVisionActionError] = useState<string | null>(null);
  const visionVideoRef = useRef<HTMLVideoElement | null>(null);
  const visionCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const isAnalyzingVisionRef = useRef(false);
  const lastSpokenVisionRef = useRef<{ text: string; time: number }>({ text: '', time: 0 });
  const pendingVisionActionRef = useRef<'none' | 'scene' | 'currency' | 'ocr'>('none');
  const visionQuestionRef = useRef('');
  const selectedLangRef = useRef('en');
  const lastGuidanceRef = useRef<string>('Welcome to SAHAAY AI — India’s voice-first accessibility platform.');
  const lastVisionOpRef = useRef<{ kind: 'scene' | 'currency' | 'ocr'; question?: string; imageSource?: string | File } | null>(null);

  // Samvaad Sign State
  const [isSignCameraActive, setIsSignCameraActive] = useState(false);
  const [signFacingMode, setSignFacingMode] = useState<'user' | 'environment'>('user');
  const [signResult, setSignResult] = useState<SignPrediction | null>(null);
  const [pendingSign, setPendingSign] = useState<SignPrediction | null>(null);
  const pendingSignRef = useRef<SignPrediction | null>(null);
  const [requireSignConfirm, setRequireSignConfirm] = useState(true);
  const requireSignConfirmRef = useRef(true);
  const [gestureSequence, setGestureSequence] = useState<string[]>([]);
  const gestureSequenceRef = useRef<string[]>([]);
  const [composedSentence, setComposedSentence] = useState<{ en: string; hi: string } | null>(null);
  const [isAnalyzingSign, setIsAnalyzingSign] = useState(false);
  const [signCameraError, setSignCameraError] = useState<string | null>(null);
  const [autoSignTrack, setAutoSignTrack] = useState(false);
  const [selectedSimGesture, setSelectedSimGesture] = useState<string>('NAMASTE');
  const signVideoRef = useRef<HTMLVideoElement | null>(null);
  const signCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const signIntervalRef = useRef<any>(null);
  const lastSpokenUnknownSignRef = useRef<number>(0);
  const lastProcessedResultIdxRef = useRef<number>(-1);
  const executeVoiceCommandRef = useRef<(transcript: string) => void>(() => {});

  useEffect(() => {
    visionQuestionRef.current = visionQuestion;
  }, [visionQuestion]);

  useEffect(() => {
    selectedLangRef.current = selectedLang;
  }, [selectedLang]);

  useEffect(() => {
    drishtiSubModeRef.current = drishtiSubMode;
  }, [drishtiSubMode]);

  useEffect(() => {
    isVisionCameraActiveRef.current = isVisionCameraActive;
  }, [isVisionCameraActive]);

  useEffect(() => {
    pendingSignRef.current = pendingSign;
  }, [pendingSign]);

  useEffect(() => {
    requireSignConfirmRef.current = requireSignConfirm;
  }, [requireSignConfirm]);

  // Accessibility Modes
  useEffect(() => {
    if (highContrast) {
      document.body.classList.add('high-contrast');
    } else {
      document.body.classList.remove('high-contrast');
    }
  }, [highContrast]);

  useEffect(() => {
    if (largeFont) {
      document.body.classList.add('large-font');
    } else {
      document.body.classList.remove('large-font');
    }
  }, [largeFont]);

  // Fetch Health Check from Backend
  const fetchSystemStatus = useCallback(async () => {
    const startTime = performance.now();
    try {
      const response = await fetch('/api/health');
      if (response.ok) {
        const data: HealthData = await response.json();
        setHealth(data);
        setHealthStatus('online');
        setLatency(Math.round(performance.now() - startTime));
      } else {
        setHealthStatus('offline');
      }
      const [speechRes, visionRes] = await Promise.all([
        fetch('/api/speech/status'),
        fetch('/api/vision/status')
      ]);
      if (speechRes.ok) {
        const sData = await speechRes.json();
        setSarvamAvailable(Boolean(sData.sarvam_configured));
      }
      if (visionRes.ok) {
        const vData = await visionRes.json();
        setVlmProvider(vData.vlm_provider || null);
      }
    } catch {
      setHealthStatus('offline');
      setHealth(null);
    }
  }, []);

  const checkHealth = () => {
    setHealthStatus('loading');
    void fetchSystemStatus();
  };

  useEffect(() => {
    let cancelled = false;
    const init = async () => {
      if (!cancelled) await fetchSystemStatus();
    };
    void init();
    const interval = setInterval(() => {
      void fetchSystemStatus();
    }, 15000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [fetchSystemStatus]);

  // Web Audio Sonar Proximity Beep Generator for the Blind
  const sonarBeepEnabledRef = useRef(true);
  useEffect(() => {
    sonarBeepEnabledRef.current = sonarBeepEnabled;
  }, [sonarBeepEnabled]);

  const playSonarBeep = useCallback((proximityScore: number) => {
    if (!sonarBeepEnabledRef.current || proximityScore <= 0.05) return;

    try {
      if (!audioCtxRef.current) {
        const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
        audioCtxRef.current = new AudioContextClass();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        ctx.resume();
      }

      const now = performance.now();
      // Frequency: 300Hz (far) to 850Hz (very close)
      const freq = 300 + (proximityScore * 550);
      // Min interval between beeps: 250ms (emergency) to 1200ms (far)
      const minInterval = Math.max(250, 1200 - (proximityScore * 950));

      if (now - lastBeepTimeRef.current >= minInterval) {
        lastBeepTimeRef.current = now;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();

        osc.type = proximityScore > 0.6 ? 'sawtooth' : 'sine';
        osc.frequency.setValueAtTime(freq, ctx.currentTime);

        gain.gain.setValueAtTime(0.15, ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.12);

        osc.connect(gain);
        gain.connect(ctx.destination);

        osc.start();
        osc.stop(ctx.currentTime + 0.12);
      }
    } catch (e) {
      console.warn("Sonar audio unavailable:", e);
    }
  }, []);

  // Voice Readout Helper (Sarvam AI Bulbul Anushka when key set, with Browser TTS fallback)
  const sarvamAvailableRef = useRef(false);
  useEffect(() => {
    sarvamAvailableRef.current = sarvamAvailable;
  }, [sarvamAvailable]);

  const stopAllSpeech = useCallback(() => {
    if (currentAudioRef.current) {
      currentAudioRef.current.pause();
      currentAudioRef.current = null;
    }
    isSarvamSpeakingRef.current = false;
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }, []);

  const speakBrowserFallback = (text: string, speechCode = 'en-IN') => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = speechCode;
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
    }
  };

  const speakText = useCallback(async (text: string, rememberForRepeat = false) => {
    if (!text) return;
    setVoiceAnnouncement(text);
    if (rememberForRepeat) {
      lastGuidanceRef.current = text;
    }

    stopAllSpeech();

    const langConfig = LANGUAGES.find(l => l.code === selectedLangRef.current) || LANGUAGES[0];

    if (sarvamAvailableRef.current) {
      try {
        isSarvamSpeakingRef.current = true;
        const res = await fetch('/api/speech/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text,
            lang: langConfig.speechCode,
            speaker: 'anushka'
          })
        });
        if (res.ok) {
          const data = await res.json();
          if (data.audio_b64) {
            const audio = new Audio(`data:audio/wav;base64,${data.audio_b64}`);
            currentAudioRef.current = audio;
            audio.onended = () => {
              isSarvamSpeakingRef.current = false;
              currentAudioRef.current = null;
            };
            audio.onerror = () => {
              isSarvamSpeakingRef.current = false;
              speakBrowserFallback(text, langConfig.speechCode);
            };
            await audio.play();
            return;
          }
        }
      } catch {
        // Fallback below
      }
      isSarvamSpeakingRef.current = false;
    }

    speakBrowserFallback(text, langConfig.speechCode);
  }, [stopAllSpeech]);

  const speakConsentPrompt = useCallback(() => {
    const promptText =
      selectedLangRef.current === 'hi' ? CONSENT_SPOKEN_HI : CONSENT_SPOKEN_EN;
    void speakText(promptText);
  }, [speakText]);

  const acceptConsent = useCallback(() => {
    hasConsentedRef.current = true;
    setHasConsented(true);
    setShowConsentModal(false);
    try {
      localStorage.setItem(CONSENT_STORAGE_KEY, 'accepted');
    } catch {
      // Ignore storage errors in restricted environments
    }
    const nextAction = pendingConsentActionRef.current;
    pendingConsentActionRef.current = null;
    if (nextAction) {
      nextAction();
    } else {
      void speakText('Consent confirmed. SAHAAY AI is active as an assistance tool only.');
    }
  }, [speakText]);

  useEffect(() => {
    if (hasConsented || consentAutoSpokenRef.current) return;
    consentAutoSpokenRef.current = true;
    const timer = setTimeout(() => {
      speakConsentPrompt();
    }, 350);
    return () => clearTimeout(timer);
  }, [hasConsented, speakConsentPrompt]);

  // Camera Stream Request
  const requestCameraStream = async (facing: 'user' | 'environment') => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("SECURE_CONTEXT_REQUIRED");
    }

    try {
      return await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facing },
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false
      });
    } catch {
      return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
  };

  const captureVideoFrameDataUrl = (video: HTMLVideoElement, quality = 0.85): string | null => {
    if (!video.videoWidth || !video.videoHeight) return null;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', quality);
  };

  const preprocessImageForOCR = (imageSource: string | File): Promise<string | File> => {
    return new Promise((resolve) => {
      const img = new Image();
      let objectUrl: string | null = null;
      img.onload = () => {
        try {
          const targetW = Math.min(1800, Math.max(img.width, 1200));
          const scale = targetW / Math.max(img.width, 1);
          const targetH = Math.round(img.height * scale);
          const canvas = document.createElement('canvas');
          canvas.width = targetW;
          canvas.height = targetH;
          const ctx = canvas.getContext('2d');
          if (!ctx) {
            if (objectUrl) URL.revokeObjectURL(objectUrl);
            resolve(imageSource);
            return;
          }
          ctx.drawImage(img, 0, 0, targetW, targetH);
          const imgData = ctx.getImageData(0, 0, targetW, targetH);
          const d = imgData.data;
          // Lightweight contrast-stretched grayscale to sharpen small printed medicine text
          let minL = 255;
          let maxL = 0;
          for (let i = 0; i < d.length; i += 4) {
            const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
            if (lum < minL) minL = lum;
            if (lum > maxL) maxL = lum;
          }
          const span = Math.max(20, maxL - minL);
          for (let i = 0; i < d.length; i += 4) {
            const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
            const stretched = Math.min(255, Math.max(0, ((lum - minL) * 255) / span));
            d[i] = stretched;
            d[i + 1] = stretched;
            d[i + 2] = stretched;
          }
          ctx.putImageData(imgData, 0, 0);
          const out = canvas.toDataURL('image/png');
          if (objectUrl) URL.revokeObjectURL(objectUrl);
          resolve(out);
        } catch {
          if (objectUrl) URL.revokeObjectURL(objectUrl);
          resolve(imageSource);
        }
      };
      img.onerror = () => {
        if (objectUrl) URL.revokeObjectURL(objectUrl);
        resolve(imageSource);
      };
      if (typeof imageSource === 'string') {
        img.src = imageSource;
      } else {
        objectUrl = URL.createObjectURL(imageSource);
        img.src = objectUrl;
      }
    });
  };

  const captureVisionRef = useRef<(forceSpeak?: boolean, questionOverride?: string) => Promise<void>>(async () => {});
  const runDocumentOcrRef = useRef<(imageSource: string | File) => Promise<void>>(async () => {});

  // Drishti Camera Management
  const beginVisionStream = useCallback(async (facing: 'user' | 'environment') => {
    setVisionCameraError(null);
    setVisionActionError(null);
    try {
      const stream = await requestCameraStream(facing);
      const videoEl = visionVideoRef.current;
      if (videoEl) {
        videoEl.srcObject = stream;
        await videoEl.play();
        isVisionCameraActiveRef.current = true;
        setIsVisionCameraActive(true);

        const pendingAction = pendingVisionActionRef.current;
        if (pendingAction !== 'none') {
          pendingVisionActionRef.current = 'none';
          let attempts = 0;
          const waitAndRun = () => {
            const v = visionVideoRef.current;
            if (!v || !isVisionCameraActiveRef.current) return;
            if (v.videoWidth > 0) {
              if (pendingAction === 'ocr') {
                const frameUrl = captureVideoFrameDataUrl(v, 0.92);
                if (frameUrl) {
                  void runDocumentOcrRef.current(frameUrl);
                } else {
                  speakText('Camera started, but could not capture frame. Say read label to retry.');
                }
              } else {
                void captureVisionRef.current(true);
              }
              return;
            }
            if (attempts++ < 25) {
              setTimeout(waitAndRun, 120);
            } else {
              speakText('Camera started. Point at your subject and say what do you see or read this label.');
            }
          };
          setTimeout(waitAndRun, 150);
        } else {
          speakText('Camera activated for Drishti Vision.');
        }
      } else {
        // Component unmounted before getUserMedia resolved; prevent stream leak
        stream.getTracks().forEach(t => t.stop());
      }
    } catch (err: any) {
      console.error("Camera error:", err);
      pendingVisionActionRef.current = 'none';
      let msg = "Could not access live camera. You can still upload or snap a photo below.";
      if (err.message === "SECURE_CONTEXT_REQUIRED") {
        msg = "Mobile live video stream is blocked by browser security over HTTP. Tap 'Take Phone Camera Photo' below to use your phone's camera directly.";
      } else if (err.name === 'NotAllowedError') {
        msg = "Camera permission was denied. Please allow camera permissions in your browser and say start camera.";
      } else if (err.name === 'NotFoundError') {
        msg = "No camera found. Use 'Take Phone Camera Photo' or 'Upload Image' below.";
      } else if (err.name === 'NotReadableError') {
        msg = "Camera is already in use by another app. Please close other camera apps and try again.";
      }
      setVisionCameraError(msg);
      speakText(msg, true);
    }
  }, [speakText]);

  const startVisionCamera = useCallback(async (facing = visionFacingMode) => {
    if (!hasConsentedRef.current) {
      pendingConsentActionRef.current = () => {
        void beginVisionStream(facing);
      };
      setShowConsentModal(true);
      speakConsentPrompt();
      return;
    }
    await beginVisionStream(facing);
  }, [visionFacingMode, beginVisionStream, speakConsentPrompt]);

  const stopVisionCamera = useCallback((silent = false) => {
    pendingVisionActionRef.current = 'none';
    if (visionVideoRef.current && visionVideoRef.current.srcObject) {
      const stream = visionVideoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(t => t.stop());
      visionVideoRef.current.srcObject = null;
    }
    isVisionCameraActiveRef.current = false;
    setIsVisionCameraActive(false);
    setVisionResult(null);
    if (!silent) speakText('Drishti camera stopped.');
  }, [speakText]);

  const flipVisionCamera = async () => {
    const nextMode = visionFacingMode === 'environment' ? 'user' : 'environment';
    setVisionFacingMode(nextMode);
    stopVisionCamera(true);
    setTimeout(() => startVisionCamera(nextMode), 300);
  };

  // Samvaad Camera Management
  const startSignCamera = async (facing = signFacingMode) => {
    if (!hasConsentedRef.current) {
      pendingConsentActionRef.current = () => {
        void startSignCamera(facing);
      };
      setShowConsentModal(true);
      speakConsentPrompt();
      return;
    }
    setSignCameraError(null);
    try {
      const stream = await requestCameraStream(facing);
      if (signVideoRef.current) {
        signVideoRef.current.srcObject = stream;
        await signVideoRef.current.play();
        setIsSignCameraActive(true);
        speakText('Camera activated for Samvaad gesture demo.');
      } else {
        stream.getTracks().forEach(t => t.stop());
      }
    } catch (err: any) {
      console.error("Sign camera error:", err);
      let msg = "Could not access live camera. Try 'Snap Hand Photo with Phone' or upload a hand photo.";
      if (err.message === "SECURE_CONTEXT_REQUIRED") {
        msg = "Mobile live video is blocked by browser security over HTTP. Tap 'Snap Hand Photo with Phone' below to take a photo directly.";
      } else if (err.name === 'NotAllowedError') {
        msg = "Camera permission was denied. Please allow camera access in your browser and retry.";
      } else if (err.name === 'NotReadableError') {
        msg = "Camera is already in use by another app. Please close other camera apps and retry.";
      }
      setSignCameraError(msg);
      speakText(msg, true);
    }
  };

  const stopSignCamera = useCallback((silent = false) => {
    if (signIntervalRef.current) {
      clearInterval(signIntervalRef.current);
      signIntervalRef.current = null;
    }
    setAutoSignTrack(false);
    if (signVideoRef.current && signVideoRef.current.srcObject) {
      const stream = signVideoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(t => t.stop());
      signVideoRef.current.srcObject = null;
    }
    setIsSignCameraActive(false);
    setSignResult(null);
    setPendingSign(null);
    if (!silent) speakText('Gesture camera stopped.');
  }, [speakText]);

  const withdrawConsent = useCallback(() => {
    stopVisionCamera(true);
    stopSignCamera(true);
    hasConsentedRef.current = false;
    setHasConsented(false);
    setShowConsentModal(true);
    try {
      localStorage.removeItem(CONSENT_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
    void speakText(
      'Consent withdrawn. Cameras stopped and no frames are stored. Tap Yes, I Agree or say Yes if you choose to continue.'
    );
  }, [stopVisionCamera, stopSignCamera, speakText]);

  const flipSignCamera = async () => {
    const nextMode = signFacingMode === 'user' ? 'environment' : 'user';
    setSignFacingMode(nextMode);
    stopSignCamera(true);
    setTimeout(() => startSignCamera(nextMode), 300);
  };

  // Clean tab switcher: stops active camera tracks when leaving a tab to avoid hardware locks
  const switchTab = useCallback((nextTab: 'overview' | 'drishti' | 'samvaad') => {
    if (nextTab !== 'drishti' && isVisionCameraActiveRef.current) {
      stopVisionCamera(true);
    }
    if (nextTab !== 'samvaad' && isSignCameraActive) {
      stopSignCamera(true);
    }
    setActiveTab(nextTab);
  }, [isSignCameraActive, stopVisionCamera, stopSignCamera]);

  // Start Drishti camera automatically after tab mounts if triggered via voice from Overview
  useEffect(() => {
    if (activeTab === 'drishti' && pendingVisionActionRef.current !== 'none' && !isVisionCameraActiveRef.current) {
      void startVisionCamera();
    }
  }, [activeTab, startVisionCamera]);

  const drawVisionBoxes = useCallback((detections: Detection[], origW: number, origH: number) => {
    const canvas = visionCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = canvas.clientWidth;
    canvas.height = canvas.clientHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const scaleX = canvas.width / origW;
    const scaleY = canvas.height / origH;

    detections.forEach(det => {
      const [x1, y1, x2, y2] = det.bbox;
      const rx = x1 * scaleX;
      const ry = y1 * scaleY;
      const rw = (x2 - x1) * scaleX;
      const rh = (y2 - y1) * scaleY;

      ctx.strokeStyle = det.is_obstacle ? '#ef4444' : det.is_currency ? '#10b981' : '#06b6d4';
      ctx.lineWidth = 3;
      ctx.strokeRect(rx, ry, rw, rh);

      ctx.fillStyle = det.is_obstacle ? 'rgba(239, 68, 68, 0.85)' : 'rgba(6, 182, 212, 0.85)';
      const labelText = `${det.label} (${Math.round(det.confidence * 100)}%) • ${det.position}`;
      ctx.font = '14px Inter, sans-serif';
      const textWidth = ctx.measureText(labelText).width;
      ctx.fillRect(rx, Math.max(0, ry - 24), textWidth + 12, 24);

      ctx.fillStyle = '#ffffff';
      ctx.fillText(labelText, rx + 6, Math.max(16, ry - 7));
    });
  }, []);

  // Drishti VLM / YOLO Scene & Experimental Currency Analysis
  const captureAndAnalyzeVision = useCallback(async (forceSpeak = false, questionOverride?: string) => {
    const video = visionVideoRef.current;
    if (!video || !isVisionCameraActiveRef.current || isAnalyzingVisionRef.current) return;
    if (!video.videoWidth) return;

    isAnalyzingVisionRef.current = true;
    setIsAnalyzingVision(true);
    setVisionActionError(null);

    const hiddenCanvas = document.createElement('canvas');
    hiddenCanvas.width = video.videoWidth || 640;
    hiddenCanvas.height = video.videoHeight || 480;
    const ctx = hiddenCanvas.getContext('2d');
    if (!ctx) {
      isAnalyzingVisionRef.current = false;
      setIsAnalyzingVision(false);
      return;
    }

    ctx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
    const base64Data = hiddenCanvas.toDataURL('image/jpeg', 0.8);
    const apiMode = drishtiSubModeRef.current === 'currency' ? 'currency' : 'scene';
    const activeQ = (questionOverride !== undefined ? questionOverride : visionQuestionRef.current).trim() || undefined;
    lastVisionOpRef.current = { kind: apiMode, question: activeQ };

    try {
      const res = await fetch('/api/vision/detect-base64', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_base64: base64Data,
          mode: apiMode,
          question: activeQ,
          language: selectedLangRef.current
        })
      });

      if (res.ok) {
        const data: VisionResponse = await res.json();
        setVisionResult(data);
        drawVisionBoxes(data.detections, hiddenCanvas.width, hiddenCanvas.height);

        if (data.proximity_score) {
          playSonarBeep(data.proximity_score);
        }

        if (data.narration) {
          const now = Date.now();
          const last = lastSpokenVisionRef.current;
          const isSpeaking = isSarvamSpeakingRef.current || ('speechSynthesis' in window && window.speechSynthesis.speaking);
          const changed = data.narration !== last.text;
          const cooldownPassed = now - last.time > 7000;

          if (forceSpeak || (!isSpeaking && (changed || cooldownPassed))) {
            speakText(data.narration, true);
            lastSpokenVisionRef.current = { text: data.narration, time: now };
          }
        }
      } else {
        const errMsg = `Vision service returned status ${res.status}. Please say try again or check the backend server.`;
        setVisionActionError(errMsg);
        if (forceSpeak) speakText(errMsg, true);
      }
    } catch (e) {
      console.error("Vision analysis failed", e);
      const errMsg = "Could not reach the Drishti server. Check that the backend is running, then say try again.";
      setVisionActionError(errMsg);
      if (forceSpeak) speakText(errMsg, true);
    } finally {
      isAnalyzingVisionRef.current = false;
      setIsAnalyzingVision(false);
    }
  }, [drawVisionBoxes, speakText, playSonarBeep]);

  useEffect(() => {
    captureVisionRef.current = captureAndAnalyzeVision;
  }, [captureAndAnalyzeVision]);

  // Automatic Continuous See & Speak Loop when Drishti Camera is Active
  useEffect(() => {
    if (!isVisionCameraActive || !autoVisionSpeak || drishtiSubMode === 'ocr') return;

    const initialTimer = setTimeout(() => {
      void captureAndAnalyzeVision(true);
    }, 600);

    const interval = setInterval(() => {
      void captureAndAnalyzeVision(false);
    }, 5500);

    return () => {
      clearTimeout(initialTimer);
      clearInterval(interval);
    };
  }, [isVisionCameraActive, autoVisionSpeak, drishtiSubMode, captureAndAnalyzeVision]);

  // Document & Medicine Reader: uses VLM when configured, or local Tesseract.js OCR fallback
  const runDocumentOCR = useCallback(async (imageSource: string | File) => {
    setIsAnalyzingVision(true);
    setVisionActionError(null);
    setOcrResult(null);
    lastVisionOpRef.current = { kind: 'ocr', imageSource };
    speakText("Scanning label text. Please hold steady...");

    try {
      if (vlmProvider) {
        let res: Response;
        if (typeof imageSource === 'string') {
          res = await fetch('/api/vision/detect-base64', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_base64: imageSource, mode: 'ocr', language: selectedLangRef.current })
          });
        } else {
          const fd = new FormData();
          fd.append('file', imageSource);
          fd.append('mode', 'ocr');
          fd.append('language', selectedLangRef.current);
          res = await fetch('/api/vision/detect', { method: 'POST', body: fd });
        }
        if (res.ok) {
          const vData: VisionResponse = await res.json();
          const summary = vData.narration || "Label text could not be read clearly. Move closer in brighter light and say try again.";
          setOcrResult({
            full_text: summary,
            lines: [summary],
            entities: {},
            unclear: !vData.narration,
            is_medical_verification: false,
            medical_disclaimer: "Assistive reading only — never use as a medical verification tool.",
            speech_summary: summary
          });
          speakText(summary, true);
          setIsAnalyzingVision(false);
          return;
        }
      }

      const preparedInput = await preprocessImageForOCR(imageSource);
      const { createWorker } = await import('tesseract.js');
      const worker = await createWorker('eng');
      const ret = await worker.recognize(preparedInput);
      await worker.terminate();

      const extractedText = ret.data.text || '';
      const confidence = typeof ret.data.confidence === 'number' ? ret.data.confidence : undefined;
      if (!extractedText.trim()) {
        const msg = "No clear text detected. Move closer to the label under brighter light, hold flat and steady, then say try again.";
        setOcrResult({
          full_text: '',
          lines: [],
          entities: {},
          unclear: true,
          ocr_confidence: confidence ?? 0,
          is_medical_verification: false,
          medical_disclaimer: "Assistive reading only — never use as a medical verification tool.",
          speech_summary: msg,
        });
        speakText(msg, true);
        setIsAnalyzingVision(false);
        return;
      }

      const res = await fetch('/api/vision/analyze-ocr-text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ raw_text: extractedText, confidence })
      });

      if (res.ok) {
        const data: OCRResponse = await res.json();
        setOcrResult(data);
        speakText(data.speech_summary, true);
      } else {
        const errMsg = "Text was scanned, but the backend OCR parser failed. Try again or inspect the text on screen.";
        setVisionActionError(errMsg);
        speakText(errMsg, true);
      }
    } catch (err: any) {
      console.error("OCR error:", err);
      const errMsg = "Could not complete text scan. Improve lighting, hold the label steady, and say try again.";
      setVisionActionError(errMsg);
      speakText(errMsg, true);
    } finally {
      setIsAnalyzingVision(false);
    }
  }, [vlmProvider, speakText]);

  useEffect(() => {
    runDocumentOcrRef.current = runDocumentOCR;
  }, [runDocumentOCR]);

  // Samvaad Live Sign Recognition & Sentence Composition
  const handleNewRecognizedSign = useCallback(async (gestureKey: string) => {
    const prev = gestureSequenceRef.current;
    const updated = prev[prev.length - 1] === gestureKey ? prev : [...prev, gestureKey];
    const trimmed = updated.slice(-4);
    gestureSequenceRef.current = trimmed;
    setGestureSequence(trimmed);

    try {
      const r = await fetch('/api/sign/sequence-sentence', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ gestures: trimmed })
      });
      if (r.ok) {
        const sent = await r.json();
        setComposedSentence({ en: sent.sentence_en, hi: sent.sentence_hi });
        speakText(`${sent.sentence_en}. Hindi: ${sent.sentence_hi}`, true);
      } else {
        speakText("Could not compose phrase. Please try confirming the gesture again.", true);
      }
    } catch (e) {
      console.error(e);
      speakText("Failed to connect to Samvaad server. Check backend and try again.", true);
    }
  }, [speakText]);

  const confirmPendingSign = useCallback((signToConfirm?: SignPrediction | null) => {
    const target = signToConfirm ?? pendingSignRef.current;
    if (!target || !target.recognized) return;
    setPendingSign(null);
    void handleNewRecognizedSign(target.gesture);
  }, [handleNewRecognizedSign]);

  const discardPendingSign = useCallback(() => {
    setPendingSign(null);
    speakText("Gesture discarded. Show your hand gesture and try again.");
  }, [speakText]);

  const processSignPrediction = useCallback((data: SignPrediction, isContinuous: boolean) => {
    setSignResult(data);
    if (data.recognized && data.gesture !== 'NO_HAND' && data.gesture !== 'UNKNOWN') {
      if (requireSignConfirmRef.current) {
        setPendingSign(data);
      } else {
        setPendingSign(null);
        void handleNewRecognizedSign(data.gesture);
      }
    } else {
      setPendingSign(null);
      const msg = data.message || 'Gesture not recognised. Please try again.';
      const now = Date.now();
      if (!isContinuous || now - lastSpokenUnknownSignRef.current > 4500) {
        lastSpokenUnknownSignRef.current = now;
        speakText(msg);
      }
    }
  }, [handleNewRecognizedSign, speakText]);

  const captureAndAnalyzeSign = async (isContinuous = false) => {
    if (!signVideoRef.current || !isSignCameraActive || isAnalyzingSign) return;

    setIsAnalyzingSign(true);
    const video = signVideoRef.current;
    const hiddenCanvas = document.createElement('canvas');
    hiddenCanvas.width = video.videoWidth || 640;
    hiddenCanvas.height = video.videoHeight || 480;
    const ctx = hiddenCanvas.getContext('2d');
    if (!ctx) {
      setIsAnalyzingSign(false);
      return;
    }

    ctx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
    const base64Data = hiddenCanvas.toDataURL('image/jpeg', 0.8);

    try {
      const res = await fetch('/api/sign/detect-frame-base64', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: base64Data })
      });

      if (res.ok) {
        const data: SignPrediction = await res.json();
        drawSignBox(data, hiddenCanvas.width, hiddenCanvas.height);
        processSignPrediction(data, isContinuous);
      } else if (!isContinuous) {
        speakText("Gesture service returned an error. Please try again.");
      }
    } catch (e) {
      console.error("Sign analysis failed", e);
      if (!isContinuous) {
        speakText("Could not connect to gesture detection backend. Check server and try again.");
      }
    } finally {
      setIsAnalyzingSign(false);
    }
  };

  const drawSignBox = (data: SignPrediction, origW: number, origH: number) => {
    const canvas = signCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = canvas.clientWidth;
    canvas.height = canvas.clientHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (data.bbox) {
      const [x1, y1, x2, y2] = data.bbox;
      const scaleX = canvas.width / origW;
      const scaleY = canvas.height / origH;
      const rx = x1 * scaleX;
      const ry = y1 * scaleY;
      const rw = (x2 - x1) * scaleX;
      const rh = (y2 - y1) * scaleY;

      ctx.strokeStyle = data.recognized ? '#ec4899' : '#f59e0b';
      ctx.lineWidth = 4;
      ctx.strokeRect(rx, ry, rw, rh);

      const labelText = data.recognized
        ? `${data.gesture}: ${data.phrase_en} (${Math.round(data.confidence * 100)}% heuristic)`
        : 'Gesture not recognised';
      ctx.fillStyle = data.recognized ? 'rgba(236, 72, 153, 0.9)' : 'rgba(245, 158, 11, 0.9)';
      ctx.font = '15px Inter, sans-serif';
      const textWidth = ctx.measureText(labelText).width;
      ctx.fillRect(rx, Math.max(0, ry - 28), textWidth + 14, 28);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(labelText, rx + 7, Math.max(20, ry - 9));
    }
  };

  const toggleAutoSignTracking = () => {
    if (autoSignTrack) {
      if (signIntervalRef.current) clearInterval(signIntervalRef.current);
      signIntervalRef.current = null;
      setAutoSignTrack(false);
      speakText('Continuous gesture recognition paused.');
    } else {
      setAutoSignTrack(true);
      speakText('Continuous gesture demo active. Hold hand clearly in front of camera.');
      signIntervalRef.current = setInterval(() => {
        void captureAndAnalyzeSign(true);
      }, 1200);
    }
  };

  // Retry last failed or previous Drishti Vision/OCR scan
  const retryLastVisionOp = useCallback(() => {
    const lastOp = lastVisionOpRef.current;
    if (lastOp?.kind === 'ocr') {
      setDrishtiSubMode('ocr');
      drishtiSubModeRef.current = 'ocr';
      if (isVisionCameraActiveRef.current && visionVideoRef.current?.videoWidth) {
        const frameUrl = captureVideoFrameDataUrl(visionVideoRef.current, 0.92);
        if (frameUrl) {
          void runDocumentOCR(frameUrl);
          return;
        }
      }
      if (lastOp.imageSource) {
        void runDocumentOCR(lastOp.imageSource);
        return;
      }
      pendingVisionActionRef.current = 'ocr';
      if (activeTab === 'drishti') {
        void startVisionCamera();
      } else {
        switchTab('drishti');
      }
      return;
    }

    const targetMode = lastOp?.kind === 'currency' ? 'currency' : 'vision';
    setDrishtiSubMode(targetMode);
    drishtiSubModeRef.current = targetMode === 'currency' ? 'currency' : 'vision';
    if (isVisionCameraActiveRef.current && visionVideoRef.current?.videoWidth) {
      void captureAndAnalyzeVision(true, lastOp?.question);
    } else {
      pendingVisionActionRef.current = targetMode === 'currency' ? 'currency' : 'scene';
      if (activeTab === 'drishti') {
        void startVisionCamera();
      } else {
        switchTab('drishti');
      }
    }
  }, [activeTab, captureAndAnalyzeVision, runDocumentOCR, startVisionCamera, switchTab]);

  const stopWhisperRecording = useCallback(() => {
    if (whisperStopTimerRef.current) {
      clearTimeout(whisperStopTimerRef.current);
      whisperStopTimerRef.current = null;
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    setIsListening(false);
  }, []);

  // Shared Multilingual Voice Command Parser (English, Hindi, Marathi + Whisper phonetic variants)
  const executeVoiceCommand = (transcript: string) => {
    const cmd = transcript.toLowerCase().trim();
    if (!cmd) return;

    if (!hasConsentedRef.current) {
      if (
        cmd.includes('yes') ||
        cmd.includes('agree') ||
        cmd.includes('continue') ||
        cmd.includes('accept') ||
        cmd.includes('haan') ||
        cmd.includes('हां') ||
        cmd.includes('हाँ') ||
        cmd.includes('होय')
      ) {
        acceptConsent();
        return;
      }
      setShowConsentModal(true);
      speakConsentPrompt();
      return;
    }

    if (
      cmd.includes('withdraw consent') ||
      cmd.includes('revoke consent') ||
      cmd.includes('remove consent')
    ) {
      withdrawConsent();
      return;
    }

    // Voice confirmation for Samvaad pending gesture
    if (activeTab === 'samvaad' && pendingSignRef.current) {
      if (
        cmd.includes('confirm') ||
        cmd.includes('speak') ||
        cmd.includes('add') ||
        cmd === 'yes' ||
        cmd.includes('haan') ||
        cmd.includes('हाँ') ||
        cmd.includes('होय')
      ) {
        confirmPendingSign();
        return;
      }
      if (
        cmd.includes('cancel') ||
        cmd.includes('discard') ||
        cmd === 'no' ||
        cmd.includes('nahi') ||
        cmd.includes('नहीं') ||
        cmd.includes('नाही')
      ) {
        discardPendingSign();
        return;
      }
    }

    // 1. Repeat last spoken guidance
    if (
      cmd.includes('repeat') ||
      cmd.includes('say again') ||
      cmd.includes('read again') ||
      cmd.includes('दोहरा') ||
      cmd.includes('फिर से बोल') ||
      cmd.includes('पुन्हा सांग') ||
      cmd.includes('परत सांग')
    ) {
      const toRepeat = lastGuidanceRef.current || voiceAnnouncement;
      void speakText(toRepeat);
      return;
    }

    // 2. Retry / try again
    if (
      cmd.includes('try again') ||
      cmd.includes('retry') ||
      cmd.includes('scan again') ||
      cmd.includes('फिर से कोशिश') ||
      cmd.includes('पुन्हा प्रयत्न')
    ) {
      retryLastVisionOp();
      return;
    }

    // 3. Language switching (English, Hindi, Marathi, Tamil, Telugu, Bengali)
    const isLangRequest =
      cmd.includes('language') ||
      cmd.includes('भाषा') ||
      cmd.includes('speak in') ||
      cmd.includes('switch to') ||
      /\b(marathi|hindi|english|tamil|telugu|bengali)\b/.test(cmd) ||
      cmd.includes('मराठी') ||
      cmd.includes('हिंदी') ||
      cmd.includes('हिन्दी');
    if (isLangRequest) {
      let targetCode: string | null = null;
      let confirmMsg = '';
      if (cmd.includes('marathi') || cmd.includes('मराठी')) {
        targetCode = 'mr';
        confirmMsg = 'Language changed to Marathi. मराठी भाषा निवडली आहे.';
      } else if (cmd.includes('hindi') || cmd.includes('हिंदी') || cmd.includes('हिन्दी')) {
        targetCode = 'hi';
        confirmMsg = 'Language changed to Hindi. भाषा हिन्दी कर दी गई है।';
      } else if (cmd.includes('english') || cmd.includes('अंग्रेजी') || cmd.includes('इंग्रजी')) {
        targetCode = 'en';
        confirmMsg = 'Language changed to English.';
      } else if (cmd.includes('tamil')) {
        targetCode = 'ta';
        confirmMsg = 'Language changed to Tamil.';
      } else if (cmd.includes('telugu')) {
        targetCode = 'te';
        confirmMsg = 'Language changed to Telugu.';
      } else if (cmd.includes('bengali')) {
        targetCode = 'bn';
        confirmMsg = 'Language changed to Bengali.';
      }
      if (targetCode) {
        setSelectedLang(targetCode);
        selectedLangRef.current = targetCode;
        void speakText(confirmMsg);
        return;
      }
    }

    // 4. Stop cameras, voice recognition, and audio
    if (
      cmd.includes('stop') ||
      cmd.includes('quiet') ||
      cmd.includes('silence') ||
      cmd.includes('ruko') ||
      cmd.includes('रुको') ||
      cmd.includes('बंद') ||
      cmd.includes('थांब')
    ) {
      stopVisionCamera(true);
      stopSignCamera(true);
      stopAllSpeech();
      if (isListening) {
        if (micEngine !== 'browser') {
          stopWhisperRecording();
        } else if (recognitionRef.current) {
          recognitionRef.current.stop();
          setIsListening(false);
        }
      }
      if (!cmd.includes('quiet') && !cmd.includes('silence')) {
        void speakText('Stopped cameras and audio.');
      }
      return;
    }

    // 5. Read medicine label / signboard / OCR (immediately captures if camera is active, or starts + auto-captures)
    if (
      cmd.includes('medicine') ||
      cmd.includes('label') ||
      cmd.includes('ocr') ||
      cmd.includes('read this') ||
      cmd.includes('read text') ||
      cmd.includes('read sign') ||
      cmd.includes('signboard') ||
      cmd.includes('dawai') ||
      cmd.includes('दवाई') ||
      cmd.includes('लेबल') ||
      cmd.includes('औषध') ||
      cmd.includes('वाच') ||
      cmd.includes('पढ़')
    ) {
      setDrishtiSubMode('ocr');
      drishtiSubModeRef.current = 'ocr';
      if (activeTab === 'drishti' && isVisionCameraActiveRef.current && visionVideoRef.current?.videoWidth) {
        const frameUrl = captureVideoFrameDataUrl(visionVideoRef.current, 0.92);
        if (frameUrl) {
          void runDocumentOCR(frameUrl);
          return;
        }
      }
      pendingVisionActionRef.current = 'ocr';
      if (activeTab !== 'drishti') {
        switchTab('drishti');
      } else if (!isVisionCameraActiveRef.current) {
        void startVisionCamera();
      }
      return;
    }

    // 6. Currency mode
    if (cmd.includes('currency') || cmd.includes('rupee') || cmd.includes('note') || cmd.includes('paisa') || cmd.includes('नोट') || cmd.includes('रुपये')) {
      setDrishtiSubMode('currency');
      drishtiSubModeRef.current = 'currency';
      if (activeTab === 'drishti' && isVisionCameraActiveRef.current && visionVideoRef.current?.videoWidth) {
        setTimeout(() => void captureAndAnalyzeVision(true), 150);
      } else {
        pendingVisionActionRef.current = 'currency';
        if (activeTab !== 'drishti') {
          switchTab('drishti');
        } else {
          void startVisionCamera();
        }
      }
      return;
    }

    // 7. Describe scene / What do you see
    if (
      cmd.includes('what do you see') ||
      cmd.includes('in front') ||
      cmd.includes('describe') ||
      cmd.includes('kya hai') ||
      cmd.includes('saamne') ||
      cmd.includes('क्या है') ||
      cmd.includes('सामने') ||
      cmd.includes('काय आहे') ||
      cmd.includes('पुढे काय')
    ) {
      setDrishtiSubMode('vision');
      drishtiSubModeRef.current = 'vision';
      setVisionQuestion(transcript);
      visionQuestionRef.current = transcript;
      if (activeTab === 'drishti' && isVisionCameraActiveRef.current && visionVideoRef.current?.videoWidth) {
        void captureAndAnalyzeVision(true, transcript);
      } else {
        pendingVisionActionRef.current = 'scene';
        if (activeTab !== 'drishti') {
          switchTab('drishti');
        } else {
          void startVisionCamera();
        }
      }
      return;
    }

    // 8. Start camera directly
    if (
      cmd.includes('start camera') ||
      cmd.includes('open camera') ||
      cmd.includes('turn on camera') ||
      cmd.includes('कैमरा चालू') ||
      cmd.includes('कॅमेरा सुरू')
    ) {
      if (activeTab === 'samvaad') {
        void startSignCamera();
      } else {
        if (activeTab !== 'drishti') {
          pendingVisionActionRef.current = 'none';
          switchTab('drishti');
          setTimeout(() => void startVisionCamera(), 150);
        } else if (!isVisionCameraActiveRef.current) {
          void startVisionCamera();
        } else {
          void speakText('Drishti camera is already active.');
        }
      }
      return;
    }

    // 9. Tab switching & UI commands
    if (cmd.includes('drishti') || cmd.includes('dristhi') || cmd.includes('dristi') || cmd.includes('dhrishti') || cmd.includes('vision') || cmd.includes('camera') || cmd.includes('eye') || cmd.includes('दृष्टि')) {
      switchTab('drishti');
      void speakText('Opening Drishti Visual Assistant. Say start camera, what do you see, or read this medicine label.');
    } else if (cmd.includes('samvaad') || cmd.includes('samvad') || cmd.includes('samvard') || cmd.includes('sanvad') || cmd.includes('sign') || cmd.includes('hand') || cmd.includes('gesture') || cmd.includes('संवाद') || cmd.includes('इशारा')) {
      switchTab('samvaad');
      void speakText('Opening Samvaad 8-gesture speech demo.');
    } else if (cmd.includes('contrast')) {
      setHighContrast(prev => !prev);
      void speakText('Toggled high contrast mode.');
    } else if (cmd.includes('text') || cmd.includes('font') || cmd.includes('large')) {
      setLargeFont(prev => !prev);
      void speakText('Toggled large font mode.');
    } else if (cmd.includes('read') || cmd.includes('summary')) {
      void speakText('SAHAAY AI is active. Say what do you see, read this medicine label, repeat, or change language to Hindi or Marathi.', true);
    } else if (activeTab === 'drishti' && isVisionCameraActiveRef.current) {
      setVisionQuestion(transcript);
      visionQuestionRef.current = transcript;
      void captureAndAnalyzeVision(true, transcript);
    } else {
      void speakText('Command not recognized. You can say: what do you see, read this medicine label, repeat, start camera, or stop.');
    }
  };

  useEffect(() => {
    executeVoiceCommandRef.current = executeVoiceCommand;
  });

  // Real Microphone: Sarvam AI / Whisper AI backend (default 'auto') or Browser SpeechRecognition
  const toggleListening = async () => {
    if (isListening) {
      if (micEngine !== 'browser') {
        stopWhisperRecording();
      } else {
        if (recognitionRef.current) recognitionRef.current.stop();
        setIsListening(false);
        speakText('Voice microphone stopped.');
      }
      return;
    }

    setMicError(null);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const msg = "Microphone requires HTTPS or localhost. On mobile over HTTP, open via HTTPS or localhost.";
      setMicError(msg);
      speakText(msg, true);
      return;
    }

    // 1. Backend Speech Mode (Sarvam AI saarika:v2.5 when key set, else faster-whisper)
    if (micEngine !== 'browser') {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        audioChunksRef.current = [];

        const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
          ? 'audio/webm;codecs=opus'
          : MediaRecorder.isTypeSupported('audio/mp4')
            ? 'audio/mp4'
            : '';
        const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
        mediaRecorderRef.current = recorder;

        recorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) {
            audioChunksRef.current.push(ev.data);
          }
        };

        recorder.onstop = async () => {
          stream.getTracks().forEach(t => t.stop());
          const audioBlob = new Blob(audioChunksRef.current, { type: recorder.mimeType || 'audio/webm' });
          if (audioBlob.size === 0) return;

          setIsTranscribing(true);
          try {
            const filename = (audioBlob.type || '').includes('mp4') ? 'voice.mp4' : 'voice.webm';
            const formData = new FormData();
            formData.append('file', audioBlob, filename);
            formData.append('language', selectedLang === 'en' ? 'auto' : selectedLang);
            formData.append('engine', micEngine);

            const res = await fetch('/api/speech/transcribe', {
              method: 'POST',
              body: formData
            });

            if (res.ok) {
              const data = await res.json();
              const text = (data.text || '').trim();
              setDetectedSpeechLang(data.language || null);
              setActiveSpeechEngine(data.engine || null);
              if (text) {
                setVoiceTranscript(text);
                executeVoiceCommandRef.current(text);
              } else {
                speakText("I didn't catch any speech. Please speak closer to the microphone and tap Speak to SAHAAY again.");
              }
            } else {
              const errData = await res.json().catch(() => ({}));
              const errMsg = errData.detail || "Speech transcription failed. You can switch Engine to Browser Speech or try again.";
              setMicError(errMsg);
              speakText(errMsg, true);
            }
          } catch (err: any) {
            const errMsg = `Speech upload failed: ${err.message}. Check that the backend server is running or switch Engine to Browser Speech.`;
            setMicError(errMsg);
            speakText(errMsg, true);
          } finally {
            setIsTranscribing(false);
          }
        };

        recorder.start();
        setIsListening(true);
        // Auto-stop after 6 seconds so user doesn't have to tap twice if hands-free
        whisperStopTimerRef.current = setTimeout(() => {
          stopWhisperRecording();
        }, 6000);
      } catch {
        const msg = "Microphone permission is blocked. Please allow microphone access in your browser and try again.";
        setMicError(msg);
        speakText(msg, true);
      }
      return;
    }

    // 2. Browser Web Speech API Mode
    try {
      const audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioStream.getTracks().forEach(t => t.stop());
    } catch {
      const msg = "Microphone permission is blocked. Please allow microphone access in your browser.";
      setMicError(msg);
      speakText(msg, true);
      return;
    }

    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SpeechRecognition) {
      const err = "Browser live speech is unsupported here. Switch Mic Engine to Whisper AI or Auto.";
      setMicError(err);
      speakText(err, true);
      return;
    }

    try {
      const recognition = new SpeechRecognition();
      recognitionRef.current = recognition;
      recognition.continuous = true;
      recognition.interimResults = true;
      const langConfig = LANGUAGES.find(l => l.code === selectedLang) || LANGUAGES[0];
      recognition.lang = langConfig.speechCode;
      lastProcessedResultIdxRef.current = -1;

      recognition.onstart = () => {
        setIsListening(true);
        speakText('Browser microphone active. Speak your command.');
      };

      recognition.onresult = (event: any) => {
        let interimDisplay = '';
        for (let i = event.resultIndex; i < event.results.length; ++i) {
          const res = event.results[i];
          const chunk = (res[0]?.transcript || '').trim();
          if (res.isFinal) {
            if (i > lastProcessedResultIdxRef.current && chunk) {
              lastProcessedResultIdxRef.current = i;
              setVoiceTranscript(chunk);
              executeVoiceCommandRef.current(chunk);
            }
          } else {
            interimDisplay += (interimDisplay ? ' ' : '') + chunk;
          }
        }
        if (interimDisplay) {
          setVoiceTranscript(interimDisplay);
        }
      };

      recognition.onerror = (event: any) => {
        let msg = '';
        if (event.error === 'not-allowed') {
          msg = "Microphone permission denied. Allow mic access in browser settings.";
        } else if (event.error !== 'no-speech') {
          msg = `Voice recognition error: ${event.error}. Try switching Engine to Whisper AI.`;
        }
        if (msg) {
          setMicError(msg);
          speakText(msg, true);
        }
        setIsListening(false);
      };

      recognition.onend = () => {
        setIsListening(false);
      };

      recognition.start();
    } catch (err: any) {
      const msg = `Unable to start speech recognition: ${err.message}`;
      setMicError(msg);
      speakText(msg, true);
      setIsListening(false);
    }
  };

  // Direct Mobile Photo Capture Handlers
  const handleVisionPhoto = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    if (!hasConsentedRef.current) {
      setShowConsentModal(true);
      speakConsentPrompt();
      return;
    }

    if (drishtiSubMode === 'ocr') {
      void runDocumentOCR(file);
      return;
    }

    const formData = new FormData();
    formData.append('file', file);
    const apiMode = drishtiSubMode === 'currency' ? 'currency' : 'scene';
    formData.append('mode', apiMode);
    formData.append('language', selectedLang);
    if (visionQuestion.trim()) {
      formData.append('question', visionQuestion.trim());
    }
    lastVisionOpRef.current = { kind: apiMode, question: visionQuestion.trim() || undefined, imageSource: file };
    setIsAnalyzingVision(true);
    setVisionActionError(null);

    try {
      const res = await fetch('/api/vision/detect', {
        method: 'POST',
        body: formData
      });
      if (res.ok) {
        const data: VisionResponse = await res.json();
        setVisionResult(data);
        if (data.proximity_score) {
          playSonarBeep(data.proximity_score);
        }
        if (data.narration) {
          speakText(data.narration, true);
        }
      } else {
        const errMsg = `Image analysis failed with status ${res.status}. Please try another photo.`;
        setVisionActionError(errMsg);
        speakText(errMsg, true);
      }
    } catch (err) {
      console.error(err);
      const errMsg = "Could not upload photo to Drishti backend. Check connection and try again.";
      setVisionActionError(errMsg);
      speakText(errMsg, true);
    } finally {
      setIsAnalyzingVision(false);
    }
  };

  const handleSignPhoto = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);
    setIsAnalyzingSign(true);

    try {
      const res = await fetch('/api/sign/detect-frame', {
        method: 'POST',
        body: formData
      });
      if (res.ok) {
        const data: SignPrediction = await res.json();
        processSignPrediction(data, false);
      } else {
        speakText("Gesture photo processing failed. Please try a clearer hand photo.");
      }
    } catch (err) {
      console.error(err);
      speakText("Could not send hand photo to Samvaad backend. Check server connection.");
    } finally {
      setIsAnalyzingSign(false);
    }
  };

  const buildSampleLandmarks = (gestureKey: string) => {
    // 21-point normalized hand landmark templates matching backend sign_service geometry
    const pts = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.65, z: 0.0 }));
    pts[0] = { x: 0.50, y: 0.85, z: 0.0 }; // wrist
    pts[1] = { x: 0.44, y: 0.78, z: 0.0 };
    pts[2] = { x: 0.40, y: 0.72, z: 0.0 };
    pts[3] = { x: 0.36, y: 0.64, z: 0.0 };
    pts[4] = { x: 0.44, y: 0.66, z: 0.0 }; // tucked thumb default

    pts[5] = { x: 0.42, y: 0.55, z: 0.0 }; // index MCP
    pts[6] = { x: 0.42, y: 0.45, z: 0.0 };
    pts[7] = { x: 0.42, y: 0.53, z: 0.0 };
    pts[8] = { x: 0.42, y: 0.62, z: 0.0 }; // curled index default

    pts[9] = { x: 0.50, y: 0.55, z: 0.0 }; // middle MCP
    pts[10] = { x: 0.50, y: 0.44, z: 0.0 };
    pts[11] = { x: 0.50, y: 0.53, z: 0.0 };
    pts[12] = { x: 0.50, y: 0.62, z: 0.0 };

    pts[13] = { x: 0.58, y: 0.56, z: 0.0 }; // ring MCP
    pts[14] = { x: 0.58, y: 0.46, z: 0.0 };
    pts[15] = { x: 0.58, y: 0.54, z: 0.0 };
    pts[16] = { x: 0.58, y: 0.62, z: 0.0 };

    pts[17] = { x: 0.65, y: 0.58, z: 0.0 }; // pinky MCP
    pts[18] = { x: 0.65, y: 0.50, z: 0.0 };
    pts[19] = { x: 0.65, y: 0.56, z: 0.0 };
    pts[20] = { x: 0.65, y: 0.64, z: 0.0 };

    const setThumbOut = () => {
      pts[4] = { x: 0.22, y: 0.38, z: 0.0 };
    };
    const setIndexUp = () => {
      pts[7] = { x: 0.42, y: 0.35, z: 0.0 };
      pts[8] = { x: 0.42, y: 0.25, z: 0.0 };
    };
    const setMiddleUp = () => {
      pts[11] = { x: 0.50, y: 0.33, z: 0.0 };
      pts[12] = { x: 0.50, y: 0.22, z: 0.0 };
    };
    const setRingUp = () => {
      pts[15] = { x: 0.58, y: 0.35, z: 0.0 };
      pts[16] = { x: 0.58, y: 0.25, z: 0.0 };
    };
    const setPinkyUp = () => {
      pts[19] = { x: 0.65, y: 0.40, z: 0.0 };
      pts[20] = { x: 0.65, y: 0.30, z: 0.0 };
    };

    if (gestureKey === 'GOOD') {
      setThumbOut();
    } else if (gestureKey === 'NO') {
      setIndexUp();
    } else if (gestureKey === 'THANK_YOU') {
      setIndexUp();
      setMiddleUp();
    } else if (gestureKey === 'HELP') {
      setThumbOut();
      setIndexUp();
    } else if (gestureKey === 'WATER') {
      setIndexUp();
      setMiddleUp();
      setRingUp();
    } else if (gestureKey === 'NAMASTE') {
      setIndexUp();
      setMiddleUp();
      setRingUp();
      setPinkyUp();
    } else if (gestureKey === 'STOP') {
      setThumbOut();
      setIndexUp();
      setMiddleUp();
      setRingUp();
      setPinkyUp();
    } else if (gestureKey === 'UNSUPPORTED') {
      setPinkyUp(); // Unsupported single-pinky pose must return UNKNOWN
    }
    return pts;
  };

  // Simulator for quick testing of all 8 sample gestures + unsupported pose check
  const testSimGesture = async (gestureKey: string) => {
    setSelectedSimGesture(gestureKey);
    const mockLandmarks = buildSampleLandmarks(gestureKey);

    try {
      const res = await fetch('/api/sign/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ landmarks: mockLandmarks })
      });
      if (res.ok) {
        const data: SignPrediction = await res.json();
        processSignPrediction(data, false);
      } else {
        speakText("Landmark test request failed.");
      }
    } catch (err) {
      console.error(err);
      speakText("Could not connect to Samvaad backend.");
    }
  };

  return (
    <div className="app-container">
      {showConsentModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="consent-dialog-title"
          aria-describedby="consent-dialog-desc"
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 9999,
            backgroundColor: 'rgba(2, 6, 23, 0.88)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '1rem',
          }}
        >
          <div
            style={{
              maxWidth: '560px',
              width: '100%',
              background: '#0f172a',
              color: '#f8fafc',
              border: '2px solid #f59e0b',
              borderRadius: '16px',
              padding: '1.5rem',
              boxShadow: '0 20px 50px rgba(0, 0, 0, 0.6)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '0.75rem' }}>
              <AlertTriangle size={24} color="#f59e0b" aria-hidden="true" />
              <h2 id="consent-dialog-title" style={{ margin: 0, fontSize: '1.25rem', fontWeight: 700 }}>
                Safety &amp; Privacy Notice (Assistance Tool Only)
              </h2>
            </div>

            <div id="consent-dialog-desc" style={{ fontSize: '0.95rem', lineHeight: 1.6, color: '#e2e8f0' }}>
              <p style={{ marginBottom: '0.65rem' }}>
                <strong>1. Not a cane or guide-dog replacement:</strong> Drishti can miss potholes, glass doors, stairs, or moving traffic. Always rely on your primary mobility aid.
              </p>
              <p style={{ marginBottom: '0.65rem' }}>
                <strong>2. Camera &amp; audio processing (no frames stored):</strong>{' '}
                {vlmProvider || sarvamAvailable
                  ? 'Cloud AI is currently active on this server. Camera frames and microphone audio are processed in memory and sent to Google, Anthropic, or Sarvam servers without saving frames.'
                  : 'Currently running local fallback (YOLO + Whisper) with zero frames stored. When a Gemini, Claude, or Sarvam key is configured, camera frames and voice audio are sent to external servers.'}
              </p>
              <p style={{ marginBottom: '1rem', color: '#cbd5e1', fontSize: '0.88rem' }}>
                सहाय एआई केवल एक सहायक टूल है। जारी रखने के लिए <strong>Yes, I Agree</strong> दबाएँ या माइक से <strong>&quot;Yes&quot;</strong> / <strong>&quot;हाँ&quot;</strong> बोलें। You may withdraw consent at any time.
              </p>
            </div>

            <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
              <button
                type="button"
                className="icon-btn active"
                autoFocus
                onClick={acceptConsent}
                style={{
                  background: '#16a34a',
                  borderColor: '#22c55e',
                  color: '#ffffff',
                  fontWeight: 700,
                  padding: '0.75rem 1.25rem',
                }}
              >
                <CheckCircle2 size={18} />
                <span>Yes, I Agree &amp; Continue</span>
              </button>

              <button
                type="button"
                className="icon-btn"
                onClick={speakConsentPrompt}
              >
                <Volume2 size={18} />
                <span>Hear Notice Aloud</span>
              </button>

              <button
                type="button"
                className={`icon-btn ${isListening ? 'active' : ''}`}
                onClick={toggleListening}
                disabled={isTranscribing}
              >
                {isListening ? <MicOff size={18} /> : <Mic size={18} />}
                <span>{isTranscribing ? 'Listening...' : isListening ? 'Stop Mic' : 'Say "Yes" by Voice'}</span>
              </button>

              {hasConsented && (
                <button
                  type="button"
                  className="icon-btn"
                  onClick={withdrawConsent}
                  style={{ borderColor: '#ef4444', color: '#fca5a5' }}
                >
                  <Trash2 size={16} />
                  <span>Withdraw Consent</span>
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Header */}
      <header className="app-header" role="banner">
        <div className="brand-section">
          <div className="logo-badge" aria-hidden="true">
            <Sparkles size={24} />
          </div>
          <div>
            <h1 className="brand-title">SAHAAY AI</h1>
            <div className="brand-sub">सहाय एआई • Voice-First Accessibility Platform</div>
          </div>
        </div>

        <div className="header-controls" role="toolbar" aria-label="Accessibility and Language Settings">
          {/* Sonar Audio Pulse Toggle */}
          <button 
            className={`icon-btn ${sonarBeepEnabled ? 'active' : ''}`}
            onClick={() => {
              setSonarBeepEnabled(!sonarBeepEnabled);
              speakText(!sonarBeepEnabled ? "Sonar proximity beeps enabled." : "Sonar beeps muted.");
            }}
            title="Toggle Sonar Obstacle Beep"
          >
            <Radio size={18} />
            <span>Sonar: {sonarBeepEnabled ? 'ON' : 'OFF'}</span>
          </button>

          {/* Language Selector */}
          <button
            className="icon-btn"
            aria-label={`Current language: ${selectedLang}`}
            onClick={() => {
              const nextIdx = (LANGUAGES.findIndex(l => l.code === selectedLang) + 1) % LANGUAGES.length;
              setSelectedLang(LANGUAGES[nextIdx].code);
              speakText(`Language changed to ${LANGUAGES[nextIdx].label}`);
            }}
          >
            <Languages size={18} />
            <span>{LANGUAGES.find(l => l.code === selectedLang)?.native}</span>
          </button>

          {/* High Contrast Toggle */}
          <button 
            className={`icon-btn ${highContrast ? 'active' : ''}`}
            onClick={() => {
              setHighContrast(!highContrast);
              speakText(!highContrast ? "High contrast mode enabled." : "High contrast mode disabled.");
            }}
            aria-label="Toggle High Contrast"
          >
            <SunMoon size={18} />
            <span>Contrast</span>
          </button>

          {/* Large Font Toggle */}
          <button 
            className={`icon-btn ${largeFont ? 'active' : ''}`}
            onClick={() => {
              setLargeFont(!largeFont);
              speakText(!largeFont ? "Large text enabled." : "Standard text enabled.");
            }}
            aria-label="Toggle Large Font Size"
          >
            <Maximize2 size={18} />
            <span>Text</span>
          </button>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="nav-tabs" aria-label="Module Tabs">
        <button 
          className={`tab-btn ${activeTab === 'overview' ? 'active' : ''}`}
          onClick={() => switchTab('overview')}
        >
          <Layers size={18} />
          <span>Platform Overview</span>
        </button>
        <button 
          className={`tab-btn ${activeTab === 'drishti' ? 'active' : ''}`}
          onClick={() => {
            switchTab('drishti');
            speakText("Navigated to Drishti Visual Assistant.");
          }}
        >
          <Eye size={18} />
          <span>Drishti: Visual Assistant</span>
        </button>
        <button 
          className={`tab-btn ${activeTab === 'samvaad' ? 'active' : ''}`}
          onClick={() => {
            switchTab('samvaad');
            speakText("Navigated to Samvaad 8-gesture speech demo.");
          }}
        >
          <HandMetal size={18} />
          <span>Samvaad: Gesture Demo (8 Signs)</span>
        </button>
      </nav>

      {/* Main Content */}
      <main id="main-content" role="main">
        {/* OVERVIEW TAB */}
        {activeTab === 'overview' && (
          <section className="hero-section">
            <div className="hero-tag">
              <Sparkles size={16} />
              <span>Voice-First Visual Assistant & Gesture Prototype</span>
            </div>

            <h2 className="hero-title">
              SAHAAY AI — Ask & Hear What Is In Front of You
            </h2>
            <p className="hero-description">
              A voice-first accessibility prototype featuring <strong>Drishti</strong> (live camera scene description &amp; audio proximity cues) alongside an early <strong>Samvaad</strong> 8-gesture speech demo.
            </p>

            {/* Voice Command Bar */}
            <div className="voice-action-bar">
              <button 
                className={`primary-voice-btn ${isListening ? 'listening' : ''}`}
                onClick={toggleListening}
                disabled={isTranscribing}
                aria-label={isListening ? "Stop voice listening" : "Start voice command"}
              >
                {isListening ? <MicOff size={22} /> : <Mic size={22} />}
                <span>
                  {isTranscribing
                    ? "Transcribing speech..."
                    : isListening
                      ? (micEngine !== 'browser' ? "Recording... (Tap to send)" : "Listening... (Tap to stop)")
                      : `Speak to SAHAAY (${micEngine === 'auto' ? (sarvamAvailable ? 'Sarvam + Whisper' : 'Whisper AI') : micEngine === 'whisper' ? 'Whisper AI' : 'Browser'})`}
                </span>
              </button>

              <button
                className={`icon-btn ${micEngine !== 'browser' ? 'active' : ''}`}
                onClick={() => {
                  const order: Array<'auto' | 'whisper' | 'browser'> = ['auto', 'whisper', 'browser'];
                  const next = order[(order.indexOf(micEngine) + 1) % order.length];
                  setMicEngine(next);
                  const label = next === 'auto' ? 'Auto (Sarvam plus Whisper)' : next === 'whisper' ? 'Whisper AI' : 'Browser Speech';
                  speakText(`Switched voice engine to ${label}.`);
                }}
                style={{ padding: '0.875rem 1.1rem' }}
                title="Cycle between Auto (Sarvam + Whisper), Whisper AI, and Browser Speech"
              >
                <span>Engine: {micEngine === 'auto' ? 'Auto (Sarvam/Whisper)' : micEngine === 'whisper' ? 'Whisper AI' : 'Browser'}</span>
              </button>

              <button 
                className="icon-btn"
                onClick={() => speakText("SAHAAY AI is active. Choose Drishti for vision and medicine identification or Samvaad for sign sentence communication.")}
                style={{ padding: '0.875rem 1.25rem' }}
              >
                <Volume2 size={20} />
                <span>Read Screen Aloud</span>
              </button>
            </div>

            {/* Mic Error Banner */}
            {micError && (
              <div style={{ maxWidth: '680px', margin: '0 auto 1rem', padding: '0.75rem 1rem', borderRadius: '10px', background: 'rgba(239, 68, 68, 0.15)', border: '1px solid #ef4444', color: '#fca5a5', fontSize: '0.9rem' }}>
                <AlertTriangle size={16} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
                {micError}
              </div>
            )}

            {/* Live Voice Transcript Bar */}
            {voiceTranscript && (
              <div 
                style={{ 
                  maxWidth: '680px', 
                  margin: '0 auto 1.5rem', 
                  padding: '0.75rem 1.25rem', 
                  borderRadius: '10px', 
                  background: 'rgba(6, 182, 212, 0.1)',
                  border: '1px solid var(--accent-cyan)',
                  fontSize: '0.95rem',
                  color: '#e0f2fe'
                }}
              >
                <strong>{activeSpeechEngine || (micEngine === 'browser' ? 'Browser Transcript' : 'AI Transcript')}{detectedSpeechLang ? ` (${detectedSpeechLang.toUpperCase()})` : ''}: </strong>
                <span>"{voiceTranscript}"</span>
              </div>
            )}

            {/* Status Announcement Bar */}
            <div 
              style={{ 
                maxWidth: '680px', 
                margin: '0 auto 2.5rem', 
                padding: '0.75rem 1.25rem', 
                borderRadius: '10px', 
                background: 'rgba(255, 255, 255, 0.04)',
                border: '1px dashed var(--border-color)',
                fontSize: '0.9rem',
                color: 'var(--text-secondary)'
              }}
              aria-live="polite"
            >
              <strong>Voice Audio Status: </strong>
              <span>{voiceAnnouncement}</span>
            </div>

            {/* Backend Health Badge */}
            <div className="health-status-card" aria-label="Backend Server Status">
              <div className="health-info">
                <span className={`status-dot ${healthStatus}`} />
                <div>
                  <div className="health-text-primary">
                    FastAPI Backend: {healthStatus === 'online' ? 'Connected & Healthy' : healthStatus === 'loading' ? 'Checking connection...' : 'Offline (Start backend server)'}
                  </div>
                  <div className="health-text-secondary">
                    {healthStatus === 'online' && health ? (
                      <>Endpoint: <code>/api/health</code> • Latency: {latency}ms • v{health.version}</>
                    ) : (
                      'Run uvicorn in backend/'
                    )}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                {health && (
                  <div className="health-services-pills">
                    <span className="service-pill">
                      <CheckCircle2 size={12} color="#10b981" /> Vision: {vlmProvider ? `${vlmProvider.toUpperCase()} VLM + YOLOv8n` : 'YOLOv8n Local (80 classes)'}
                    </span>
                    <span className="service-pill">
                      <CheckCircle2 size={12} color="#10b981" /> Samvaad: 8-Gesture Demo
                    </span>
                    <span className="service-pill">
                      <CheckCircle2 size={12} color="#10b981" /> Speech: {sarvamAvailable ? 'Sarvam AI + Whisper' : 'Whisper-base (English best)'}
                    </span>
                  </div>
                )}
                <button className="icon-btn" onClick={checkHealth} title="Refresh Status">
                  <RefreshCw size={16} />
                </button>
              </div>
            </div>

            {/* Modules Grid */}
            <div className="modules-container">
              <div className="modules-grid">
                <article className="module-card">
                  <div className="module-icon drishti-icon">
                    <Eye size={28} />
                  </div>
                  <div className="module-header">
                    <h3 className="module-title">Drishti (Primary Flow)</h3>
                    <div className="module-native-title">दृष्टि • Visual Assistant &amp; Audio Guidance</div>
                  </div>
                  <p className="module-description">
                    Continuous live camera narration ({vlmProvider ? `${vlmProvider.toUpperCase()} VLM` : 'YOLOv8n local + VLM-ready'}), spatial orientation (left / ahead / right), qualitative closeness (very close / nearby / far), sonar proximity cues, and medicine/document reading.
                  </p>
                  <button className="module-cta-btn" onClick={() => switchTab('drishti')}>
                    <span>Open Drishti Visual Assistant</span>
                    <ArrowRight size={16} />
                  </button>
                </article>

                <article className="module-card">
                  <div className="module-icon samvaad-icon">
                    <HandMetal size={28} />
                  </div>
                  <div className="module-header">
                    <h3 className="module-title">Samvaad (Prototype Demo)</h3>
                    <div className="module-native-title">संवाद • Gesture-to-Speech (8 Sample Gestures)</div>
                  </div>
                  <p className="module-description">
                    Experimental OpenCV hand-contour prototype mapping 8 sample hand gestures into bilingual Hindi &amp; English speech (not full ISL grammar).
                  </p>
                  <button className="module-cta-btn" onClick={() => switchTab('samvaad')}>
                    <span>Open 8-Gesture Demo</span>
                    <ArrowRight size={16} />
                  </button>
                </article>
              </div>
            </div>
          </section>
        )}

        {/* DRISHTI VISION & OCR STUDIO TAB */}
        {activeTab === 'drishti' && (
          <section className="studio-container">
            <div className="studio-card">
              <div className="studio-header">
                <div className="studio-title-area">
                  <Eye size={24} color="var(--accent-cyan)" />
                  <div>
                    <h2 style={{ fontSize: '1.25rem', fontWeight: 700 }}>Drishti Visual Assistant</h2>
                    <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                      Engine: {visionResult?.vision_engine || (vlmProvider ? `${vlmProvider.toUpperCase()} VLM + YOLOv8n` : 'YOLOv8n Local (80 classes — add GEMINI_API_KEY for full scene narration)')}
                    </div>
                  </div>
                </div>

                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                  {/* Mode Selector */}
                  <button 
                    className={`icon-btn ${drishtiSubMode === 'vision' ? 'active' : ''}`}
                    onClick={() => {
                      setDrishtiSubMode('vision');
                      speakText("Switched to Live Scene mode. I will describe what I see.");
                    }}
                  >
                    <Eye size={16} />
                    <span>Live Scene</span>
                  </button>

                  <button 
                    className={`icon-btn ${drishtiSubMode === 'currency' ? 'active' : ''}`}
                    onClick={() => {
                      setDrishtiSubMode('currency');
                      speakText("Switched to experimental currency check mode. Please verify notes by touch as well.");
                    }}
                  >
                    <Sparkles size={16} />
                    <span>Currency (Experimental)</span>
                  </button>

                  <button 
                    className={`icon-btn ${drishtiSubMode === 'ocr' ? 'active' : ''}`}
                    onClick={() => {
                      setDrishtiSubMode('ocr');
                      speakText("Switched to Document and Label Reader mode.");
                    }}
                  >
                    <FileText size={16} />
                    <span>Read Label / OCR</span>
                  </button>

                  {isVisionCameraActive && drishtiSubMode !== 'ocr' && (
                    <button
                      className={`icon-btn ${autoVisionSpeak ? 'active' : ''}`}
                      onClick={() => {
                        setAutoVisionSpeak(!autoVisionSpeak);
                        speakText(!autoVisionSpeak ? "Auto-See and Speak turned on." : "Auto-See and Speak paused.");
                      }}
                      title="Automatically describe what camera sees every 5.5 seconds"
                    >
                      <Volume2 size={16} />
                      <span>Auto-Speak: {autoVisionSpeak ? 'ON' : 'OFF'}</span>
                    </button>
                  )}

                  {isVisionCameraActive && (
                    <button className="icon-btn" onClick={flipVisionCamera} title="Flip Front / Back Camera">
                      <SwitchCamera size={18} />
                      <span>Flip Camera</span>
                    </button>
                  )}

                  {!isVisionCameraActive ? (
                    <button className="icon-btn active" onClick={() => startVisionCamera()}>
                      <Camera size={18} />
                      <span>Start Camera</span>
                    </button>
                  ) : (
                    <button className="icon-btn" onClick={() => stopVisionCamera()}>
                      <CameraOff size={18} />
                      <span>Stop Camera</span>
                    </button>
                  )}
                </div>
              </div>

              {/* Safety Boundary Notice */}
              <div
                role="note"
                aria-label="Safety boundary notice"
                style={{
                  padding: '0.65rem 1.5rem',
                  background: 'rgba(245, 158, 11, 0.12)',
                  borderBottom: '1px solid rgba(245, 158, 11, 0.35)',
                  color: '#fde68a',
                  fontSize: '0.85rem',
                  lineHeight: '1.4',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem'
                }}
              >
                <AlertTriangle size={16} style={{ flexShrink: 0, color: '#f59e0b' }} />
                <span>
                  <strong>Safety Boundary:</strong> Drishti is an AI assistance tool only. It can miss moving vehicles, potholes, or transparent objects—never use it as a replacement for a white cane, guide dog, or mobility training.
                </span>
              </div>

              {/* Experimental Currency Warning */}
              {drishtiSubMode === 'currency' && (
                <div
                  role="alert"
                  style={{
                    padding: '0.65rem 1.5rem',
                    background: 'rgba(239, 68, 68, 0.14)',
                    borderBottom: '1px solid rgba(239, 68, 68, 0.4)',
                    color: '#fecaca',
                    fontSize: '0.85rem'
                  }}
                >
                  <strong>Experimental Warning:</strong> Color-based currency guessing is unreliable under varied lighting and can misidentify ₹10/₹50/₹500 notes. Never rely on this alone for money—verify by tactile markings or human assistance.
                </div>
              )}

              {/* OCR Limitation Notice */}
              {drishtiSubMode === 'ocr' && (
                <div
                  role="note"
                  style={{
                    padding: '0.65rem 1.5rem',
                    background: 'rgba(6, 182, 212, 0.1)',
                    borderBottom: '1px solid rgba(6, 182, 212, 0.3)',
                    color: '#a5f3fc',
                    fontSize: '0.85rem'
                  }}
                >
                  <strong>Assistive OCR Notice:</strong>{' '}
                  {vlmProvider
                    ? 'Using configured VLM for printed text & labels. Never treat AI readings as medical verification.'
                    : `Running local Tesseract.js OCR (English 'eng' print only${selectedLang !== 'en' ? '; set GEMINI_API_KEY for Hindi/Marathi OCR' : ''}). Works best on large, flat, well-lit text—never use unclear readings as medical verification.`}
                </div>
              )}

              {/* Camera Error Alert */}
              {visionCameraError && (
                <div style={{ padding: '0.875rem 1.5rem', background: 'rgba(239, 68, 68, 0.15)', borderBottom: '1px solid #ef4444', color: '#fca5a5', fontSize: '0.9rem', lineHeight: '1.4' }}>
                  <AlertTriangle size={18} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
                  {visionCameraError}
                </div>
              )}

              {/* Action / Network Error Alert */}
              {visionActionError && (
                <div role="alert" style={{ padding: '0.75rem 1.5rem', background: 'rgba(239, 68, 68, 0.14)', borderBottom: '1px solid #ef4444', color: '#fecaca', fontSize: '0.88rem' }}>
                  <AlertTriangle size={16} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
                  {visionActionError}
                </div>
              )}

              {/* Video Viewport */}
              <div className="video-view-wrapper">
                {visionResult?.obstacle_alert && (
                  <div className="obstacle-alert-banner">
                    <AlertTriangle size={18} />
                    <span>Close Visual Object Cue (Experimental — rely on your cane)</span>
                  </div>
                )}

                <video 
                  ref={visionVideoRef} 
                  className="camera-feed" 
                  autoPlay
                  playsInline 
                  muted 
                  style={{ display: isVisionCameraActive ? 'block' : 'none' }}
                />
                <canvas ref={visionCanvasRef} className="bbox-canvas" />

                {!isVisionCameraActive && (
                  <div className="camera-placeholder">
                    {drishtiSubMode === 'ocr' ? (
                      <Pill size={48} style={{ opacity: 0.3, marginBottom: '1rem', color: '#06b6d4' }} />
                    ) : (
                      <Camera size={48} style={{ opacity: 0.3, marginBottom: '1rem' }} />
                    )}
                    <p style={{ fontSize: '1.1rem', fontWeight: 600 }}>
                      {drishtiSubMode === 'ocr' ? 'Medicine & Document Reader' : 'Drishti Vision Camera is currently off'}
                    </p>
                    <p style={{ fontSize: '0.9rem', color: 'var(--text-muted)', marginTop: '0.35rem', maxWidth: '480px', margin: '0.35rem auto 0' }}>
                      {drishtiSubMode === 'ocr' 
                        ? 'Say "Read this medicine label" or tap "Snap Medicine Photo" below.' 
                        : 'Say "Start camera" or "What do you see?", or tap "Take Phone Camera Photo" below.'}
                    </p>
                  </div>
                )}
              </div>

              {/* VLM Fallback Error Notice */}
              {visionResult?.vlm_error && (
                <div style={{ padding: '0.6rem 1.5rem', background: 'rgba(239, 68, 68, 0.12)', borderTop: '1px solid rgba(239, 68, 68, 0.35)', color: '#fca5a5', fontSize: '0.82rem' }}>
                  <strong>VLM API Notice (fell back to YOLOv8n): </strong>
                  <span>{visionResult.vlm_error}</span>
                </div>
              )}

              {/* OCR Unclear Warning */}
              {ocrResult?.unclear && (
                <div role="alert" style={{ padding: '0.7rem 1.5rem', background: 'rgba(245, 158, 11, 0.16)', borderTop: '1px solid rgba(245, 158, 11, 0.45)', color: '#fde68a', fontSize: '0.85rem' }}>
                  <strong>Unclear Text Warning: </strong>
                  <span>Label text appears blurry or low-confidence{ocrResult.ocr_confidence != null ? ` (${ocrResult.ocr_confidence}%)` : ''}. Move closer in brighter light and say &quot;Try again&quot;. Do not guess medicine details.</span>
                </div>
              )}

              {/* OCR Entity Highlights Bar */}
              {ocrResult?.entities && (
                <div className="entity-cards-container">
                  {ocrResult.entities.dosage && (
                    <div className="entity-pill-card">
                      <div className="entity-label">Dosage Text</div>
                      <div className="entity-value">{ocrResult.entities.dosage}</div>
                    </div>
                  )}
                  {ocrResult.entities.expiry && (
                    <div className="entity-pill-card">
                      <div className="entity-label">Expiry Text</div>
                      <div className="entity-value">{ocrResult.entities.expiry}</div>
                    </div>
                  )}
                  {ocrResult.entities.mfg && (
                    <div className="entity-pill-card">
                      <div className="entity-label">Mfg Date Text</div>
                      <div className="entity-value">{ocrResult.entities.mfg}</div>
                    </div>
                  )}
                  {ocrResult.entities.price && (
                    <div className="entity-pill-card">
                      <div className="entity-label">Price Text</div>
                      <div className="entity-value">{ocrResult.entities.price}</div>
                    </div>
                  )}
                  {ocrResult.entities.warning && (
                    <div className="entity-pill-card" style={{ borderColor: '#ef4444' }}>
                      <div className="entity-label" style={{ color: '#ef4444' }}>Notice / Warning</div>
                      <div className="entity-value" style={{ fontSize: '0.9rem' }}>{ocrResult.entities.warning}</div>
                    </div>
                  )}
                </div>
              )}

              {/* Raw OCR Text Verification Box */}
              {ocrResult?.full_text && (
                <div style={{ padding: '0.75rem 1.75rem', background: 'rgba(255,255,255,0.03)', borderTop: '1px solid var(--border-color)', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                  <strong>Raw Scanned Text{ocrResult.ocr_confidence != null ? ` (OCR ${ocrResult.ocr_confidence}%)` : ''}: </strong>
                  <span style={{ fontFamily: 'monospace' }}>{ocrResult.full_text}</span>
                </div>
              )}

              {/* Voice Narration Output Bar */}
              {(visionResult || ocrResult) && (
                <div className="narration-box" role="status">
                  <Volume2 size={24} color="var(--accent-cyan)" />
                  <div>
                    <strong>Voice Guidance: </strong>
                    <span>{ocrResult?.speech_summary || visionResult?.narration}</span>
                  </div>
                </div>
              )}

              {/* Optional Question Input for VLM Scene QA */}
              {drishtiSubMode === 'vision' && (
                <div style={{ padding: '0.75rem 1.75rem', borderTop: '1px solid var(--border-color)', display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center', background: 'rgba(255,255,255,0.01)' }}>
                  <input
                    type="text"
                    value={visionQuestion}
                    onChange={(e) => setVisionQuestion(e.target.value)}
                    placeholder="Ask a question about the scene (e.g. 'Is there a door?' or 'Read that sign')..."
                    aria-label="Ask a question about what the camera sees"
                    style={{
                      flex: 1,
                      minWidth: '220px',
                      padding: '0.55rem 0.85rem',
                      borderRadius: '8px',
                      border: '1px solid var(--border-color)',
                      background: 'rgba(15, 23, 42, 0.7)',
                      color: '#fff',
                      fontSize: '0.9rem'
                    }}
                  />
                  {visionQuestion && (
                    <button className="icon-btn" onClick={() => setVisionQuestion('')}>
                      Clear
                    </button>
                  )}
                </div>
              )}

              {/* Controls Footer */}
              <div className="studio-controls">
                <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', flexWrap: 'wrap' }}>
                  {isVisionCameraActive && (
                    <button 
                      className="primary-voice-btn" 
                      onClick={() => {
                        if (drishtiSubMode === 'ocr' && visionVideoRef.current) {
                          const frameUrl = captureVideoFrameDataUrl(visionVideoRef.current, 0.92);
                          if (frameUrl) void runDocumentOCR(frameUrl);
                        } else {
                          void captureAndAnalyzeVision(true);
                        }
                      }}
                      disabled={isAnalyzingVision}
                      style={{ padding: '0.6rem 1.25rem', fontSize: '0.95rem' }}
                    >
                      <Play size={16} />
                      <span>{isAnalyzingVision ? "Analyzing..." : drishtiSubMode === 'ocr' ? "Scan Text Now" : "Analyze Current View"}</span>
                    </button>
                  )}

                  {/* Native Mobile Camera Snap Button */}
                  <label className="primary-voice-btn" style={{ cursor: 'pointer', background: 'linear-gradient(135deg, #059669, #10b981)', padding: '0.6rem 1.25rem', fontSize: '0.95rem' }}>
                    <Smartphone size={18} />
                    <span>{drishtiSubMode === 'ocr' ? 'Snap Medicine Photo' : 'Take Phone Camera Photo'}</span>
                    <input 
                      type="file" 
                      accept="image/*" 
                      capture="environment" 
                      onChange={handleVisionPhoto} 
                      style={{ display: 'none' }} 
                    />
                  </label>

                  <label className="icon-btn" style={{ cursor: 'pointer' }}>
                    <Upload size={16} />
                    <span>Upload Image</span>
                    <input type="file" accept="image/*" onChange={handleVisionPhoto} style={{ display: 'none' }} />
                  </label>

                  <button
                    className={`icon-btn ${isListening ? 'active' : ''}`}
                    onClick={toggleListening}
                    disabled={isTranscribing}
                    title="Speak commands: 'What do you see', 'Read this medicine label', 'Repeat', 'Change language to Marathi'"
                  >
                    {isListening ? <MicOff size={16} /> : <Mic size={16} />}
                    <span>{isTranscribing ? "Transcribing..." : isListening ? "Stop & Send" : "Ask by Voice"}</span>
                  </button>

                  <button
                    className="icon-btn"
                    onClick={() => void speakText(lastGuidanceRef.current || voiceAnnouncement)}
                    title="Repeat last spoken result (or say 'Repeat')"
                  >
                    <Volume2 size={16} />
                    <span>Repeat</span>
                  </button>

                  <button
                    className="icon-btn"
                    onClick={retryLastVisionOp}
                    disabled={isAnalyzingVision}
                    title="Retry last scan (or say 'Try again')"
                  >
                    <RotateCcw size={16} />
                    <span>Try Again</span>
                  </button>
                </div>

                <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                  {drishtiSubMode === 'ocr' 
                    ? (ocrResult ? `Lines Read: ${ocrResult.lines.length}` : 'Ready to scan text') 
                    : `Detected Objects: ${visionResult?.detections.length || 0}`}
                </div>
              </div>
            </div>
          </section>
        )}

        {/* SAMVAAD SIGN STUDIO TAB */}
        {activeTab === 'samvaad' && (
          <section className="studio-container">
            <div className="studio-card">
              <div className="studio-header">
                <div className="studio-title-area">
                  <HandMetal size={24} color="#ec4899" />
                  <div>
                    <h2 style={{ fontSize: '1.25rem', fontWeight: 700 }}>Samvaad Gesture-to-Speech Demo</h2>
                    <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>8 Sample Hand Gestures via OpenCV Contour &amp; Landmark Heuristics (Not Full ISL)</div>
                  </div>
                </div>

                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <button
                    className={`icon-btn ${requireSignConfirm ? 'active' : ''}`}
                    onClick={() => {
                      const next = !requireSignConfirm;
                      setRequireSignConfirm(next);
                      speakText(next ? 'Confirmation before speaking turned on.' : 'Confirmation before speaking turned off.');
                    }}
                    title="Show recognized gesture text and require confirmation before speaking"
                  >
                    <CheckCircle2 size={16} />
                    <span>Confirm Before Speak: {requireSignConfirm ? 'ON' : 'OFF'}</span>
                  </button>

                  {isSignCameraActive && (
                    <button className="icon-btn" onClick={flipSignCamera} title="Flip Front / Back Camera">
                      <SwitchCamera size={18} />
                      <span>Flip Camera</span>
                    </button>
                  )}

                  {!isSignCameraActive ? (
                    <button className="icon-btn active" onClick={() => startSignCamera()}>
                      <Camera size={18} />
                      <span>Start Hand Camera</span>
                    </button>
                  ) : (
                    <button className="icon-btn" onClick={() => stopSignCamera()}>
                      <CameraOff size={18} />
                      <span>Stop Camera</span>
                    </button>
                  )}
                </div>
              </div>

              {/* Honest Demo Scope Banner */}
              <div
                role="note"
                style={{
                  padding: '0.6rem 1.5rem',
                  background: 'rgba(236, 72, 153, 0.1)',
                  borderBottom: '1px solid rgba(236, 72, 153, 0.3)',
                  color: '#fbcfe8',
                  fontSize: '0.85rem'
                }}
              >
                <strong>Demo Scope Notice:</strong> This is a gesture-to-speech prototype recognizing 8 static sample poses via OpenCV/landmark heuristics—it is not full Indian Sign Language (ISL) translation, which requires grammar, movement, and facial expressions.
              </div>

              {/* Sign Camera Error Alert */}
              {signCameraError && (
                <div style={{ padding: '0.875rem 1.5rem', background: 'rgba(239, 68, 68, 0.15)', borderBottom: '1px solid #ef4444', color: '#fca5a5', fontSize: '0.9rem', lineHeight: '1.4' }}>
                  <AlertTriangle size={18} style={{ verticalAlign: 'middle', marginRight: '6px' }} />
                  {signCameraError}
                </div>
              )}

              {/* Video Viewport for Hand Tracking */}
              <div className="video-view-wrapper">
                <video 
                  ref={signVideoRef} 
                  className="camera-feed" 
                  autoPlay
                  playsInline 
                  muted 
                  style={{ display: isSignCameraActive ? 'block' : 'none' }}
                />
                <canvas ref={signCanvasRef} className="bbox-canvas" />

                {!isSignCameraActive && (
                  <div className="camera-placeholder">
                    <HandMetal size={48} style={{ opacity: 0.3, marginBottom: '1rem', color: '#ec4899' }} />
                    <p style={{ fontSize: '1.1rem', fontWeight: 600 }}>Hand Sign Camera is currently off</p>
                    <p style={{ fontSize: '0.9rem', color: 'var(--text-muted)', marginTop: '0.35rem', maxWidth: '480px', margin: '0.35rem auto 0' }}>
                      Click <strong>&quot;Start Hand Camera&quot;</strong> or tap <strong>&quot;Snap Hand Photo with Phone&quot;</strong> to detect one of the 8 sample poses.
                    </p>
                  </div>
                )}
              </div>

              {/* Confirmation Step Banner before Speaking */}
              {pendingSign && (
                <div
                  role="region"
                  aria-label="Confirm detected gesture before speaking"
                  style={{
                    padding: '1rem 1.5rem',
                    background: 'rgba(16, 185, 129, 0.12)',
                    borderTop: '1px solid rgba(16, 185, 129, 0.45)',
                    borderBottom: '1px solid rgba(16, 185, 129, 0.45)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: '0.75rem',
                  }}
                >
                  <div>
                    <div style={{ fontSize: '0.8rem', fontWeight: 700, color: '#6ee7b7', textTransform: 'uppercase' }}>
                      Confirm Detected Gesture Before Speaking
                    </div>
                    <div style={{ fontSize: '1.1rem', fontWeight: 700, color: '#fff', marginTop: '0.15rem' }}>
                      {pendingSign.gesture} — &quot;{pendingSign.phrase_en}&quot; / {pendingSign.phrase_hi}
                    </div>
                    <div style={{ fontSize: '0.82rem', color: '#cbd5e1' }}>
                      Heuristic match score: {Math.round(pendingSign.confidence * 100)}% (threshold {Math.round((pendingSign.threshold ?? 0.6) * 100)}%)
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.5rem' }}>
                    <button
                      type="button"
                      className="icon-btn active"
                      onClick={() => confirmPendingSign(pendingSign)}
                      style={{ background: '#16a34a', borderColor: '#22c55e', color: '#fff', fontWeight: 700 }}
                    >
                      <CheckCircle2 size={16} />
                      <span>Confirm &amp; Speak</span>
                    </button>
                    <button
                      type="button"
                      className="icon-btn"
                      onClick={discardPendingSign}
                    >
                      <Trash2 size={16} />
                      <span>Discard</span>
                    </button>
                  </div>
                </div>
              )}

              {/* Gesture Sequence Breadcrumbs */}
              {gestureSequence.length > 0 && (
                <div className="sentence-queue-bar">
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginRight: '0.25rem' }}>
                    Confirmed Sequence:
                  </span>
                  {gestureSequence.map((g, idx) => (
                    <React.Fragment key={idx}>
                      <span className="sign-chip">{g}</span>
                      {idx < gestureSequence.length - 1 && <span style={{ color: '#ec4899' }}>➔</span>}
                    </React.Fragment>
                  ))}
                  <button 
                    className="icon-btn" 
                    onClick={() => {
                      gestureSequenceRef.current = [];
                      setGestureSequence([]);
                      setComposedSentence(null);
                      setPendingSign(null);
                      speakText("Gesture sequence reset.");
                    }}
                    style={{ marginLeft: 'auto', padding: '0.25rem 0.5rem', fontSize: '0.75rem' }}
                    title="Clear Sequence"
                  >
                    <Trash2 size={12} />
                    <span>Reset</span>
                  </button>
                </div>
              )}

              {/* Continuous Assembled Sentence Banner */}
              <div style={{ padding: '1.75rem', textAlign: 'center', background: 'rgba(236, 72, 153, 0.05)', borderBottom: '1px solid var(--border-color)' }}>
                <span style={{ fontSize: '0.85rem', color: '#f472b6', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 700 }}>
                  {signResult && !signResult.recognized ? 'Unrecognized / Low-Confidence Pose' : 'Confirmed Gesture Output'}
                </span>
                <h3 style={{ fontSize: '2.25rem', fontWeight: 800, marginTop: '0.35rem', color: '#fff' }}>
                  {signResult && !signResult.recognized
                    ? signResult.phrase_hi
                    : (composedSentence?.hi || signResult?.phrase_hi || "कोई हाथ का इशारा दिखाएँ")}
                </h3>
                <p style={{ fontSize: '1.25rem', color: signResult && !signResult.recognized ? '#fbbf24' : 'var(--accent-cyan)', marginTop: '0.25rem', fontWeight: 600 }}>
                  &quot;{signResult && !signResult.recognized
                    ? (signResult.message || signResult.phrase_en)
                    : (composedSentence?.en || signResult?.phrase_en || "Show a hand gesture or tap a sample below")}&quot;
                </p>
                {signResult && (
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.35rem' }}>
                    Label: {signResult.gesture} • Heuristic score: {Math.round(signResult.confidence * 100)}% ({signResult.score_type || 'heuristic'})
                  </div>
                )}

                <div style={{ marginTop: '1rem', display: 'flex', justifyContent: 'center', gap: '0.75rem' }}>
                  <button 
                    className="icon-btn"
                    onClick={() => speakText(composedSentence?.en || signResult?.phrase_en || "Show a hand gesture", true)}
                  >
                    <Volume2 size={18} />
                    <span>Pronounce English</span>
                  </button>
                  <button 
                    className="icon-btn"
                    onClick={() => speakText(composedSentence?.hi || signResult?.phrase_hi || "कोई हाथ का इशारा दिखाएँ", true)}
                  >
                    <Volume2 size={18} />
                    <span>Pronounce Hindi</span>
                  </button>
                </div>
              </div>

              {/* Camera Actions for Samvaad */}
              <div className="studio-controls">
                <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', flexWrap: 'wrap' }}>
                  {isSignCameraActive && (
                    <>
                      <button 
                        className="primary-voice-btn" 
                        onClick={() => void captureAndAnalyzeSign(false)}
                        disabled={isAnalyzingSign}
                        style={{ padding: '0.6rem 1.25rem', fontSize: '0.95rem' }}
                      >
                        <Play size={16} />
                        <span>{isAnalyzingSign ? "Reading Hand..." : "Detect Gesture"}</span>
                      </button>

                      <button 
                        className={`icon-btn ${autoSignTrack ? 'active' : ''}`}
                        onClick={toggleAutoSignTracking}
                        style={{ padding: '0.6rem 1.25rem' }}
                      >
                        <RotateCcw size={16} className={autoSignTrack ? 'spin' : ''} />
                        <span>{autoSignTrack ? "Stop Continuous Read" : "Live Auto-Read"}</span>
                      </button>
                    </>
                  )}

                  {/* Native Mobile Camera Snap Button */}
                  <label className="primary-voice-btn" style={{ cursor: 'pointer', background: 'linear-gradient(135deg, #db2777, #ec4899)', padding: '0.6rem 1.25rem', fontSize: '0.95rem' }}>
                    <Smartphone size={18} />
                    <span>Snap Hand Photo with Phone</span>
                    <input 
                      type="file" 
                      accept="image/*" 
                      capture="user" 
                      onChange={handleSignPhoto} 
                      style={{ display: 'none' }} 
                    />
                  </label>

                  <label className="icon-btn" style={{ cursor: 'pointer' }}>
                    <Upload size={16} />
                    <span>Upload Hand Photo</span>
                    <input type="file" accept="image/*" onChange={handleSignPhoto} style={{ display: 'none' }} />
                  </label>
                </div>
              </div>

              {/* Quick Test Simulator */}
              <div style={{ padding: '1.25rem 1.5rem 0.5rem', fontWeight: 600, fontSize: '0.95rem' }}>
                Test 8 Sample Landmark Poses + Unsupported Pose Check (via <code>/api/sign/predict</code>):
              </div>
              <div className="vocab-cards-grid">
                {[
                  { key: 'NAMASTE', hi: 'नमस्ते (4 fingers)', en: 'Namaste / Hello' },
                  { key: 'HELP', hi: 'मदद (L-sign)', en: 'I Need Help' },
                  { key: 'WATER', hi: 'पानी (W-sign)', en: 'Water Please' },
                  { key: 'THANK_YOU', hi: 'धन्यवाद (V-sign)', en: 'Thank You' },
                  { key: 'YES', hi: 'हाँ (Fist)', en: 'Yes / Agreed' },
                  { key: 'NO', hi: 'नहीं (Index)', en: 'No / Disagree' },
                  { key: 'GOOD', hi: 'बहुत अच्छा (Thumb)', en: 'Good / Super' },
                  { key: 'STOP', hi: 'रुकिए (5 fingers)', en: 'Stop / Wait' },
                  { key: 'UNSUPPORTED', hi: 'अज्ञात टेस्ट (Pinky)', en: 'Test Unsupported Pose' },
                ].map(item => (
                  <div 
                    key={item.key} 
                    className={`vocab-item-card ${selectedSimGesture === item.key ? 'active' : ''}`}
                    onClick={() => testSimGesture(item.key)}
                    role="button"
                    tabIndex={0}
                  >
                    <div className="vocab-hi">{item.hi}</div>
                    <div className="vocab-en">{item.en}</div>
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}
      </main>

      {/* Footer */}
      <footer className="app-footer" role="contentinfo">
        <p>SAHAAY AI — FastAPI, PyTorch, YOLOv8n, OpenCV, Faster-Whisper / Sarvam AI, Tesseract.js, React & TypeScript</p>
        <p style={{ marginTop: '0.25rem' }}>
          Assistance prototype only — not a substitute for mobility aids or professional interpreters{' '}
          <button
            type="button"
            onClick={() => {
              setShowConsentModal(true);
              speakConsentPrompt();
            }}
            style={{
              background: 'none',
              border: 'none',
              color: '#93c5fd',
              textDecoration: 'underline',
              cursor: 'pointer',
              font: 'inherit',
              marginLeft: '0.5rem',
            }}
          >
            Safety &amp; Consent Notice
          </button>
          {hasConsented && (
            <button
              type="button"
              onClick={withdrawConsent}
              style={{
                background: 'none',
                border: 'none',
                color: '#fca5a5',
                textDecoration: 'underline',
                cursor: 'pointer',
                font: 'inherit',
                marginLeft: '0.75rem',
              }}
            >
              Withdraw Consent
            </button>
          )}
        </p>
      </footer>
    </div>
  );
}

export default App;
