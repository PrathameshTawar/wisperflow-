import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  AlertTriangle,
  Banknote,
  Calendar,
  Camera,
  CameraOff,
  Check,
  CheckCircle2,
  ChevronRight,
  Clock,
  Cloud,
  CloudOff,
  Eye,
  FileText,
  HandMetal,
  Home,
  Mic,
  MicOff,
  Pill,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Square,
  SunMoon,
  SwitchCamera,
  Trash2,
  Upload,
  User,
  Volume2,
} from 'lucide-react';
import './App.css';
import { ConsentView } from './components/ConsentView';
import { ErrorView } from './components/ErrorView';
import { SettingsSheet } from './components/SettingsSheet';
import type {
  HealthData,
  Detection,
  VisionResponse,
  OCRResponse,
  SignPrediction,
} from './types';
import {
  LANGUAGES,
  CONSENT_STORAGE_KEY,
  CONSENT_SPOKEN_EN,
  CONSENT_SPOKEN_HI,
  VISION_TIMEOUT_MS,
  TTS_TIMEOUT_MS,
  SIGN_TIMEOUT_MS,
  SPEECH_TIMEOUT_MS,
} from './constants';

const fetchWithTimeout = async (
  input: RequestInfo | URL,
  init: RequestInit = {},
  timeoutMs: number = VISION_TIMEOUT_MS
): Promise<Response> => {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timer);
  }
};

const readInitialConsent = (): boolean => {
  try {
    const val = localStorage.getItem(CONSENT_STORAGE_KEY);
    return val === 'accepted' || val === 'offline';
  } catch {
    return false;
  }
};

const readInitialOffline = (): boolean => {
  try {
    return localStorage.getItem(CONSENT_STORAGE_KEY) === 'offline';
  } catch {
    return false;
  }
};

const GESTURE_DISPLAY: Record<string, { en: string; hi: string; short: string }> = {
  NAMASTE: { en: 'Hello / Namaste', hi: 'नमस्ते', short: 'Hello / नमस्ते' },
  THANK_YOU: { en: 'Thank You', hi: 'धन्यवाद', short: 'Thanks / धन्यवाद' },
  HELP: { en: 'Help', hi: 'मदद', short: 'Help / मदद' },
  WATER: { en: 'Water', hi: 'पानी', short: 'Water / पानी' },
  YES: { en: 'Yes', hi: 'हाँ', short: 'Yes / हाँ' },
  NO: { en: 'No', hi: 'नहीं', short: 'No / नहीं' },
  GOOD: { en: 'Good', hi: 'अच्छा', short: 'Good / अच्छा' },
  STOP: { en: 'Stop', hi: 'रुकिए', short: 'Stop / रुकिए' },
};

const extractLabelHeadline = (ocr: OCRResponse | null): string => {
  if (!ocr) return '';
  for (const rawLine of ocr.lines) {
    const clean = rawLine.trim();
    if (!clean) continue;
    if (/^(exp|mfg|mrp|rs\.?|₹|batch|lot|date|dose|take)\b/i.test(clean)) continue;
    if (/\p{L}{2,}/u.test(clean)) return clean;
  }
  return ocr.lines[0]?.trim() || ocr.full_text.split('\n')[0]?.trim() || 'Scanned Label';
};

export function App() {
  const [hasConsented, setHasConsented] = useState<boolean>(readInitialConsent);
  const [offlineMode, setOfflineMode] = useState<boolean>(readInitialOffline);
  const [showConsentModal, setShowConsentModal] = useState<boolean>(() => !readInitialConsent());
  const hasConsentedRef = useRef(hasConsented);
  const offlineModeRef = useRef(offlineMode);
  const pendingConsentActionRef = useRef<(() => void) | null>(null);
  const consentAutoSpokenRef = useRef(false);

  useEffect(() => {
    hasConsentedRef.current = hasConsented;
  }, [hasConsented]);

  useEffect(() => {
    offlineModeRef.current = offlineMode;
  }, [offlineMode]);

  const [activeTab, setActiveTab] = useState<'overview' | 'drishti' | 'samvaad'>('overview');
  const [health, setHealth] = useState<HealthData | null>(null);
  const [healthStatus, setHealthStatus] = useState<'loading' | 'online' | 'offline'>('loading');
  const [latency, setLatency] = useState<number | null>(null);
  const [lightTheme, setLightTheme] = useState(false);
  const [largeFont, setLargeFont] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [showMoreLangs, setShowMoreLangs] = useState(false);
  const [showAllPoses, setShowAllPoses] = useState(false);
  const [showQuestionBox, setShowQuestionBox] = useState(false);
  const [selectedLang, setSelectedLang] = useState('en');

  // Voice & Mic State (Sarvam AI + Whisper AI + Browser Web Speech)
  const [micEngine, setMicEngine] = useState<'auto' | 'whisper' | 'browser'>(() =>
    readInitialOffline() ? 'whisper' : 'auto'
  );
  const [sarvamAvailable, setSarvamAvailable] = useState(false);
  const [activeSpeechEngine, setActiveSpeechEngine] = useState<string | null>(null);
  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [voiceTranscript, setVoiceTranscript] = useState('');
  const [detectedSpeechLang, setDetectedSpeechLang] = useState<string | null>(null);
  const [voiceAnnouncement, setVoiceAnnouncement] = useState('Listening... Tap a card or speak your command.');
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
    if (lightTheme) {
      document.body.classList.add('light-theme');
    } else {
      document.body.classList.remove('light-theme');
    }
  }, [lightTheme]);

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

    if (sarvamAvailableRef.current && !offlineModeRef.current) {
      try {
        isSarvamSpeakingRef.current = true;
        const res = await fetchWithTimeout('/api/speech/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text,
            lang: langConfig.speechCode,
            speaker: 'anushka'
          })
        }, TTS_TIMEOUT_MS);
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

  const acceptConsent = useCallback((useOffline = false) => {
    hasConsentedRef.current = true;
    setHasConsented(true);
    offlineModeRef.current = useOffline;
    setOfflineMode(useOffline);
    if (useOffline) {
      setMicEngine('whisper');
    }
    setShowConsentModal(false);
    try {
      localStorage.setItem(CONSENT_STORAGE_KEY, useOffline ? 'offline' : 'accepted');
    } catch {
      // Ignore storage errors in restricted environments
    }
    const nextAction = pendingConsentActionRef.current;
    pendingConsentActionRef.current = null;
    if (nextAction) {
      nextAction();
    } else {
      void speakText(
        useOffline
          ? 'Offline local mode enabled. SAHAAY AI runs without external cloud calls.'
          : 'Consent confirmed. SAHAAY AI is active as an assistance tool only.'
      );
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
    offlineModeRef.current = false;
    setHasConsented(false);
    setOfflineMode(false);
    setShowConsentModal(true);
    try {
      localStorage.removeItem(CONSENT_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
    void speakText(
      'Consent withdrawn. Cameras stopped and no frames are stored. Tap Yes, continue or No, use offline mode.'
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
      const res = await fetchWithTimeout('/api/vision/detect-base64', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_base64: base64Data,
          mode: apiMode,
          question: activeQ,
          language: selectedLangRef.current,
          offline_mode: offlineModeRef.current
        })
      }, VISION_TIMEOUT_MS);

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
      if (vlmProvider && !offlineModeRef.current) {
        let res: Response;
        if (typeof imageSource === 'string') {
          res = await fetchWithTimeout('/api/vision/detect-base64', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_base64: imageSource, mode: 'ocr', language: selectedLangRef.current })
          }, VISION_TIMEOUT_MS);
        } else {
          const fd = new FormData();
          fd.append('file', imageSource);
          fd.append('mode', 'ocr');
          fd.append('language', selectedLangRef.current);
          res = await fetchWithTimeout('/api/vision/detect', { method: 'POST', body: fd }, VISION_TIMEOUT_MS);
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

      const res = await fetchWithTimeout('/api/vision/analyze-ocr-text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ raw_text: extractedText, confidence })
      }, VISION_TIMEOUT_MS);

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
      const r = await fetchWithTimeout('/api/sign/sequence-sentence', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ gestures: trimmed })
      }, SIGN_TIMEOUT_MS);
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
      const res = await fetchWithTimeout('/api/sign/detect-frame-base64', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: base64Data })
      }, SIGN_TIMEOUT_MS);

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
        acceptConsent(false);
        return;
      }
      if (
        cmd.includes('offline') ||
        cmd === 'no' ||
        cmd.includes('nahi') ||
        cmd.includes('नहीं') ||
        cmd.includes('नाही')
      ) {
        acceptConsent(true);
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
    if (cmd.includes('home') || cmd.includes('overview') || cmd.includes('मुख्य')) {
      switchTab('overview');
      void speakText('Returned to Home screen.');
    } else if (cmd.includes('drishti') || cmd.includes('dristhi') || cmd.includes('dristi') || cmd.includes('dhrishti') || cmd.includes('vision') || cmd.includes('camera') || cmd.includes('eye') || cmd.includes('दृष्टि')) {
      switchTab('drishti');
      void speakText('Opening Drishti Visual Assistant. Say start camera, what do you see, or read this medicine label.');
    } else if (cmd.includes('samvaad') || cmd.includes('samvad') || cmd.includes('samvard') || cmd.includes('sanvad') || cmd.includes('sign') || cmd.includes('hand') || cmd.includes('gesture') || cmd.includes('संवाद') || cmd.includes('इशारा')) {
      switchTab('samvaad');
      void speakText('Opening Samvaad 8-gesture speech demo.');
    } else if (cmd.includes('contrast') || cmd.includes('theme')) {
      setLightTheme(prev => !prev);
      void speakText('Switched display theme.');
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
            formData.append('engine', offlineModeRef.current ? 'whisper' : micEngine);

            const res = await fetchWithTimeout('/api/speech/transcribe', {
              method: 'POST',
              body: formData
            }, SPEECH_TIMEOUT_MS);

            if (res.ok) {
              const data = await res.json();
              const text = (data.text || '').trim();
              setDetectedSpeechLang(data.language || null);
              setActiveSpeechEngine(data.engine || null);
              if (text) {
                setMicError(null);
                setVoiceTranscript(text);
                executeVoiceCommandRef.current(text);
              } else {
                const msg = "I can't hear you. Tap the mic and try again.";
                setMicError(msg);
                speakText(msg, true);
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
    formData.append('offline_mode', String(offlineModeRef.current));
    if (visionQuestion.trim()) {
      formData.append('question', visionQuestion.trim());
    }
    lastVisionOpRef.current = { kind: apiMode, question: visionQuestion.trim() || undefined, imageSource: file };
    setIsAnalyzingVision(true);
    setVisionActionError(null);

    try {
      const res = await fetchWithTimeout('/api/vision/detect', {
        method: 'POST',
        body: formData
      }, VISION_TIMEOUT_MS);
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
      const res = await fetchWithTimeout('/api/sign/detect-frame', {
        method: 'POST',
        body: formData
      }, SIGN_TIMEOUT_MS);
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
      const res = await fetchWithTimeout('/api/sign/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ landmarks: mockLandmarks })
      }, SIGN_TIMEOUT_MS);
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

  const primaryLangs = LANGUAGES.filter(l => l.code === 'en' || l.code === 'hi' || l.code === 'mr');
  const extraLangs = LANGUAGES.filter(l => l.code !== 'en' && l.code !== 'hi' && l.code !== 'mr');
  const isHindiOrMarathi = selectedLang === 'hi' || selectedLang === 'mr';

  const leftSectorActive = Boolean(visionResult?.detections?.some(d => d.sector === 'left'));
  const aheadSectorActive = Boolean(
    visionResult?.detections?.some(d => d.sector === 'center' || d.sector === 'ahead')
  );
  const rightSectorActive = Boolean(visionResult?.detections?.some(d => d.sector === 'right'));

  const displayedSign = pendingSign ?? (signResult?.recognized ? signResult : null);
  const activeHeadline = extractLabelHeadline(ocrResult);

  if (showConsentModal || !hasConsented) {
    return (
      <ConsentView
        hasConsented={hasConsented}
        hasCloudBackend={Boolean(vlmProvider || sarvamAvailable)}
        isListening={isListening}
        isTranscribing={isTranscribing}
        selectedLang={selectedLang}
        onAcceptCloud={() => acceptConsent(false)}
        onAcceptOffline={() => acceptConsent(true)}
        onSpeakNotice={speakConsentPrompt}
        onToggleVoice={toggleListening}
        onWithdrawConsent={withdrawConsent}
      />
    );
  }

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="top-header" role="banner">
        <span className="top-header-title">
          {activeTab === 'overview' ? 'HOME' : activeTab === 'drishti' ? 'DRISHTI' : 'SAMVAAD'}
        </span>

        <div className="top-header-actions" role="toolbar" aria-label="Theme and Safety Settings">
          <button
            type="button"
            className={`pill-btn ${lightTheme ? 'active' : ''}`}
            onClick={() => {
              const next = !lightTheme;
              setLightTheme(next);
              void speakText(next ? 'Switched to light high-contrast theme.' : 'Switched to dark theme.');
            }}
            aria-label="Toggle Light or Dark Theme"
          >
            <SunMoon size={15} aria-hidden="true" />
            <span>Theme</span>
          </button>

          <button
            type="button"
            className="avatar-btn"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open Safety, Audio and System Settings"
            title="Safety, Privacy & Audio Settings"
          >
            <User size={16} aria-hidden="true" />
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main id="main-content" className="app-main" role="main">
        {micError ? (
          <ErrorView
            message={micError}
            isTranscribing={isTranscribing}
            onRetryMic={() => {
              setMicError(null);
              void toggleListening();
            }}
            onDismiss={() => setMicError(null)}
          />
        ) : (
          <>
            {/* HOME SCREEN */}
            {activeTab === 'overview' && (
              <section className="home-screen" aria-label="Home Dashboard">
                <button
                  type="button"
                  className="cloud-status-pill"
                  onClick={() => setSettingsOpen(true)}
                  title="Inspect backend engine and privacy settings"
                >
                  {offlineMode || !vlmProvider ? (
                    <CloudOff size={15} color="var(--accent)" aria-hidden="true" />
                  ) : (
                    <Cloud size={15} color="var(--accent)" aria-hidden="true" />
                  )}
                  <span>
                    {offlineMode
                      ? 'Offline Local Mode'
                      : vlmProvider
                        ? 'Cloud Vision Active'
                        : healthStatus === 'online'
                          ? 'YOLOv8n Local Active'
                          : 'Backend Offline'}
                  </span>
                </button>

                {/* Language Pills */}
                <div className="lang-row" role="group" aria-label="Select spoken language">
                  {primaryLangs.map(lang => (
                    <button
                      key={lang.code}
                      type="button"
                      className={`lang-pill ${selectedLang === lang.code ? 'active' : ''}`}
                      onClick={() => {
                        setSelectedLang(lang.code);
                        void speakText(`Language changed to ${lang.label}`);
                      }}
                    >
                      {lang.native}
                    </button>
                  ))}
                  <button
                    type="button"
                    className={`lang-pill ${showMoreLangs || extraLangs.some(l => l.code === selectedLang) ? 'active' : ''}`}
                    onClick={() => setShowMoreLangs(prev => !prev)}
                    aria-expanded={showMoreLangs}
                    title="Show Tamil, Telugu and Bengali"
                  >
                    {extraLangs.find(l => l.code === selectedLang)?.native || '+ More'}
                  </button>
                </div>

                {showMoreLangs && (
                  <div className="lang-row" role="group" aria-label="Additional Indian languages">
                    {extraLangs.map(lang => (
                      <button
                        key={lang.code}
                        type="button"
                        className={`lang-pill ${selectedLang === lang.code ? 'active' : ''}`}
                        onClick={() => {
                          setSelectedLang(lang.code);
                          setShowMoreLangs(false);
                          void speakText(`Language changed to ${lang.label}`);
                        }}
                      >
                        {lang.native}
                      </button>
                    ))}
                  </div>
                )}

                {/* Central Mic Action */}
                <div className="mic-hero-wrap">
                  <div className="mic-ring-outer">
                    <button
                      type="button"
                      className={`mic-circle-btn ${isListening ? 'listening' : ''}`}
                      onClick={toggleListening}
                      disabled={isTranscribing}
                      aria-label={isListening ? 'Stop voice listening' : 'Tap and speak'}
                    >
                      {isListening ? <MicOff size={34} /> : <Mic size={34} />}
                    </button>
                  </div>
                  <span className="mic-label">
                    {isTranscribing
                      ? 'Transcribing speech...'
                      : isListening
                        ? 'Listening... Tap to send'
                        : 'Tap and speak'}
                  </span>
                </div>

                {/* Primary Stacked Action Cards */}
                <div className="action-stack">
                  <button
                    type="button"
                    className="home-action-card"
                    onClick={() => {
                      setDrishtiSubMode('vision');
                      drishtiSubModeRef.current = 'vision';
                      pendingVisionActionRef.current = 'scene';
                      switchTab('drishti');
                    }}
                  >
                    <span className="action-icon-box" aria-hidden="true">
                      <Eye size={20} />
                    </span>
                    <span className="action-card-title">Describe what&apos;s around me</span>
                    <ChevronRight size={18} color="var(--text-muted)" aria-hidden="true" />
                  </button>

                  <button
                    type="button"
                    className="home-action-card"
                    onClick={() => {
                      setDrishtiSubMode('ocr');
                      drishtiSubModeRef.current = 'ocr';
                      pendingVisionActionRef.current = 'ocr';
                      switchTab('drishti');
                    }}
                  >
                    <span className="action-icon-box" aria-hidden="true">
                      <FileText size={20} />
                    </span>
                    <span className="action-card-title">Read a label</span>
                    <ChevronRight size={18} color="var(--text-muted)" aria-hidden="true" />
                  </button>

                  <button
                    type="button"
                    className="home-action-card"
                    onClick={() => {
                      switchTab('samvaad');
                      void speakText('Opening Samvaad 8-gesture speech demo.');
                    }}
                  >
                    <span className="action-icon-box" aria-hidden="true">
                      <HandMetal size={20} />
                    </span>
                    <span className="action-card-title">Gesture demo</span>
                    <ChevronRight size={18} color="var(--text-muted)" aria-hidden="true" />
                  </button>
                </div>

                {/* Live Voice & Caption Card */}
                <div className="sahaay-live-box" aria-live="polite">
                  <div className="speaking-label">
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
                      <Volume2 size={14} aria-hidden="true" />
                      SAHAAY
                    </span>
                    {activeSpeechEngine && (
                      <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                        {activeSpeechEngine}{detectedSpeechLang ? ` • ${detectedSpeechLang.toUpperCase()}` : ''}
                      </span>
                    )}
                  </div>
                  {voiceTranscript && (
                    <div style={{ fontSize: '0.82rem', color: 'var(--accent)', fontWeight: 700, marginBottom: '0.25rem' }}>
                      &quot;{voiceTranscript}&quot;
                    </div>
                  )}
                  <p style={{ fontSize: '0.9rem', color: 'var(--text-primary)' }}>
                    {voiceAnnouncement}
                  </p>
                </div>
              </section>
            )}

            {/* DRISHTI TAB (LIVE VISION, CURRENCY & MEDICINE LABEL RESULT) */}
            {activeTab === 'drishti' && (
              <section style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }} aria-label="Drishti Visual Assistant">
                {/* Compact Mode Switcher */}
                <div className="submode-bar" role="tablist" aria-label="Drishti Mode">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={drishtiSubMode === 'vision'}
                    className={`submode-pill ${drishtiSubMode === 'vision' ? 'active' : ''}`}
                    onClick={() => {
                      setDrishtiSubMode('vision');
                      drishtiSubModeRef.current = 'vision';
                      void speakText('Live scene description mode.');
                    }}
                  >
                    <Eye size={14} aria-hidden="true" />
                    <span>Live Scene</span>
                  </button>

                  <button
                    type="button"
                    role="tab"
                    aria-selected={drishtiSubMode === 'ocr'}
                    className={`submode-pill ${drishtiSubMode === 'ocr' ? 'active' : ''}`}
                    onClick={() => {
                      setDrishtiSubMode('ocr');
                      drishtiSubModeRef.current = 'ocr';
                      void speakText('Medicine and label reader mode.');
                    }}
                  >
                    <Pill size={14} aria-hidden="true" />
                    <span>Read Label</span>
                  </button>

                  <button
                    type="button"
                    role="tab"
                    aria-selected={drishtiSubMode === 'currency'}
                    className={`submode-pill ${drishtiSubMode === 'currency' ? 'active' : ''}`}
                    onClick={() => {
                      setDrishtiSubMode('currency');
                      drishtiSubModeRef.current = 'currency';
                      void speakText('Experimental currency mode. Always verify notes by touch.');
                    }}
                  >
                    <Banknote size={14} aria-hidden="true" />
                    <span>Currency</span>
                  </button>
                </div>

                {/* Error Alerts */}
                {visionCameraError && (
                  <div className="medical-banner" role="alert" style={{ justifyContent: 'flex-start', textAlign: 'left' }}>
                    <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                    <span>{visionCameraError}</span>
                  </div>
                )}

                {visionActionError && (
                  <div className="medical-banner" role="alert" style={{ justifyContent: 'flex-start', textAlign: 'left' }}>
                    <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                    <span>{visionActionError}</span>
                  </div>
                )}

                {drishtiSubMode === 'currency' && (
                  <div className="safety-footer-pill" role="alert" style={{ borderColor: '#dc2626' }}>
                    <AlertTriangle size={18} color="#f5c518" style={{ flexShrink: 0 }} />
                    <span>Experimental color cue only — always verify currency by tactile markings.</span>
                  </div>
                )}

                {/* READ LABEL RESULT VIEW (Screen 5 when OCR result is available) */}
                {drishtiSubMode === 'ocr' && ocrResult ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.5rem' }}>
                      <h2 style={{ fontSize: '1.35rem', fontWeight: 800 }}>Medicine Label</h2>
                      <div style={{ display: 'flex', gap: '0.4rem' }}>
                        <button
                          type="button"
                          className="pill-btn"
                          onClick={() => {
                            setOcrResult(null);
                            if (!isVisionCameraActive) void startVisionCamera();
                          }}
                        >
                          <RotateCcw size={14} />
                          <span>Scan New</span>
                        </button>
                      </div>
                    </div>

                    {(ocrResult.is_medical_verification || ocrResult.entities?.dosage || ocrResult.entities?.expiry || ocrResult.entities?.mfg) && (
                      <div className="medical-banner" role="alert">
                        <AlertTriangle size={18} aria-hidden="true" />
                        <span>Confirm with a pharmacist</span>
                      </div>
                    )}

                    {ocrResult.unclear && (
                      <div className="safety-footer-pill" role="alert" style={{ borderColor: 'var(--accent)' }}>
                        <AlertTriangle size={18} color="#f5c518" style={{ flexShrink: 0 }} />
                        <span>
                          Low-confidence scan{ocrResult.ocr_confidence != null ? ` (${ocrResult.ocr_confidence}%)` : ''}. Hold closer in brighter light and say &quot;Try again&quot;.
                        </span>
                      </div>
                    )}

                    {activeHeadline && (
                      <div className="label-field-card">
                        <div className="label-field-title">
                          <FileText size={13} aria-hidden="true" />
                          <span>Name / Headline</span>
                        </div>
                        <div className="label-field-value">{activeHeadline}</div>
                      </div>
                    )}

                    {ocrResult.entities?.dosage && (
                      <div className="label-field-card">
                        <div className="label-field-title">
                          <Clock size={13} aria-hidden="true" />
                          <span>Dosage</span>
                        </div>
                        <div className="label-field-value">{ocrResult.entities.dosage}</div>
                      </div>
                    )}

                    {ocrResult.entities?.expiry && (
                      <div className="label-field-card">
                        <div className="label-field-title">
                          <Calendar size={13} aria-hidden="true" />
                          <span>Expiry</span>
                        </div>
                        <div className="label-field-value">{ocrResult.entities.expiry}</div>
                      </div>
                    )}

                    {ocrResult.entities?.mfg && (
                      <div className="label-field-card">
                        <div className="label-field-title">
                          <Calendar size={13} aria-hidden="true" />
                          <span>Mfg Date</span>
                        </div>
                        <div className="label-field-value">{ocrResult.entities.mfg}</div>
                      </div>
                    )}

                    {ocrResult.entities?.price && (
                      <div className="label-field-card">
                        <div className="label-field-title">
                          <Banknote size={13} aria-hidden="true" />
                          <span>Price</span>
                        </div>
                        <div className="label-field-value">{ocrResult.entities.price}</div>
                      </div>
                    )}

                    {ocrResult.entities?.warning && (
                      <div className="label-field-card" style={{ borderColor: '#dc2626' }}>
                        <div className="label-field-title" style={{ color: '#fca5a5' }}>
                          <AlertTriangle size={13} aria-hidden="true" />
                          <span>Warning</span>
                        </div>
                        <div className="label-field-value">{ocrResult.entities.warning}</div>
                      </div>
                    )}

                    <button
                      type="button"
                      className="btn-amber"
                      onClick={() => void speakText(ocrResult.speech_summary, true)}
                    >
                      <Volume2 size={20} aria-hidden="true" />
                      <span>Read aloud</span>
                    </button>

                    <div className="sahaay-live-box" aria-live="polite">
                      <div className="speaking-label">
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                          <Sparkles size={13} aria-hidden="true" />
                          LIVE CAPTION
                        </span>
                      </div>
                      <p style={{ fontSize: '0.92rem', color: 'var(--text-primary)' }}>
                        Reading: {ocrResult.speech_summary}
                      </p>
                    </div>

                    {ocrResult.full_text && (
                      <details className="label-field-card" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                        <summary style={{ cursor: 'pointer', fontWeight: 700 }}>
                          Raw scanned text{ocrResult.ocr_confidence != null ? ` (${ocrResult.ocr_confidence}%)` : ''}
                        </summary>
                        <p style={{ marginTop: '0.45rem', fontFamily: 'monospace', whiteSpace: 'pre-wrap' }}>
                          {ocrResult.full_text}
                        </p>
                      </details>
                    )}

                    {/* Keep hidden video element mounted if live camera stays running */}
                    <video
                      ref={visionVideoRef}
                      autoPlay
                      playsInline
                      muted
                      style={{ display: 'none' }}
                    />
                  </div>
                ) : (
                  /* LIVE CAMERA SCENE / CURRENCY / PRE-SCAN LABEL VIEW (Screen 3) */
                  <>
                    <div className="camera-stage">
                      {/* 3-Sector Spatial Indicator Bar */}
                      {drishtiSubMode !== 'ocr' && (
                        <div className="sector-bar" aria-label="Object spatial sectors">
                          <div className={`sector-pill ${leftSectorActive ? 'active' : ''}`}>
                            &larr; LEFT
                          </div>
                          <div className={`sector-pill ${aheadSectorActive ? 'active' : ''}`}>
                            &uarr; AHEAD
                          </div>
                          <div className={`sector-pill ${rightSectorActive ? 'active' : ''}`}>
                            &rarr; RIGHT
                          </div>
                        </div>
                      )}

                      {visionResult?.obstacle_alert && (
                        <div
                          role="alert"
                          style={{
                            position: 'absolute',
                            top: '3rem',
                            left: '50%',
                            transform: 'translateX(-50%)',
                            zIndex: 16,
                            background: 'rgba(153, 27, 27, 0.94)',
                            color: '#ffffff',
                            padding: '0.3rem 0.85rem',
                            borderRadius: '9999px',
                            fontSize: '0.75rem',
                            fontWeight: 800,
                            whiteSpace: 'nowrap',
                          }}
                        >
                          Close object cue — use white cane
                        </div>
                      )}

                      <video
                        ref={visionVideoRef}
                        className="camera-video"
                        autoPlay
                        playsInline
                        muted
                        style={{ display: isVisionCameraActive ? 'block' : 'none' }}
                      />
                      <canvas ref={visionCanvasRef} className="bbox-overlay" />

                      {!isVisionCameraActive && (
                        <div style={{ textAlign: 'center', padding: '1.5rem 1.25rem', zIndex: 10 }}>
                          {drishtiSubMode === 'ocr' ? (
                            <Pill size={40} color="var(--accent)" style={{ marginBottom: '0.6rem' }} />
                          ) : (
                            <Camera size={40} color="var(--accent)" style={{ marginBottom: '0.6rem' }} />
                          )}
                          <p style={{ fontWeight: 700, fontSize: '0.98rem', color: '#ffffff' }}>
                            {drishtiSubMode === 'ocr'
                              ? 'Point camera at a medicine or household label'
                              : 'Drishti camera is paused'}
                          </p>
                          <div style={{ display: 'flex', gap: '0.55rem', justifyContent: 'center', marginTop: '0.85rem', flexWrap: 'wrap' }}>
                            <button
                              type="button"
                              className="pill-btn active"
                              onClick={() => void startVisionCamera()}
                            >
                              <Camera size={15} />
                              <span>Start Camera</span>
                            </button>
                            <label className="pill-btn" style={{ cursor: 'pointer' }}>
                              <Smartphone size={15} />
                              <span>Snap Photo</span>
                              <input
                                type="file"
                                accept="image/*"
                                capture="environment"
                                onChange={handleVisionPhoto}
                                style={{ display: 'none' }}
                              />
                            </label>
                          </div>
                        </div>
                      )}

                      {/* Floating Narration Overlay */}
                      <div className="camera-narration-pill" role="status" aria-live="polite">
                        <Sparkles size={16} color="#f5c518" style={{ flexShrink: 0 }} aria-hidden="true" />
                        <span style={{ flex: 1 }}>
                          {isAnalyzingVision
                            ? 'Analyzing view...'
                            : drishtiSubMode === 'ocr'
                              ? 'Hold label steady and tap Describe now or Snap Photo'
                              : visionResult?.narration || 'Tap Describe now or ask what is in front of you'}
                        </span>
                      </div>
                    </div>

                    {visionResult?.vlm_error && (
                      <div style={{ fontSize: '0.78rem', color: '#fca5a5', padding: '0 0.25rem' }}>
                        Cloud fallback ({visionResult.vision_engine || 'local'}): {visionResult.vlm_error}
                      </div>
                    )}

                    {/* 3-Button Drishti Control Row */}
                    <div className="drishti-actions-grid">
                      <button
                        type="button"
                        className="drishti-tile-btn"
                        disabled={isAnalyzingVision}
                        onClick={() => {
                          if (!isVisionCameraActive) {
                            pendingVisionActionRef.current = drishtiSubMode === 'ocr' ? 'ocr' : drishtiSubMode === 'currency' ? 'currency' : 'scene';
                            void startVisionCamera();
                          } else if (drishtiSubMode === 'ocr' && visionVideoRef.current) {
                            const frameUrl = captureVideoFrameDataUrl(visionVideoRef.current, 0.92);
                            if (frameUrl) void runDocumentOCR(frameUrl);
                          } else {
                            void captureAndAnalyzeVision(true);
                          }
                        }}
                      >
                        <Eye size={19} color="var(--accent)" aria-hidden="true" />
                        <span>{isAnalyzingVision ? 'Reading...' : drishtiSubMode === 'ocr' ? 'Read label' : 'Describe now'}</span>
                      </button>

                      <button
                        type="button"
                        className="drishti-tile-btn"
                        onClick={() => void speakText(lastGuidanceRef.current || voiceAnnouncement)}
                      >
                        <RotateCcw size={19} color="var(--accent)" aria-hidden="true" />
                        <span>Repeat</span>
                      </button>

                      <button
                        type="button"
                        className="drishti-tile-btn"
                        onClick={() => {
                          stopAllSpeech();
                          if (isVisionCameraActive) stopVisionCamera();
                        }}
                      >
                        <Square size={18} color="var(--accent)" aria-hidden="true" />
                        <span>Stop</span>
                      </button>
                    </div>

                    {/* Utility Strip for Photo Upload / Flip / Auto-Speak / Typed Q&A */}
                    <div className="utility-row">
                      {isVisionCameraActive && (
                        <button type="button" className="utility-chip" onClick={flipVisionCamera}>
                          <SwitchCamera size={14} />
                          <span>Flip ({visionFacingMode === 'environment' ? 'Back' : 'Front'})</span>
                        </button>
                      )}

                      {isVisionCameraActive && drishtiSubMode !== 'ocr' && (
                        <button
                          type="button"
                          className={`utility-chip ${autoVisionSpeak ? 'active' : ''}`}
                          onClick={() => {
                            const next = !autoVisionSpeak;
                            setAutoVisionSpeak(next);
                            void speakText(next ? 'Auto narration enabled.' : 'Auto narration paused.');
                          }}
                        >
                          <Volume2 size={14} />
                          <span>Auto: {autoVisionSpeak ? 'ON' : 'OFF'}</span>
                        </button>
                      )}

                      <label className="utility-chip" style={{ cursor: 'pointer' }}>
                        <Upload size={14} />
                        <span>Upload</span>
                        <input type="file" accept="image/*" onChange={handleVisionPhoto} style={{ display: 'none' }} />
                      </label>

                      {drishtiSubMode === 'vision' && (
                        <button
                          type="button"
                          className={`utility-chip ${showQuestionBox ? 'active' : ''}`}
                          onClick={() => setShowQuestionBox(prev => !prev)}
                        >
                          <span>Type Question</span>
                        </button>
                      )}

                      {isAnalyzingVision && (
                        <button type="button" className="utility-chip" onClick={retryLastVisionOp}>
                          <Play size={14} />
                          <span>Retry</span>
                        </button>
                      )}
                    </div>

                    {showQuestionBox && drishtiSubMode === 'vision' && (
                      <div style={{ display: 'flex', gap: '0.45rem' }}>
                        <input
                          type="text"
                          value={visionQuestion}
                          onChange={(e) => setVisionQuestion(e.target.value)}
                          placeholder="Ask about scene (e.g. 'Is there a door?')"
                          aria-label="Ask a question about what the camera sees"
                          style={{
                            flex: 1,
                            padding: '0.6rem 0.85rem',
                            borderRadius: '10px',
                            border: '1px solid var(--border-strong)',
                            background: 'var(--bg-card)',
                            color: 'var(--text-primary)',
                            fontSize: '0.88rem',
                          }}
                        />
                        <button
                          type="button"
                          className="pill-btn active"
                          onClick={() => void captureAndAnalyzeVision(true, visionQuestion)}
                        >
                          Ask
                        </button>
                      </div>
                    )}

                    {/* Bottom Mic for Spoken Question */}
                    <div className="mic-hero-wrap">
                      <div className="mic-ring-outer">
                        <button
                          type="button"
                          className={`mic-circle-btn compact ${isListening ? 'listening' : ''}`}
                          onClick={toggleListening}
                          disabled={isTranscribing}
                          aria-label="Ask a question by voice"
                        >
                          {isListening ? <MicOff size={26} /> : <Mic size={26} />}
                        </button>
                      </div>
                      <span className="mic-label" style={{ fontSize: '0.85rem' }}>
                        {isTranscribing ? 'Transcribing...' : isListening ? 'Listening... Tap to ask' : 'Ask a question'}
                      </span>
                    </div>

                    <div className="safety-footer-pill" role="note" style={{ fontSize: '0.78rem' }}>
                      <AlertTriangle size={16} color="#f5c518" style={{ flexShrink: 0 }} />
                      <span>
                        Assistance tool only — never replaces a white cane. Engine: {offlineMode ? 'Offline YOLOv8n' : visionResult?.vision_engine || (vlmProvider || 'YOLOv8n local')}
                      </span>
                    </div>
                  </>
                )}
              </section>
            )}

            {/* SAMVAAD GESTURE TAB (Screen 4) */}
            {activeTab === 'samvaad' && (
              <section style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }} aria-label="Samvaad 8-Gesture Demo">
                <div className="samvaad-top-row">
                  <span className="pill-btn" style={{ cursor: 'default' }}>
                    <HandMetal size={15} color="var(--accent)" aria-hidden="true" />
                    <span>Demo, 8 gestures</span>
                  </span>

                  <button
                    type="button"
                    className="pill-btn"
                    onClick={() => {
                      gestureSequenceRef.current = [];
                      setGestureSequence([]);
                      setComposedSentence(null);
                      setPendingSign(null);
                      setSignResult(null);
                      void speakText('Gesture sequence reset.');
                    }}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    <span>Reset</span>
                  </button>
                </div>

                {signCameraError && (
                  <div className="medical-banner" role="alert" style={{ justifyContent: 'flex-start', textAlign: 'left' }}>
                    <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                    <span>{signCameraError}</span>
                  </div>
                )}

                {/* Samvaad Hand Camera Viewport */}
                <div className="camera-stage">
                  <div className="camera-active-chip">
                    <span className="camera-dot" style={{ background: isSignCameraActive ? 'var(--accent)' : '#71717a' }} />
                    <span>{isSignCameraActive ? 'Camera Active' : 'Camera Off'}</span>
                  </div>

                  <video
                    ref={signVideoRef}
                    className="camera-video"
                    autoPlay
                    playsInline
                    muted
                    style={{ display: isSignCameraActive ? 'block' : 'none' }}
                  />
                  <canvas ref={signCanvasRef} className="bbox-overlay" />

                  {!isSignCameraActive && (
                    <div style={{ textAlign: 'center', padding: '1.5rem 1.25rem', zIndex: 10 }}>
                      <HandMetal size={38} color="var(--accent)" style={{ marginBottom: '0.5rem' }} />
                      <p style={{ fontWeight: 700, fontSize: '0.96rem', color: '#ffffff' }}>
                        8-pose gesture prototype (not full ISL)
                      </p>
                      <button
                        type="button"
                        className="pill-btn active"
                        style={{ marginTop: '0.75rem' }}
                        onClick={() => void startSignCamera()}
                      >
                        <Camera size={15} />
                        <span>Start Hand Camera</span>
                      </button>
                    </div>
                  )}

                  {displayedSign && (
                    <div className="samvaad-word-overlay" aria-live="polite">
                      <div className="samvaad-word-en">
                        {GESTURE_DISPLAY[displayedSign.gesture]?.en.split(' / ')[0] || displayedSign.gesture}
                      </div>
                      <div className="samvaad-word-hi">
                        {GESTURE_DISPLAY[displayedSign.gesture]?.hi || displayedSign.phrase_hi}
                      </div>
                    </div>
                  )}

                  <button
                    type="button"
                    className="camera-fab-amber"
                    onClick={() => {
                      if (!isSignCameraActive) {
                        void startSignCamera();
                      } else {
                        void captureAndAnalyzeSign(false);
                      }
                    }}
                    disabled={isAnalyzingSign}
                    aria-label={isSignCameraActive ? 'Detect gesture from camera' : 'Start hand camera'}
                    title={isSignCameraActive ? 'Capture & detect hand gesture' : 'Start hand camera'}
                  >
                    <Camera size={20} />
                  </button>
                </div>

                {/* Confirmation Prompt When Live Detection Needs Review */}
                {pendingSign && (
                  <div className="surface-card" style={{ borderColor: 'var(--accent)' }} role="region" aria-label="Confirm detected gesture">
                    <div style={{ fontSize: '0.75rem', fontWeight: 800, color: 'var(--accent)', textTransform: 'uppercase' }}>
                      Confirm Detected Gesture
                    </div>
                    <div style={{ fontSize: '1.02rem', fontWeight: 800, margin: '0.2rem 0 0.55rem' }}>
                      {pendingSign.gesture} — {pendingSign.phrase_en} ({pendingSign.phrase_hi})
                    </div>
                    <div style={{ display: 'flex', gap: '0.5rem' }}>
                      <button
                        type="button"
                        className="btn-amber"
                        style={{ padding: '0.6rem 0.9rem', fontSize: '0.88rem' }}
                        onClick={() => confirmPendingSign(pendingSign)}
                      >
                        <CheckCircle2 size={16} />
                        <span>Confirm &amp; Speak</span>
                      </button>
                      <button
                        type="button"
                        className="btn-dark"
                        style={{ padding: '0.6rem 0.9rem', fontSize: '0.88rem' }}
                        onClick={discardPendingSign}
                      >
                        <Trash2 size={16} />
                        <span>Discard</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Recent Gestures Chip Strip */}
                <div>
                  <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-muted)', marginBottom: '0.45rem' }}>
                    Recent Gestures
                  </div>
                  <div className="recent-chips-row">
                    {gestureSequence.length > 0 ? (
                      gestureSequence.map((g, idx) => {
                        const isLatest = idx === gestureSequence.length - 1;
                        return (
                          <button
                            key={`${g}-${idx}`}
                            type="button"
                            className={`recent-chip ${isLatest ? 'active' : ''}`}
                            onClick={() => void speakText(`${GESTURE_DISPLAY[g]?.en || g}. ${GESTURE_DISPLAY[g]?.hi || ''}`)}
                          >
                            {isLatest && <Check size={14} aria-hidden="true" />}
                            <span>{GESTURE_DISPLAY[g]?.short || g}</span>
                          </button>
                        );
                      })
                    ) : (
                      <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                        No confirmed gestures yet — show a pose or test a sample below.
                      </span>
                    )}
                  </div>
                </div>

                {/* Primary Amber Speak CTA */}
                <button
                  type="button"
                  className="btn-amber"
                  onClick={() => {
                    const phrase = composedSentence
                      ? (isHindiOrMarathi ? composedSentence.hi : composedSentence.en)
                      : signResult?.recognized
                        ? (isHindiOrMarathi ? signResult.phrase_hi : signResult.phrase_en)
                        : 'Show a hand gesture or test a sample pose below.';
                    void speakText(phrase, true);
                  }}
                >
                  <Volume2 size={20} aria-hidden="true" />
                  <span>Speak Gesture</span>
                </button>

                {/* Status Box */}
                <div className="surface-card" role="status" aria-live="polite" style={{ fontSize: '0.9rem' }}>
                  {signResult ? (
                    signResult.recognized ? (
                      <span>
                        Detected gesture: <strong>{signResult.phrase_en}</strong> ({signResult.phrase_hi}) • Heuristic match {Math.round(signResult.confidence * 100)}%.
                      </span>
                    ) : (
                      <span style={{ color: '#fbbf24' }}>
                        {signResult.message || `${signResult.gesture}: Hold one of the 8 sample poses clearly in frame.`}
                      </span>
                    )
                  ) : (
                    <span style={{ color: 'var(--text-secondary)' }}>
                      Tap camera to detect a pose, or open 8-pose tester below.
                    </span>
                  )}
                </div>

                {/* Secondary Controls: Auto-Read, Flip, Snap, Upload, 8-Pose Simulator */}
                <div className="utility-row">
                  {isSignCameraActive && (
                    <>
                      <button
                        type="button"
                        className={`utility-chip ${autoSignTrack ? 'active' : ''}`}
                        onClick={toggleAutoSignTracking}
                      >
                        <RotateCcw size={14} />
                        <span>{autoSignTrack ? 'Stop Auto' : 'Auto-Read'}</span>
                      </button>
                      <button type="button" className="utility-chip" onClick={flipSignCamera}>
                        <SwitchCamera size={14} />
                        <span>Flip ({signFacingMode === 'user' ? 'Front' : 'Back'})</span>
                      </button>
                      <button type="button" className="utility-chip" onClick={() => stopSignCamera()}>
                        <CameraOff size={14} />
                        <span>Stop Cam</span>
                      </button>
                    </>
                  )}

                  <label className="utility-chip" style={{ cursor: 'pointer' }}>
                    <Smartphone size={14} />
                    <span>Snap Hand</span>
                    <input type="file" accept="image/*" capture="user" onChange={handleSignPhoto} style={{ display: 'none' }} />
                  </label>

                  <label className="utility-chip" style={{ cursor: 'pointer' }}>
                    <Upload size={14} />
                    <span>Upload</span>
                    <input type="file" accept="image/*" onChange={handleSignPhoto} style={{ display: 'none' }} />
                  </label>

                  <button
                    type="button"
                    className={`utility-chip ${showAllPoses ? 'active' : ''}`}
                    onClick={() => setShowAllPoses(prev => !prev)}
                  >
                    <SlidersHorizontal size={14} />
                    <span>Test 8 Poses</span>
                  </button>
                </div>

                {showAllPoses && (
                  <div className="pose-grid" aria-label="Sample landmark gesture tests">
                    {[
                      { key: 'NAMASTE', title: 'Hello / नमस्ते' },
                      { key: 'HELP', title: 'Help / मदद' },
                      { key: 'WATER', title: 'Water / पानी' },
                      { key: 'THANK_YOU', title: 'Thanks / धन्यवाद' },
                      { key: 'YES', title: 'Yes / हाँ' },
                      { key: 'NO', title: 'No / नहीं' },
                      { key: 'GOOD', title: 'Good / अच्छा' },
                      { key: 'STOP', title: 'Stop / रुकिए' },
                      { key: 'UNSUPPORTED', title: 'Unknown Test' },
                    ].map(item => (
                      <button
                        key={item.key}
                        type="button"
                        className={`pose-btn ${selectedSimGesture === item.key ? 'active' : ''}`}
                        onClick={() => void testSimGesture(item.key)}
                      >
                        <div style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{item.key}</div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.7rem' }}>{item.title}</div>
                      </button>
                    ))}
                  </div>
                )}
              </section>
            )}
          </>
        )}
      </main>

      {/* Bottom Persistent Navigation Bar */}
      <nav className="bottom-nav" aria-label="Primary Navigation">
        <button
          type="button"
          className={`bottom-nav-btn ${activeTab === 'overview' ? 'active' : ''}`}
          onClick={() => switchTab('overview')}
        >
          <Home size={20} aria-hidden="true" />
          <span>Home</span>
        </button>

        <button
          type="button"
          className={`bottom-nav-btn ${activeTab === 'drishti' ? 'active' : ''}`}
          onClick={() => {
            switchTab('drishti');
            void speakText('Navigated to Drishti Visual Assistant.');
          }}
        >
          <Eye size={20} aria-hidden="true" />
          <span>Drishti</span>
        </button>

        <button
          type="button"
          className={`bottom-nav-btn ${activeTab === 'samvaad' ? 'active' : ''}`}
          onClick={() => {
            switchTab('samvaad');
            void speakText('Navigated to Samvaad 8-gesture speech demo.');
          }}
        >
          <HandMetal size={20} aria-hidden="true" />
          <span>Samvaad</span>
        </button>
      </nav>

      {/* Safety, Consent & Accessibility Settings Drawer */}
      <SettingsSheet
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        health={health}
        healthStatus={healthStatus}
        latency={latency}
        offlineMode={offlineMode}
        onToggleOfflineMode={() => {
          const next = !offlineMode;
          setOfflineMode(next);
          offlineModeRef.current = next;
          if (next) setMicEngine('whisper');
          try {
            localStorage.setItem(CONSENT_STORAGE_KEY, next ? 'offline' : 'accepted');
          } catch {
            // Ignore storage errors
          }
          void speakText(next ? 'Offline local mode enabled.' : 'Standard cloud-if-configured mode enabled.');
        }}
        vlmProvider={vlmProvider}
        sarvamAvailable={sarvamAvailable}
        sonarBeepEnabled={sonarBeepEnabled}
        onToggleSonar={() => {
          const next = !sonarBeepEnabled;
          setSonarBeepEnabled(next);
          void speakText(next ? 'Sonar proximity beeps enabled.' : 'Sonar beeps muted.');
        }}
        largeFont={largeFont}
        onToggleLargeFont={() => {
          const next = !largeFont;
          setLargeFont(next);
          void speakText(next ? 'Large accessible text enabled.' : 'Standard text size enabled.');
        }}
        micEngine={micEngine}
        onCycleMicEngine={() => {
          const order: Array<'auto' | 'whisper' | 'browser'> = ['auto', 'whisper', 'browser'];
          const next = order[(order.indexOf(micEngine) + 1) % order.length];
          setMicEngine(next);
          void speakText(`Switched voice engine to ${next}.`);
        }}
        requireSignConfirm={requireSignConfirm}
        onToggleSignConfirm={() => {
          const next = !requireSignConfirm;
          setRequireSignConfirm(next);
          void speakText(next ? 'Confirmation before speaking turned on.' : 'Confirmation before speaking turned off.');
        }}
        onRefreshHealth={checkHealth}
        onOpenConsent={() => {
          setShowConsentModal(true);
          speakConsentPrompt();
        }}
        onWithdrawConsent={withdrawConsent}
        hasConsented={hasConsented}
      />
    </div>
  );
}

export default App;
