export interface LanguageOption {
  code: 'en' | 'hi' | 'ta' | 'te' | 'bn' | 'mr';
  label: string;
  native: string;
  speechCode: string;
}

export const LANGUAGES: LanguageOption[] = [
  { code: 'en', label: 'English', native: 'English', speechCode: 'en-IN' },
  { code: 'hi', label: 'Hindi', native: 'हिन्दी', speechCode: 'hi-IN' },
  { code: 'ta', label: 'Tamil', native: 'தமிழ்', speechCode: 'ta-IN' },
  { code: 'te', label: 'Telugu', native: 'తెలుగు', speechCode: 'te-IN' },
  { code: 'bn', label: 'Bengali', native: 'বাংলা', speechCode: 'bn-IN' },
  { code: 'mr', label: 'Marathi', native: 'मराठी', speechCode: 'mr-IN' },
];

export const CONSENT_STORAGE_KEY = 'sahaay_consent_v1';

export const CONSENT_SPOKEN_EN =
  'Notice: SAHAAY AI is an assistance tool only and never replaces a white cane, guide dog, or mobility training. When a cloud AI key is enabled, captured camera frames and voice audio are sent to Google, Anthropic, or Sarvam servers without storing frames. Tap Yes, I Agree or say Yes to continue.';

export const CONSENT_SPOKEN_HI =
  'सूचना: सहाय एआई केवल एक सहायक टूल है और सफेद छड़ी या गाइड डॉग की जगह नहीं ले सकता। क्लाउड एआई सक्रिय होने पर कैमरा और आवाज़ का डेटा बाहरी सर्वर पर भेजा जाता है और सर्वर पर कोई फोटो सहेजी नहीं जाती। जारी रखने के लिए हाँ बोलें या Agree दबाएँ।';

export const VISION_TIMEOUT_MS = 18000;
export const TTS_TIMEOUT_MS = 10000;
export const SIGN_TIMEOUT_MS = 10000;
export const SPEECH_TIMEOUT_MS = 20000;
