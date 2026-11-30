import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  Mic,
  MicOff,
  Trash2,
  Volume2,
  WifiOff,
} from 'lucide-react';
import type { UiStrings } from '../i18n';

interface ConsentViewProps {
  strings: UiStrings;
  hasConsented: boolean;
  hasCloudBackend: boolean;
  isListening: boolean;
  isTranscribing: boolean;
  selectedLang: string;
  onAcceptCloud: () => void;
  onAcceptOffline: () => void;
  onSpeakNotice: () => void;
  onToggleVoice: () => void;
  onWithdrawConsent: () => void;
}

export function ConsentView({
  strings,
  hasConsented,
  hasCloudBackend,
  isListening,
  isTranscribing,
  selectedLang,
  onAcceptCloud,
  onAcceptOffline,
  onSpeakNotice,
  onToggleVoice,
  onWithdrawConsent,
}: ConsentViewProps) {
  const spokenSummary =
    selectedLang === 'hi'
      ? '"नमस्ते। मैं सहाय हूँ, आपका वॉइस असिस्टेंट। जारी रखने के लिए हाँ दबाएँ, या ऑफलाइन लोकल मोड चुनें।"'
      : selectedLang === 'mr'
        ? '"नमस्कार. मी सहाय आहे, तुमचा व्हॉइस असिस्टंट. पुढे जाण्यासाठी होय दाबा, किंवा ऑफलाइन मोड निवडा."'
        : '"Namaste. I am Sahaay, your voice assistant. Tap Yes to continue, or No for offline mode."';

  const bodyDescription =
    selectedLang === 'hi'
      ? hasCloudBackend
        ? 'आस-पास का दृश्य और लेबल पढ़ने के लिए कैमरा फ्रेम और आवाज़ क्लाउड विज़न सर्वर पर भेजे जा सकते हैं (कोई फोटो सेव नहीं होती)।'
        : 'फिलहाल लोकल मॉडल (YOLOv8n + Whisper) चल रहे हैं। कोई क्लाउड की सक्रिय नहीं है और कोई फोटो सेव नहीं होती।'
      : selectedLang === 'mr'
        ? hasCloudBackend
          ? 'सभोवतालचा परिसर आणि लेबल वाचण्यासाठी कॅमेरा फ्रेम व आवाज क्लाउड व्हिजन सर्व्हरवर पाठवले जाऊ शकतात (कोणताही फोटो साठवला जात नाही).'
          : 'सध्या लोकल मॉडेल्स (YOLOv8n + Whisper) कार्यरत आहेत. कोणतीही क्लाउड की सुरू नाही आणि फोटो साठवले जात नाहीत.'
        : hasCloudBackend
          ? 'To describe your surroundings and read labels aloud, camera frames and voice audio may be sent securely to a configured cloud vision or speech service without storing frames.'
          : 'Currently running with local fallback models (YOLOv8n + Whisper) on your server. No external cloud keys are enabled, and no frames are saved.';

  return (
    <div className="app-shell">
      <div className="consent-page" role="dialog" aria-modal="true" aria-labelledby="consent-title">
        <div className="speaking-banner">
          <div className="speaking-label">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
              <Volume2 size={15} aria-hidden="true" />
              {strings.sahaaySpeaking}
            </span>
            <button
              type="button"
              onClick={onSpeakNotice}
              style={{
                fontSize: '0.72rem',
                fontWeight: 700,
                textDecoration: 'underline',
                color: 'var(--text-secondary)',
              }}
            >
              {strings.replay}
            </button>
          </div>
          <p className="speaking-quote">{spokenSummary}</p>
        </div>

        <div className="welcome-card">
          <div className="eye-emblem" aria-hidden="true">
            <Eye size={28} />
          </div>

          <h1 id="consent-title" className="welcome-heading">
            {strings.welcomeTitle}
          </h1>

          <p className="welcome-body">{bodyDescription}</p>

          <button
            type="button"
            className="btn-amber"
            autoFocus
            onClick={onAcceptCloud}
          >
            <CheckCircle2 size={19} aria-hidden="true" />
            <span>{strings.yesContinue}</span>
          </button>

          <button
            type="button"
            className="btn-dark"
            onClick={onAcceptOffline}
          >
            <WifiOff size={18} aria-hidden="true" />
            <span>{strings.noOffline}</span>
          </button>

          <div className="utility-row" style={{ width: '100%', paddingTop: '0.25rem' }}>
            <button
              type="button"
              className={`utility-chip ${isListening ? 'active' : ''}`}
              onClick={onToggleVoice}
              disabled={isTranscribing}
            >
              {isListening ? <MicOff size={15} /> : <Mic size={15} />}
              <span>{isTranscribing ? strings.listening : isListening ? strings.stop : strings.sayYesVoice}</span>
            </button>

            {hasConsented && (
              <button
                type="button"
                className="utility-chip"
                onClick={onWithdrawConsent}
                style={{ color: '#fca5a5', borderColor: 'rgba(239, 68, 68, 0.5)' }}
              >
                <Trash2 size={15} />
                <span>{strings.withdrawConsent}</span>
              </button>
            )}
          </div>
        </div>

        <div className="safety-footer-pill" role="note">
          <AlertTriangle size={20} color="#f5c518" style={{ flexShrink: 0 }} aria-hidden="true" />
          <span>{strings.caneNotice}</span>
        </div>
      </div>
    </div>
  );
}
