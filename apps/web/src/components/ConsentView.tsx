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

interface ConsentViewProps {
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
      ? '"नमस्ते। मैं सहाय हूँ, आपका वॉइस असिस्टेंट। जारी रखने के लिए हाँ दबाएँ, या ऑफलाइन लोकल मोड के लिए नहीं चुनें।"'
      : '"Namaste. I am Sahaay, your voice assistant. Tap Yes to continue, or No for offline mode."';

  return (
    <div className="app-shell">
      <div className="consent-page" role="dialog" aria-modal="true" aria-labelledby="consent-title">
        {/* Top Speaking Banner */}
        <div className="speaking-banner">
          <div className="speaking-label">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
              <Volume2 size={15} aria-hidden="true" />
              SAHAAY SPEAKING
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
              Replay
            </button>
          </div>
          <p className="speaking-quote">{spokenSummary}</p>
        </div>

        {/* Central Welcome & Consent Card */}
        <div className="welcome-card">
          <div className="eye-emblem" aria-hidden="true">
            <Eye size={28} />
          </div>

          <h1 id="consent-title" className="welcome-heading">
            Namaste. I am Sahaay, your voice assistant.
          </h1>

          <p className="welcome-body">
            {hasCloudBackend
              ? 'To describe your surroundings and read labels aloud, camera frames and voice audio may be sent securely to a configured cloud vision or speech service without storing frames.'
              : 'Currently running with local fallback models (YOLOv8n + Whisper) on your server. No external cloud keys are enabled, and no frames are saved.'}
          </p>

          <button
            type="button"
            className="btn-amber"
            autoFocus
            onClick={onAcceptCloud}
          >
            <CheckCircle2 size={19} aria-hidden="true" />
            <span>Yes, continue</span>
          </button>

          <button
            type="button"
            className="btn-dark"
            onClick={onAcceptOffline}
          >
            <WifiOff size={18} aria-hidden="true" />
            <span>No, use offline mode</span>
          </button>

          <div className="utility-row" style={{ width: '100%', paddingTop: '0.25rem' }}>
            <button
              type="button"
              className={`utility-chip ${isListening ? 'active' : ''}`}
              onClick={onToggleVoice}
              disabled={isTranscribing}
            >
              {isListening ? <MicOff size={15} /> : <Mic size={15} />}
              <span>{isTranscribing ? 'Listening...' : isListening ? 'Stop Mic' : 'Say "Yes" by Voice'}</span>
            </button>

            {hasConsented && (
              <button
                type="button"
                className="utility-chip"
                onClick={onWithdrawConsent}
                style={{ color: '#fca5a5', borderColor: 'rgba(239, 68, 68, 0.5)' }}
              >
                <Trash2 size={15} />
                <span>Withdraw Consent</span>
              </button>
            )}
          </div>
        </div>

        {/* Bottom Safety Disclaimer Card */}
        <div className="safety-footer-pill" role="note">
          <AlertTriangle size={20} color="#f5c518" style={{ flexShrink: 0 }} aria-hidden="true" />
          <span>Assistance tool only. Not a replacement for a white cane.</span>
        </div>
      </div>
    </div>
  );
}
