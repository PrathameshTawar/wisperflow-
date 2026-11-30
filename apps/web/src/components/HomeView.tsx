import {
  ChevronRight,
  Cloud,
  CloudOff,
  Eye,
  FileText,
  HandMetal,
  Mic,
  MicOff,
  Volume2,
} from 'lucide-react';
import type { LanguageOption } from '../constants';
import type { UiStrings } from '../i18n';

interface HomeViewProps {
  strings: UiStrings;
  offlineMode: boolean;
  vlmProvider: string | null;
  healthStatus: 'loading' | 'online' | 'offline';
  primaryLangs: LanguageOption[];
  extraLangs: LanguageOption[];
  selectedLang: string;
  showMoreLangs: boolean;
  isListening: boolean;
  isTranscribing: boolean;
  activeSpeechEngine: string | null;
  detectedSpeechLang: string | null;
  voiceTranscript: string;
  voiceAnnouncement: string;
  onOpenSettings: () => void;
  onSelectLang: (lang: LanguageOption) => void;
  onToggleMoreLangs: () => void;
  onToggleListening: () => void;
  onDescribeAround: () => void;
  onReadLabel: () => void;
  onOpenSamvaad: () => void;
}

export function HomeView({
  strings,
  offlineMode,
  vlmProvider,
  healthStatus,
  primaryLangs,
  extraLangs,
  selectedLang,
  showMoreLangs,
  isListening,
  isTranscribing,
  activeSpeechEngine,
  detectedSpeechLang,
  voiceTranscript,
  voiceAnnouncement,
  onOpenSettings,
  onSelectLang,
  onToggleMoreLangs,
  onToggleListening,
  onDescribeAround,
  onReadLabel,
  onOpenSamvaad,
}: HomeViewProps) {
  const statusLabel = offlineMode
    ? strings.offlineMode
    : vlmProvider
      ? strings.cloudActive
      : healthStatus === 'online'
        ? strings.localActive
        : strings.backendOffline;

  return (
    <section className="home-screen" aria-label="Home Dashboard">
      <button
        type="button"
        className="cloud-status-pill"
        onClick={onOpenSettings}
        title="Inspect backend engine and privacy settings"
      >
        {offlineMode || !vlmProvider ? (
          <CloudOff size={15} color="var(--accent)" aria-hidden="true" />
        ) : (
          <Cloud size={15} color="var(--accent)" aria-hidden="true" />
        )}
        <span>{statusLabel}</span>
      </button>

      <div className="lang-row" role="group" aria-label="Select spoken language">
        {primaryLangs.map((lang) => (
          <button
            key={lang.code}
            type="button"
            className={`lang-pill ${selectedLang === lang.code ? 'active' : ''}`}
            onClick={() => onSelectLang(lang)}
          >
            {lang.native}
          </button>
        ))}
        <button
          type="button"
          className={`lang-pill ${showMoreLangs || extraLangs.some((l) => l.code === selectedLang) ? 'active' : ''}`}
          onClick={onToggleMoreLangs}
          aria-expanded={showMoreLangs}
          title="Show Tamil, Telugu and Bengali"
        >
          {extraLangs.find((l) => l.code === selectedLang)?.native || strings.moreLangs}
        </button>
      </div>

      {showMoreLangs && (
        <div className="lang-row" role="group" aria-label="Additional Indian languages">
          {extraLangs.map((lang) => (
            <button
              key={lang.code}
              type="button"
              className={`lang-pill ${selectedLang === lang.code ? 'active' : ''}`}
              onClick={() => {
                onSelectLang(lang);
                onToggleMoreLangs();
              }}
            >
              {lang.native}
            </button>
          ))}
        </div>
      )}

      <div className="mic-hero-wrap">
        <div className="mic-ring-outer">
          <button
            type="button"
            className={`mic-circle-btn ${isListening ? 'listening' : ''}`}
            onClick={onToggleListening}
            disabled={isTranscribing}
            aria-label={isListening ? strings.stop : strings.tapAndSpeak}
          >
            {isListening ? <MicOff size={34} /> : <Mic size={34} />}
          </button>
        </div>
        <span className="mic-label">
          {isTranscribing ? strings.transcribing : isListening ? strings.listening : strings.tapAndSpeak}
        </span>
      </div>

      <div className="action-stack">
        <button type="button" className="home-action-card" onClick={onDescribeAround}>
          <span className="action-icon-box" aria-hidden="true">
            <Eye size={20} />
          </span>
          <span className="action-card-title">{strings.describeAround}</span>
          <ChevronRight size={18} color="var(--text-muted)" aria-hidden="true" />
        </button>

        <button type="button" className="home-action-card" onClick={onReadLabel}>
          <span className="action-icon-box" aria-hidden="true">
            <FileText size={20} />
          </span>
          <span className="action-card-title">{strings.readLabel}</span>
          <ChevronRight size={18} color="var(--text-muted)" aria-hidden="true" />
        </button>

        <button type="button" className="home-action-card" onClick={onOpenSamvaad}>
          <span className="action-icon-box" aria-hidden="true">
            <HandMetal size={20} />
          </span>
          <span className="action-card-title">{strings.gestureDemo}</span>
          <ChevronRight size={18} color="var(--text-muted)" aria-hidden="true" />
        </button>
      </div>

      <div className="sahaay-live-box" aria-live="polite">
        <div className="speaking-label">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
            <Volume2 size={14} aria-hidden="true" />
            SAHAAY
          </span>
          {activeSpeechEngine && (
            <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
              {activeSpeechEngine}
              {detectedSpeechLang ? ` • ${detectedSpeechLang.toUpperCase()}` : ''}
            </span>
          )}
        </div>
        {voiceTranscript && (
          <div style={{ fontSize: '0.82rem', color: 'var(--accent)', fontWeight: 700, marginBottom: '0.25rem' }}>
            &quot;{voiceTranscript}&quot;
          </div>
        )}
        <p style={{ fontSize: '0.9rem', color: 'var(--text-primary)' }}>{voiceAnnouncement}</p>
      </div>
    </section>
  );
}
