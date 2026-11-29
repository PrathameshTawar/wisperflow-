import {
  CheckCircle2,
  Maximize2,
  Mic,
  Radio,
  RefreshCw,
  ShieldAlert,
  Trash2,
  WifiOff,
  X,
} from 'lucide-react';
import type { HealthData } from '../types';

interface SettingsSheetProps {
  open: boolean;
  onClose: () => void;
  health: HealthData | null;
  healthStatus: 'loading' | 'online' | 'offline';
  latency: number | null;
  offlineMode: boolean;
  onToggleOfflineMode: () => void;
  vlmProvider: string | null;
  sarvamAvailable: boolean;
  sonarBeepEnabled: boolean;
  onToggleSonar: () => void;
  largeFont: boolean;
  onToggleLargeFont: () => void;
  micEngine: 'auto' | 'whisper' | 'browser';
  onCycleMicEngine: () => void;
  requireSignConfirm: boolean;
  onToggleSignConfirm: () => void;
  onRefreshHealth: () => void;
  onOpenConsent: () => void;
  onWithdrawConsent: () => void;
  hasConsented: boolean;
}

export function SettingsSheet({
  open,
  onClose,
  health,
  healthStatus,
  latency,
  offlineMode,
  onToggleOfflineMode,
  vlmProvider,
  sarvamAvailable,
  sonarBeepEnabled,
  onToggleSonar,
  largeFont,
  onToggleLargeFont,
  micEngine,
  onCycleMicEngine,
  requireSignConfirm,
  onToggleSignConfirm,
  onRefreshHealth,
  onOpenConsent,
  onWithdrawConsent,
  hasConsented,
}: SettingsSheetProps) {
  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Safety, Accessibility and Backend Settings"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 80,
        background: 'rgba(0, 0, 0, 0.72)',
        display: 'flex',
        alignItems: 'flex-end',
        justifyContent: 'center',
      }}
      onClick={onClose}
    >
      <div
        className="surface-card"
        style={{
          width: '100%',
          maxWidth: '480px',
          borderBottomLeftRadius: 0,
          borderBottomRightRadius: 0,
          maxHeight: '86vh',
          overflowY: 'auto',
          display: 'flex',
          flexDirection: 'column',
          gap: '0.85rem',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 800 }}>Safety, Audio &amp; System</h2>
          <button type="button" className="pill-btn" onClick={onClose} aria-label="Close settings">
            <X size={16} />
            <span>Close</span>
          </button>
        </div>

        {/* Backend Health Box */}
        <div className="label-field-card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem' }}>
          <div>
            <div className="label-field-title">Backend Status</div>
            <div style={{ fontSize: '0.88rem', fontWeight: 700 }}>
              {healthStatus === 'online'
                ? `Connected (${latency ?? 0}ms • v${health?.version ?? '0.2'})`
                : healthStatus === 'loading'
                  ? 'Checking backend...'
                  : 'Server Offline'}
            </div>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '0.2rem' }}>
              Vision: {offlineMode ? 'Local Offline Only (YOLOv8n)' : vlmProvider ? `${vlmProvider.toUpperCase()} + YOLOv8n` : 'YOLOv8n Local'} • Speech: {offlineMode ? 'Whisper / Browser' : sarvamAvailable ? 'Sarvam + Whisper' : 'Whisper Local'}
            </div>
          </div>
          <button type="button" className="pill-btn" onClick={onRefreshHealth} aria-label="Refresh backend status">
            <RefreshCw size={15} />
          </button>
        </div>

        {/* Quick Toggles */}
        <button type="button" className="home-action-card" onClick={onToggleOfflineMode}>
          <div className="action-icon-box">
            <WifiOff size={20} />
          </div>
          <div style={{ flex: 1 }}>
            <div className="action-card-title">Privacy Mode</div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
              {offlineMode ? 'Offline Local Only (no cloud VLM/Sarvam)' : 'Standard (uses cloud if server key configured)'}
            </div>
          </div>
          <span className={`pill-btn ${offlineMode ? 'active' : ''}`}>{offlineMode ? 'Offline' : 'Auto'}</span>
        </button>

        <button type="button" className="home-action-card" onClick={onToggleSonar}>
          <div className="action-icon-box">
            <Radio size={20} />
          </div>
          <div style={{ flex: 1 }}>
            <div className="action-card-title">Sonar Proximity Beeps</div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Audio chime pitch rises for close obstacles</div>
          </div>
          <span className={`pill-btn ${sonarBeepEnabled ? 'active' : ''}`}>{sonarBeepEnabled ? 'ON' : 'OFF'}</span>
        </button>

        <button type="button" className="home-action-card" onClick={onCycleMicEngine}>
          <div className="action-icon-box">
            <Mic size={20} />
          </div>
          <div style={{ flex: 1 }}>
            <div className="action-card-title">Voice Input Engine</div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Tap to cycle Auto / Whisper AI / Browser</div>
          </div>
          <span className="pill-btn active">{micEngine === 'auto' ? 'Auto' : micEngine === 'whisper' ? 'Whisper' : 'Browser'}</span>
        </button>

        <button type="button" className="home-action-card" onClick={onToggleLargeFont}>
          <div className="action-icon-box">
            <Maximize2 size={20} />
          </div>
          <div style={{ flex: 1 }}>
            <div className="action-card-title">Large Accessible Text</div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Increases base font size across screens</div>
          </div>
          <span className={`pill-btn ${largeFont ? 'active' : ''}`}>{largeFont ? 'Large' : 'Normal'}</span>
        </button>

        <button type="button" className="home-action-card" onClick={onToggleSignConfirm}>
          <div className="action-icon-box">
            <CheckCircle2 size={20} />
          </div>
          <div style={{ flex: 1 }}>
            <div className="action-card-title">Samvaad Confirm Before Speak</div>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Verify live hand pose before speaking aloud</div>
          </div>
          <span className={`pill-btn ${requireSignConfirm ? 'active' : ''}`}>{requireSignConfirm ? 'ON' : 'OFF'}</span>
        </button>

        {/* Privacy & Consent Actions */}
        <div style={{ display: 'flex', gap: '0.6rem', paddingTop: '0.25rem' }}>
          <button
            type="button"
            className="btn-dark"
            onClick={() => {
              onClose();
              onOpenConsent();
            }}
          >
            <ShieldAlert size={17} />
            <span>Consent Notice</span>
          </button>
          {hasConsented && (
            <button
              type="button"
              className="btn-dark"
              onClick={() => {
                onClose();
                onWithdrawConsent();
              }}
              style={{ borderColor: '#dc2626', color: '#fca5a5' }}
            >
              <Trash2 size={17} />
              <span>Withdraw</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
