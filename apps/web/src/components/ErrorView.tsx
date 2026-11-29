import { Mic, MicOff, X } from 'lucide-react';

interface ErrorViewProps {
  message: string;
  isTranscribing: boolean;
  onRetryMic: () => void;
  onDismiss: () => void;
}

export function ErrorView({
  message,
  isTranscribing,
  onRetryMic,
  onDismiss,
}: ErrorViewProps) {
  return (
    <div className="error-view" role="alert" aria-live="assertive">
      <div className="mic-off-circle" aria-hidden="true">
        <MicOff size={30} />
      </div>

      <h2 style={{ fontSize: '1.3rem', fontWeight: 800, maxWidth: '300px', lineHeight: 1.3 }}>
        {message}
      </h2>

      <button
        type="button"
        className="btn-amber"
        onClick={onRetryMic}
        disabled={isTranscribing}
      >
        <Mic size={19} aria-hidden="true" />
        <span>Tap to Retry Mic</span>
      </button>

      <div className="surface-card" style={{ width: '100%', fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
        {message}
      </div>

      <button type="button" className="utility-chip" onClick={onDismiss}>
        <X size={14} />
        <span>Dismiss and go back</span>
      </button>
    </div>
  );
}
