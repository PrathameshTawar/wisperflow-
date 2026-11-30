import type React from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  Check,
  CheckCircle2,
  HandMetal,
  RotateCcw,
  SlidersHorizontal,
  Smartphone,
  SwitchCamera,
  Trash2,
  Upload,
  Volume2,
} from 'lucide-react';
import type { UiStrings } from '../i18n';
import type { SignPrediction } from '../types';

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

interface SamvaadViewProps {
  strings: UiStrings;
  signCameraError: string | null;
  isSignCameraActive: boolean;
  isAnalyzingSign: boolean;
  signFacingMode: 'user' | 'environment';
  autoSignTrack: boolean;
  signResult: SignPrediction | null;
  pendingSign: SignPrediction | null;
  gestureSequence: string[];
  composedSentence: { en: string; hi: string } | null;
  isHindiOrMarathi: boolean;
  showAllPoses: boolean;
  selectedSimGesture: string;
  signVideoRef: React.RefObject<HTMLVideoElement | null>;
  signCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  onReset: () => void;
  onStartCamera: () => void;
  onStopCamera: () => void;
  onFlipCamera: () => void;
  onCaptureSign: () => void;
  onToggleAutoTrack: () => void;
  onConfirmPendingSign: (sign: SignPrediction) => void;
  onDiscardPendingSign: () => void;
  onSpeakPhrase: (text: string) => void;
  onHandleSignPhoto: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onToggleShowAllPoses: () => void;
  onTestSimGesture: (key: string) => void;
}

export function SamvaadView({
  strings,
  signCameraError,
  isSignCameraActive,
  isAnalyzingSign,
  signFacingMode,
  autoSignTrack,
  signResult,
  pendingSign,
  gestureSequence,
  composedSentence,
  isHindiOrMarathi,
  showAllPoses,
  selectedSimGesture,
  signVideoRef,
  signCanvasRef,
  onReset,
  onStartCamera,
  onStopCamera,
  onFlipCamera,
  onCaptureSign,
  onToggleAutoTrack,
  onConfirmPendingSign,
  onDiscardPendingSign,
  onSpeakPhrase,
  onHandleSignPhoto,
  onToggleShowAllPoses,
  onTestSimGesture,
}: SamvaadViewProps) {
  const displayedSign = pendingSign ?? (signResult?.recognized ? signResult : null);

  return (
    <section style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }} aria-label="Samvaad 8-Gesture Demo">
      <div className="samvaad-top-row">
        <span className="pill-btn" style={{ cursor: 'default' }}>
          <HandMetal size={15} color="var(--accent)" aria-hidden="true" />
          <span>{strings.demoScope}</span>
        </span>

        <button type="button" className="pill-btn" onClick={onReset}>
          <RotateCcw size={14} aria-hidden="true" />
          <span>{strings.reset}</span>
        </button>
      </div>

      {signCameraError && (
        <div className="medical-banner" role="alert" style={{ justifyContent: 'flex-start', textAlign: 'left' }}>
          <AlertTriangle size={18} style={{ flexShrink: 0 }} />
          <span>{signCameraError}</span>
        </div>
      )}

      <div className="camera-stage">
        <div className="camera-active-chip">
          <span className="camera-dot" style={{ background: isSignCameraActive ? 'var(--accent)' : '#71717a' }} />
          <span>{isSignCameraActive ? strings.cameraActive : strings.cameraOff}</span>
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
              onClick={onStartCamera}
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
          onClick={() => (isSignCameraActive ? onCaptureSign() : onStartCamera())}
          disabled={isAnalyzingSign}
          aria-label={isSignCameraActive ? 'Detect gesture from camera' : 'Start hand camera'}
          title={isSignCameraActive ? 'Capture & detect hand gesture' : 'Start hand camera'}
        >
          <Camera size={20} />
        </button>
      </div>

      {pendingSign && (
        <div className="surface-card" style={{ borderColor: 'var(--accent)' }} role="region" aria-label="Confirm detected gesture">
          <div style={{ fontSize: '0.75rem', fontWeight: 800, color: 'var(--accent)', textTransform: 'uppercase' }}>
            {strings.confirmGesture}
          </div>
          <div style={{ fontSize: '1.02rem', fontWeight: 800, margin: '0.2rem 0 0.55rem' }}>
            {pendingSign.gesture} — {pendingSign.phrase_en} ({pendingSign.phrase_hi})
          </div>
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            <button
              type="button"
              className="btn-amber"
              style={{ padding: '0.6rem 0.9rem', fontSize: '0.88rem' }}
              onClick={() => onConfirmPendingSign(pendingSign)}
            >
              <CheckCircle2 size={16} />
              <span>{strings.confirmAndSpeak}</span>
            </button>
            <button
              type="button"
              className="btn-dark"
              style={{ padding: '0.6rem 0.9rem', fontSize: '0.88rem' }}
              onClick={onDiscardPendingSign}
            >
              <Trash2 size={16} />
              <span>{strings.discard}</span>
            </button>
          </div>
        </div>
      )}

      <div>
        <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-muted)', marginBottom: '0.45rem' }}>
          {strings.recentGestures}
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
                  onClick={() => onSpeakPhrase(`${GESTURE_DISPLAY[g]?.en || g}. ${GESTURE_DISPLAY[g]?.hi || ''}`)}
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

      <button
        type="button"
        className="btn-amber"
        onClick={() => {
          const phrase = composedSentence
            ? isHindiOrMarathi
              ? composedSentence.hi
              : composedSentence.en
            : signResult?.recognized
              ? isHindiOrMarathi
                ? signResult.phrase_hi
                : signResult.phrase_en
              : 'Show a hand gesture or test a sample pose below.';
          onSpeakPhrase(phrase);
        }}
      >
        <Volume2 size={20} aria-hidden="true" />
        <span>{strings.speakGesture}</span>
      </button>

      <div className="surface-card" role="status" aria-live="polite" style={{ fontSize: '0.9rem' }}>
        {signResult ? (
          signResult.recognized ? (
            <span>
              Detected gesture: <strong>{signResult.phrase_en}</strong> ({signResult.phrase_hi}) • Heuristic match{' '}
              {Math.round(signResult.confidence * 100)}%.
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

      <div className="utility-row">
        {isSignCameraActive && (
          <>
            <button
              type="button"
              className={`utility-chip ${autoSignTrack ? 'active' : ''}`}
              onClick={onToggleAutoTrack}
            >
              <RotateCcw size={14} />
              <span>{autoSignTrack ? 'Stop Auto' : 'Auto-Read'}</span>
            </button>
            <button type="button" className="utility-chip" onClick={onFlipCamera}>
              <SwitchCamera size={14} />
              <span>Flip ({signFacingMode === 'user' ? 'Front' : 'Back'})</span>
            </button>
            <button type="button" className="utility-chip" onClick={onStopCamera}>
              <CameraOff size={14} />
              <span>Stop Cam</span>
            </button>
          </>
        )}

        <label className="utility-chip" style={{ cursor: 'pointer' }}>
          <Smartphone size={14} />
          <span>Snap Hand</span>
          <input type="file" accept="image/*" capture="user" onChange={onHandleSignPhoto} style={{ display: 'none' }} />
        </label>

        <label className="utility-chip" style={{ cursor: 'pointer' }}>
          <Upload size={14} />
          <span>Upload</span>
          <input type="file" accept="image/*" onChange={onHandleSignPhoto} style={{ display: 'none' }} />
        </label>

        <button
          type="button"
          className={`utility-chip ${showAllPoses ? 'active' : ''}`}
          onClick={onToggleShowAllPoses}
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
          ].map((item) => (
            <button
              key={item.key}
              type="button"
              className={`pose-btn ${selectedSimGesture === item.key ? 'active' : ''}`}
              onClick={() => onTestSimGesture(item.key)}
            >
              <div style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{item.key}</div>
              <div style={{ color: 'var(--text-muted)', fontSize: '0.7rem' }}>{item.title}</div>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
