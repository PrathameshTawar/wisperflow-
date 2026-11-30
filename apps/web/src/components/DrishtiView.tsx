import type React from 'react';
import {
  AlertTriangle,
  Banknote,
  Calendar,
  Camera,
  Clock,
  Eye,
  FileText,
  Mic,
  MicOff,
  Pill,
  Play,
  RotateCcw,
  Smartphone,
  Sparkles,
  Square,
  SwitchCamera,
  Upload,
  Volume2,
} from 'lucide-react';
import type { UiStrings } from '../i18n';
import type { OCRResponse, VisionResponse } from '../types';

interface DrishtiViewProps {
  strings: UiStrings;
  drishtiSubMode: 'vision' | 'currency' | 'ocr';
  visionCameraError: string | null;
  visionActionError: string | null;
  visionResult: VisionResponse | null;
  ocrResult: OCRResponse | null;
  activeHeadline: string;
  isVisionCameraActive: boolean;
  isAnalyzingVision: boolean;
  visionFacingMode: 'user' | 'environment';
  autoVisionSpeak: boolean;
  showQuestionBox: boolean;
  visionQuestion: string;
  isListening: boolean;
  isTranscribing: boolean;
  offlineMode: boolean;
  vlmProvider: string | null;
  visionVideoRef: React.RefObject<HTMLVideoElement | null>;
  visionCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  onSelectSubMode: (mode: 'vision' | 'currency' | 'ocr') => void;
  onScanNewOcr: () => void;
  onStartCamera: () => void;
  onFlipCamera: () => void;
  onDescribeAction: () => void;
  onRepeatLast: () => void;
  onStopAll: () => void;
  onToggleAutoSpeak: () => void;
  onHandleVisionPhoto: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onToggleQuestionBox: () => void;
  onChangeVisionQuestion: (val: string) => void;
  onAskTypedQuestion: () => void;
  onRetryLastOp: () => void;
  onToggleListening: () => void;
  onSpeakText: (text: string) => void;
}

export function DrishtiView({
  strings,
  drishtiSubMode,
  visionCameraError,
  visionActionError,
  visionResult,
  ocrResult,
  activeHeadline,
  isVisionCameraActive,
  isAnalyzingVision,
  visionFacingMode,
  autoVisionSpeak,
  showQuestionBox,
  visionQuestion,
  isListening,
  isTranscribing,
  offlineMode,
  vlmProvider,
  visionVideoRef,
  visionCanvasRef,
  onSelectSubMode,
  onScanNewOcr,
  onStartCamera,
  onFlipCamera,
  onDescribeAction,
  onRepeatLast,
  onStopAll,
  onToggleAutoSpeak,
  onHandleVisionPhoto,
  onToggleQuestionBox,
  onChangeVisionQuestion,
  onAskTypedQuestion,
  onRetryLastOp,
  onToggleListening,
  onSpeakText,
}: DrishtiViewProps) {
  const leftSectorActive = Boolean(visionResult?.detections?.some((d) => d.sector === 'left'));
  const aheadSectorActive = Boolean(
    visionResult?.detections?.some((d) => d.sector === 'center' || d.sector === 'ahead')
  );
  const rightSectorActive = Boolean(visionResult?.detections?.some((d) => d.sector === 'right'));

  return (
    <section style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }} aria-label="Drishti Visual Assistant">
      <div className="submode-bar" role="tablist" aria-label="Drishti Mode">
        <button
          type="button"
          role="tab"
          aria-selected={drishtiSubMode === 'vision'}
          className={`submode-pill ${drishtiSubMode === 'vision' ? 'active' : ''}`}
          onClick={() => onSelectSubMode('vision')}
        >
          <Eye size={14} aria-hidden="true" />
          <span>{strings.liveScene}</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={drishtiSubMode === 'ocr'}
          className={`submode-pill ${drishtiSubMode === 'ocr' ? 'active' : ''}`}
          onClick={() => onSelectSubMode('ocr')}
        >
          <Pill size={14} aria-hidden="true" />
          <span>{strings.readLabelMode}</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={drishtiSubMode === 'currency'}
          className={`submode-pill ${drishtiSubMode === 'currency' ? 'active' : ''}`}
          onClick={() => onSelectSubMode('currency')}
        >
          <Banknote size={14} aria-hidden="true" />
          <span>{strings.currencyMode}</span>
        </button>
      </div>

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

      {drishtiSubMode === 'ocr' && ocrResult ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.5rem' }}>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 800 }}>{strings.medicineLabel}</h2>
            <button type="button" className="pill-btn" onClick={onScanNewOcr}>
              <RotateCcw size={14} />
              <span>{strings.scanNew}</span>
            </button>
          </div>

          {(ocrResult.is_medical_verification ||
            ocrResult.entities?.dosage ||
            ocrResult.entities?.expiry ||
            ocrResult.entities?.mfg) && (
            <div className="medical-banner" role="alert">
              <AlertTriangle size={18} aria-hidden="true" />
              <span>{strings.confirmPharmacist}</span>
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
                <span>{strings.fieldName}</span>
              </div>
              <div className="label-field-value">{activeHeadline}</div>
            </div>
          )}

          {ocrResult.entities?.dosage && (
            <div className="label-field-card">
              <div className="label-field-title">
                <Clock size={13} aria-hidden="true" />
                <span>{strings.fieldDosage}</span>
              </div>
              <div className="label-field-value">{ocrResult.entities.dosage}</div>
            </div>
          )}

          {ocrResult.entities?.expiry && (
            <div className="label-field-card">
              <div className="label-field-title">
                <Calendar size={13} aria-hidden="true" />
                <span>{strings.fieldExpiry}</span>
              </div>
              <div className="label-field-value">{ocrResult.entities.expiry}</div>
            </div>
          )}

          {ocrResult.entities?.mfg && (
            <div className="label-field-card">
              <div className="label-field-title">
                <Calendar size={13} aria-hidden="true" />
                <span>{strings.fieldMfg}</span>
              </div>
              <div className="label-field-value">{ocrResult.entities.mfg}</div>
            </div>
          )}

          {ocrResult.entities?.price && (
            <div className="label-field-card">
              <div className="label-field-title">
                <Banknote size={13} aria-hidden="true" />
                <span>{strings.fieldPrice}</span>
              </div>
              <div className="label-field-value">{ocrResult.entities.price}</div>
            </div>
          )}

          {ocrResult.entities?.warning && (
            <div className="label-field-card" style={{ borderColor: '#dc2626' }}>
              <div className="label-field-title" style={{ color: '#fca5a5' }}>
                <AlertTriangle size={13} aria-hidden="true" />
                <span>{strings.fieldWarning}</span>
              </div>
              <div className="label-field-value">{ocrResult.entities.warning}</div>
            </div>
          )}

          <button type="button" className="btn-amber" onClick={() => onSpeakText(ocrResult.speech_summary)}>
            <Volume2 size={20} aria-hidden="true" />
            <span>{strings.readAloud}</span>
          </button>

          <div className="sahaay-live-box" aria-live="polite">
            <div className="speaking-label">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                <Sparkles size={13} aria-hidden="true" />
                {strings.liveCaption}
              </span>
            </div>
            <p style={{ fontSize: '0.92rem', color: 'var(--text-primary)' }}>
              {strings.readingPrefix}
              {ocrResult.speech_summary}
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

          <video ref={visionVideoRef} autoPlay playsInline muted style={{ display: 'none' }} />
        </div>
      ) : (
        <>
          <div className="camera-stage">
            {drishtiSubMode !== 'ocr' && (
              <div className="sector-bar" aria-label="Object spatial sectors">
                <div className={`sector-pill ${leftSectorActive ? 'active' : ''}`}>&larr; LEFT</div>
                <div className={`sector-pill ${aheadSectorActive ? 'active' : ''}`}>&uarr; AHEAD</div>
                <div className={`sector-pill ${rightSectorActive ? 'active' : ''}`}>&rarr; RIGHT</div>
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
                  <button type="button" className="pill-btn active" onClick={onStartCamera}>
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
                      onChange={onHandleVisionPhoto}
                      style={{ display: 'none' }}
                    />
                  </label>
                </div>
              </div>
            )}

            <div className="camera-narration-pill" role="status" aria-live="polite">
              <Sparkles size={16} color="#f5c518" style={{ flexShrink: 0 }} aria-hidden="true" />
              <span style={{ flex: 1 }}>
                {isAnalyzingVision
                  ? 'Analyzing view...'
                  : drishtiSubMode === 'ocr'
                    ? 'Hold label steady and tap Read label or Snap Photo'
                    : visionResult?.narration || 'Tap Describe now or ask what is in front of you'}
              </span>
            </div>
          </div>

          {visionResult?.vlm_error && (
            <div style={{ fontSize: '0.78rem', color: '#fca5a5', padding: '0 0.25rem' }}>
              Cloud fallback ({visionResult.vision_engine || 'local'}): {visionResult.vlm_error}
            </div>
          )}

          <div className="drishti-actions-grid">
            <button
              type="button"
              className="drishti-tile-btn"
              disabled={isAnalyzingVision}
              onClick={onDescribeAction}
            >
              <Eye size={19} color="var(--accent)" aria-hidden="true" />
              <span>
                {isAnalyzingVision
                  ? 'Reading...'
                  : drishtiSubMode === 'ocr'
                    ? strings.readLabelBtn
                    : strings.describeNow}
              </span>
            </button>

            <button type="button" className="drishti-tile-btn" onClick={onRepeatLast}>
              <RotateCcw size={19} color="var(--accent)" aria-hidden="true" />
              <span>{strings.repeat}</span>
            </button>

            <button type="button" className="drishti-tile-btn" onClick={onStopAll}>
              <Square size={18} color="var(--accent)" aria-hidden="true" />
              <span>{strings.stop}</span>
            </button>
          </div>

          <div className="utility-row">
            {isVisionCameraActive && (
              <button type="button" className="utility-chip" onClick={onFlipCamera}>
                <SwitchCamera size={14} />
                <span>Flip ({visionFacingMode === 'environment' ? 'Back' : 'Front'})</span>
              </button>
            )}

            {isVisionCameraActive && drishtiSubMode !== 'ocr' && (
              <button
                type="button"
                className={`utility-chip ${autoVisionSpeak ? 'active' : ''}`}
                onClick={onToggleAutoSpeak}
              >
                <Volume2 size={14} />
                <span>Auto: {autoVisionSpeak ? 'ON' : 'OFF'}</span>
              </button>
            )}

            <label className="utility-chip" style={{ cursor: 'pointer' }}>
              <Upload size={14} />
              <span>Upload</span>
              <input type="file" accept="image/*" onChange={onHandleVisionPhoto} style={{ display: 'none' }} />
            </label>

            {drishtiSubMode === 'vision' && (
              <button
                type="button"
                className={`utility-chip ${showQuestionBox ? 'active' : ''}`}
                onClick={onToggleQuestionBox}
              >
                <span>Type Question</span>
              </button>
            )}

            {isAnalyzingVision && (
              <button type="button" className="utility-chip" onClick={onRetryLastOp}>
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
                onChange={(e) => onChangeVisionQuestion(e.target.value)}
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
              <button type="button" className="pill-btn active" onClick={onAskTypedQuestion}>
                Ask
              </button>
            </div>
          )}

          <div className="mic-hero-wrap">
            <div className="mic-ring-outer">
              <button
                type="button"
                className={`mic-circle-btn compact ${isListening ? 'listening' : ''}`}
                onClick={onToggleListening}
                disabled={isTranscribing}
                aria-label={strings.askQuestion}
              >
                {isListening ? <MicOff size={26} /> : <Mic size={26} />}
              </button>
            </div>
            <span className="mic-label" style={{ fontSize: '0.85rem' }}>
              {isTranscribing ? strings.transcribing : isListening ? strings.listening : strings.askQuestion}
            </span>
          </div>

          <div className="safety-footer-pill" role="note" style={{ fontSize: '0.78rem' }}>
            <AlertTriangle size={16} color="#f5c518" style={{ flexShrink: 0 }} />
            <span>
              {strings.caneNotice} Engine: {offlineMode ? 'Offline YOLOv8n' : visionResult?.vision_engine || vlmProvider || 'YOLOv8n local'}
            </span>
          </div>
        </>
      )}
    </section>
  );
}
