import { useEffect } from 'react';

export interface TourStep {
  title: string;
  body: string;
}

interface GuidedTourBarProps {
  steps: TourStep[];
  currentIdx: number;
  autoPlay: boolean;
  onSelectStep: (idx: number) => void;
  onToggleAutoPlay: () => void;
  onExit: () => void;
  autoAdvanceMs?: number;
}

export function GuidedTourBar({
  steps,
  currentIdx,
  autoPlay,
  onSelectStep,
  onToggleAutoPlay,
  onExit,
  autoAdvanceMs = 4800,
}: GuidedTourBarProps) {
  const step = steps[currentIdx];
  const isLast = currentIdx >= steps.length - 1;

  useEffect(() => {
    if (!autoPlay) return;
    if (isLast) {
      onToggleAutoPlay();
      return;
    }
    const id = window.setTimeout(() => {
      onSelectStep(currentIdx + 1);
    }, autoAdvanceMs);
    return () => window.clearTimeout(id);
  }, [autoPlay, currentIdx, isLast, autoAdvanceMs, onSelectStep, onToggleAutoPlay]);

  if (!step) return null;

  return (
    <div className="tour-bar" role="region" aria-label="Guided interactive walkthrough" aria-live="polite">
      <div className="tour-bar-top">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span className="tour-badge">
            Walkthrough · Step {currentIdx + 1} of {steps.length}
          </span>
          <strong style={{ fontSize: '0.92rem', color: '#0f172a' }}>{step.title}</strong>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexWrap: 'wrap' }}>
          <div className="tour-dots" role="group" aria-label="Walkthrough steps">
            {steps.map((s, idx) => (
              <button
                key={s.title}
                type="button"
                aria-label={`Go to step ${idx + 1}: ${s.title}`}
                aria-current={idx === currentIdx ? 'step' : undefined}
                className={`tour-dot ${idx === currentIdx ? 'active' : idx < currentIdx ? 'done' : ''}`}
                onClick={() => onSelectStep(idx)}
              />
            ))}
          </div>
          <button
            type="button"
            className={`btn btn-sm ${autoPlay ? 'btn-coral' : 'btn-soft'}`}
            onClick={onToggleAutoPlay}
          >
            {autoPlay ? 'Pause Tour' : 'Auto-Play'}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={currentIdx === 0}
            onClick={() => onSelectStep(Math.max(0, currentIdx - 1))}
          >
            ← Prev
          </button>
          {isLast ? (
            <button type="button" className="btn btn-sm btn-primary" onClick={onExit}>
              Done — Explore Manually
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => onSelectStep(currentIdx + 1)}
            >
              Next →
            </button>
          )}
          <button type="button" className="btn btn-sm" onClick={onExit}>
            Exit
          </button>
        </div>
      </div>

      <p className="tour-body">{step.body}</p>
    </div>
  );
}
