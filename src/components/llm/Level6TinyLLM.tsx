import { useEffect, useMemo, useRef, useState } from 'react';
import {
  encodeTokens,
  HELD_OUT_UNSEEN_PROMPTS,
  isUnseenPhrase,
  LLM_VOCAB,
  TRAINING_CORPUS,
} from '../../ml/llmCorpus';
import { createTrainedTinyLLM, getEncodedTrainingCorpus } from '../../ml/pretrainedLLM';
import { TinyTransformer } from '../../ml/tinyTransformer';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { LossSparkline } from '../shared/LossSparkline';
import { RangeSlider } from '../shared/RangeSlider';

const LEVEL6_TOUR: TourStep[] = [
  {
    title: 'Generalizing to a Phrase Never Seen in Training',
    body: '"the bird saw the mouse and" was deliberately excluded from the training sentences (expand the list at the bottom to verify!). Yet our Tiny LLM locks ~99% attention onto "bird" and predicts "flew"!',
  },
  {
    title: 'Proof: Turn Off Word Order (Position)',
    body: 'We just disabled Positional Encoding! Without knowing which animal came first, attention splits between "bird" and "mouse" — and the #1 prediction collapses from "flew" to "hid"!',
  },
  {
    title: 'Generating Text One Token at a Time',
    body: 'Turning Position back ON restores "flew" — we appended it to form "the bird saw the mouse and flew", and now the model predicts "." at 100% to cleanly end the sentence.',
  },
  {
    title: 'Watch the Tiny LLM Train From Scratch Live',
    body: 'We reset all weights to random noise and started live training in your browser! Watch loss drop as basic rhythm emerges first, followed by long-range subject matching ("bird … flew").',
  },
];

const SEEN_PRESETS: { label: string; words: string[] }[] = [
  { label: 'the dog saw the cat and', words: ['the', 'dog', 'saw', 'the', 'cat', 'and'] },
  { label: 'the cat chased the mouse near the', words: ['the', 'cat', 'chased', 'the', 'mouse', 'near', 'the'] },
  { label: 'the bird', words: ['the', 'bird'] },
];

const VISIBLE_VOCAB = LLM_VOCAB.filter((w) => w !== '<BOS>');

export function Level6TinyLLM() {
  const seedRef = useRef(42);
  const modelRef = useRef<TinyTransformer>(createTrainedTinyLLM(42, 45));
  const encodedCorpus = useMemo(() => getEncodedTrainingCorpus(), []);

  const [version, setVersion] = useState(0);
  // Start right on a genuinely UNSEEN held-out phrase so generalization hits immediately!
  const [promptWords, setPromptWords] = useState<string[]>([
    ...HELD_OUT_UNSEEN_PROMPTS[0].prompt,
  ]);
  const [inspectIdx, setInspectIdx] = useState<number | null>(null);
  const [temperature, setTemperature] = useState(0.5);
  const [disablePosition, setDisablePosition] = useState(false);

  // Live generation & live training state
  const [isGenerating, setIsGenerating] = useState(false);
  const [isTrainingLive, setIsTrainingLive] = useState(false);
  const [lossHistory, setLossHistory] = useState<number[]>([]);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    setIsGenerating(false);
    setIsTrainingLive(false);
    setInspectIdx(null);
    if (idx === 0) {
      modelRef.current = createTrainedTinyLLM(42, 45);
      setDisablePosition(false);
      setTemperature(0.5);
      setPromptWords([...HELD_OUT_UNSEEN_PROMPTS[0].prompt]);
      setLossHistory([]);
      setVersion((v) => v + 1);
    } else if (idx === 1) {
      modelRef.current = createTrainedTinyLLM(42, 45);
      setPromptWords([...HELD_OUT_UNSEEN_PROMPTS[0].prompt]);
      setDisablePosition(true);
      setVersion((v) => v + 1);
    } else if (idx === 2) {
      modelRef.current = createTrainedTinyLLM(42, 45);
      setDisablePosition(false);
      setPromptWords([...HELD_OUT_UNSEEN_PROMPTS[0].prompt, 'flew']);
      setVersion((v) => v + 1);
    } else {
      setPromptWords([...HELD_OUT_UNSEEN_PROMPTS[0].prompt]);
      setDisablePosition(false);
      seedRef.current += 11;
      modelRef.current = new TinyTransformer({ seed: seedRef.current });
      setLossHistory([]);
      setVersion((v) => v + 1);
      setIsTrainingLive(true);
    }
  };

  const model = modelRef.current;

  const activeWords = promptWords.length > 0 ? promptWords : ['the'];
  const tokenIds = useMemo(() => encodeTokens(activeWords, true), [activeWords]);

  const trace = useMemo(
    () => model.forward(tokenIds, { disablePosition, temperature }),
    [model, tokenIds, disablePosition, temperature, version]
  );

  // Attention row for the inspected token (defaults to the last token in the prompt)
  const focusWordIdx =
    inspectIdx !== null && inspectIdx < activeWords.length ? inspectIdx : activeWords.length - 1;
  const rawAttnRow = trace.attn[focusWordIdx + 1] ?? [];
  const visibleAttn = useMemo(() => {
    const slice = activeWords.map((_, i) => (i <= focusWordIdx ? rawAttnRow[i + 1] ?? 0 : 0));
    const sum = slice.reduce((a, b) => a + b, 0) || 1;
    return slice.map((v) => v / sum);
  }, [activeWords, focusWordIdx, rawAttnRow]);

  const lastProbs = trace.probs[trace.probs.length - 1] ?? [];
  const rankedNext = useMemo(() => {
    return LLM_VOCAB.map((word, id) => ({ word, id, prob: lastProbs[id] ?? 0 }))
      .filter((x) => x.word !== '<BOS>')
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 6);
  }, [lastProbs]);

  const unseen = useMemo(() => isUnseenPhrase(activeWords), [activeWords]);
  const matchingHeldOut = useMemo(
    () => HELD_OUT_UNSEEN_PROMPTS.find((h) => h.prompt.join(' ') === activeWords.join(' ')),
    [activeWords]
  );

  const sampleNextWord = (): string => {
    // Low temperature -> deterministic argmax; higher temperature -> probabilistic sampling
    if (temperature <= 0.25) {
      return rankedNext[0]?.word ?? '.';
    }
    const r = Math.random();
    let acc = 0;
    for (let id = 1; id < lastProbs.length; id++) {
      acc += lastProbs[id];
      if (r <= acc) return LLM_VOCAB[id];
    }
    return rankedNext[0]?.word ?? '.';
  };

  const stepGenerateOneWord = () => {
    if (activeWords.length >= model.maxSeqLen - 1) return;
    if (activeWords[activeWords.length - 1] === '.') return;
    const nextW = sampleNextWord();
    setInspectIdx(null);
    setPromptWords((prev) => [...(prev.length > 0 ? prev : ['the']), nextW]);
  };

  // Auto-finish sentence loop
  useEffect(() => {
    if (!isGenerating) return;
    if (
      activeWords.length >= model.maxSeqLen - 1 ||
      activeWords[activeWords.length - 1] === '.'
    ) {
      setIsGenerating(false);
      return;
    }
    const id = window.setTimeout(() => {
      stepGenerateOneWord();
    }, 520);
    return () => window.clearTimeout(id);
  }, [isGenerating, activeWords, version, temperature, disablePosition]);

  // Live training from scratch loop
  const resetAndTrainLive = () => {
    setIsGenerating(false);
    setIsTrainingLive(false);
    setDisablePosition(false);
    seedRef.current += 11;
    modelRef.current = new TinyTransformer({ seed: seedRef.current });
    setLossHistory([]);
    setVersion((v) => v + 1);
    setIsTrainingLive(true);
  };

  useEffect(() => {
    if (!isTrainingLive) return;
    const id = window.setInterval(() => {
      const m = modelRef.current;
      const loss = m.trainEpoch(encodedCorpus, {
        learningRate: 0.035,
        weightDecay: 0.005,
        batchSize: 16,
      });
      setLossHistory((h) => [...h, loss]);
      setVersion((v) => v + 1);
      if (m.epoch >= 45) {
        setIsTrainingLive(false);
      }
    }, 75);
    return () => window.clearInterval(id);
  }, [isTrainingLive, encodedCorpus]);

  // Attention Arc SVG geometry
  const svgW = 660;
  const svgH = 205;
  const tokenY = 158;
  const tokenX = (idx: number, count: number) => {
    if (count === 1) return svgW / 2;
    const padX = Math.max(46, Math.min(72, 340 / count));
    return padX + (idx / (count - 1)) * (svgW - padX * 2);
  };

  const canExtend =
    activeWords.length < model.maxSeqLen - 1 && activeWords[activeWords.length - 1] !== '.';

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div>
          <strong style={{ fontSize: '0.92rem', color: '#0f172a' }}>
            Live 16-Word Tiny Transformer
          </strong>
          <div style={{ fontSize: '0.78rem', color: '#64748b' }}>
            Embeddings + Position + Self-Attention + MLP → Next-Word Probabilities
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.9rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${tourActive ? 'btn-primary' : 'btn-soft'}`}
            onClick={() => {
              if (tourActive) {
                setTourActive(false);
                setTourAutoPlay(false);
                setIsTrainingLive(false);
              } else {
                setTourActive(true);
                setTourAutoPlay(false);
                applyTourStep(0);
              }
            }}
          >
            {tourActive ? 'Exit Walkthrough' : '▶ Walk Me Through This'}
          </button>
          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">Epoch</span>
              <span className="metric-value">{model.epoch}/45</span>
            </div>
            <div className="metric">
              <span className="metric-label">Word Order (Position)</span>
              <span className={`metric-value ${disablePosition ? 'coral' : 'blue'}`}>
                {disablePosition ? 'OFF' : 'ON'}
              </span>
            </div>
            <div className="metric">
              <span className="metric-label">Top Next Word</span>
              <span className="metric-value blue">
                "{rankedNext[0]?.word}" ({Math.round((rankedNext[0]?.prob ?? 0) * 100)}%)
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive && (
          <GuidedTourBar
            steps={LEVEL6_TOUR}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyTourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={() => {
              setTourActive(false);
              setTourAutoPlay(false);
              setIsTrainingLive(false);
            }}
          />
        )}
        {/* Preset Prompt Bar: Unseen vs Seen */}
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '0.55rem',
            padding: '0.8rem 0.95rem',
            marginBottom: '1rem',
            borderRadius: 10,
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
            <span
              style={{
                fontSize: '0.74rem',
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
                color: '#047857',
              }}
            >
              ✨ Unseen Phrases (Never in Training):
            </span>
            {HELD_OUT_UNSEEN_PROMPTS.map((tc) => {
              const label = tc.prompt.join(' ');
              const active = activeWords.join(' ') === label;
              return (
                <button
                  key={label}
                  type="button"
                  className={`btn btn-sm ${active ? 'btn-primary' : 'btn-soft'}`}
                  onClick={() => {
                    setIsGenerating(false);
                    setInspectIdx(null);
                    setPromptWords([...tc.prompt]);
                  }}
                >
                  "{label} …"
                </button>
              );
            })}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
            <span
              style={{
                fontSize: '0.74rem',
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
                color: '#64748b',
              }}
            >
              Seen / Short Starters:
            </span>
            {SEEN_PRESETS.map((p) => {
              const active = activeWords.join(' ') === p.label;
              return (
                <button
                  key={p.label}
                  type="button"
                  className={`btn btn-sm ${active ? 'btn-primary' : ''}`}
                  onClick={() => {
                    setIsGenerating(false);
                    setInspectIdx(null);
                    setPromptWords([...p.words]);
                  }}
                >
                  "{p.label} …"
                </button>
              );
            })}
          </div>
        </div>

        {/* Dynamic Generalization / Ablation Status Banner */}
        <div
          className="try-banner"
          style={
            disablePosition
              ? { background: '#fff7ed', borderColor: '#fed7aa' }
              : unseen
                ? { background: '#ecfdf5', borderColor: '#a7f3d0' }
                : undefined
          }
        >
          {disablePosition ? (
            <span>
              <strong style={{ color: '#c2410c' }}>Word Order (Position) is OFF:</strong> Without
              position stamps, the model loses track of which animal is the subject vs. the object —
              watch its confidence drop or pick the wrong action! Flip Position back{' '}
              <strong>ON</strong> to compare.
            </span>
          ) : matchingHeldOut ? (
            <span>
              <strong style={{ color: '#047857' }}>✨ Unseen phrase — never in training data!</strong>{' '}
              {matchingHeldOut.explanation}
            </span>
          ) : unseen ? (
            <span>
              <strong style={{ color: '#047857' }}>✨ Unseen phrase — never in training data!</strong>{' '}
              Because the model learned reusable word embeddings and attention rules (instead of
              memorizing full sentences), it can still predict sensible continuations.
            </span>
          ) : (
            <span>
              <strong>Prompt in progress:</strong> Click <strong>Predict Next Word (+1)</strong> or{' '}
              <strong>Generate Sentence</strong> to watch the Tiny LLM write one token at a time, or
              try clicking an <strong>Unseen Phrase</strong> above!
            </span>
          )}
        </div>

        {/* Main 2-column stage: Live Attention Sentence + Next-Word Probability Bars */}
        <div className="l2-layout">
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">
                  Current Sentence &amp; Live Attention (From "{activeWords[focusWordIdx]}")
                </h3>
                <div className="canvas-panel-sub">
                  Click any token to inspect its backward attention · Add your own words below
                </div>
              </div>
              <span
                style={{
                  fontSize: '0.73rem',
                  fontWeight: 700,
                  padding: '0.2rem 0.55rem',
                  borderRadius: 999,
                  background: unseen ? '#ecfdf5' : '#f1f5f9',
                  color: unseen ? '#047857' : '#475569',
                  border: unseen ? '1px solid #a7f3d0' : '1px solid #cbd5e1',
                }}
              >
                {unseen ? '✨ Never seen in training' : 'Familiar prefix'}
              </span>
            </div>

            <svg
              role="img"
              aria-label="Live self-attention arcs across the current prompt tokens"
              viewBox={`0 0 ${svgW} ${svgH}`}
              style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
            >
              {activeWords.map((w, s) => {
                if (s > focusWordIdx) return null;
                const weight = visibleAttn[s] ?? 0;
                const x1 = tokenX(focusWordIdx, activeWords.length);
                const x2 = tokenX(s, activeWords.length);
                const dist = Math.abs(focusWordIdx - s);
                const arcHeight = s === focusWordIdx ? 30 : 32 + dist * 20;
                const midX = (x1 + x2) / 2;
                const ctrlY = Math.max(16, tokenY - 22 - arcHeight);
                const pct = Math.round(weight * 100);
                const pathD =
                  s === focusWordIdx
                    ? `M ${x1 - 9} ${tokenY - 18} C ${x1 - 22} ${tokenY - 56}, ${x1 + 22} ${tokenY - 56}, ${x1 + 9} ${tokenY - 18}`
                    : `M ${x1} ${tokenY - 18} Q ${midX} ${ctrlY} ${x2} ${tokenY - 18}`;

                return (
                  <g key={`arc-${w}-${s}`}>
                    <path
                      d={pathD}
                      fill="none"
                      stroke={disablePosition ? '#ea580c' : '#2563eb'}
                      strokeWidth={1 + weight * 8}
                      strokeOpacity={0.12 + weight * 0.85}
                      strokeLinecap="round"
                    />
                    {pct >= 14 && (
                      <g
                        transform={`translate(${s === focusWordIdx ? x1 : midX}, ${
                          s === focusWordIdx ? tokenY - 52 : (tokenY - 18 + ctrlY) / 2
                        })`}
                      >
                        <rect
                          x={-17}
                          y={-8.5}
                          width={34}
                          height={17}
                          rx={8.5}
                          fill={pct >= 30 ? (disablePosition ? '#ea580c' : '#2563eb') : '#eff6ff'}
                          stroke={disablePosition ? '#fed7aa' : '#bfdbfe'}
                        />
                        <text
                          textAnchor="middle"
                          y={3.5}
                          fontSize="9.5"
                          fontWeight="700"
                          fontFamily="JetBrains Mono, monospace"
                          fill={pct >= 30 ? '#ffffff' : '#1d4ed8'}
                        >
                          {pct}%
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}

              {activeWords.map((w, idx) => {
                const cx = tokenX(idx, activeWords.length);
                const pillW = Math.min(76, Math.max(48, (svgW - 60) / Math.max(activeWords.length, 4) - 8));
                const isFocus = idx === focusWordIdx;
                const isFuture = idx > focusWordIdx;
                const isStrong = !isFuture && (visibleAttn[idx] ?? 0) >= 0.25;

                return (
                  <g
                    key={`${w}-${idx}`}
                    transform={`translate(${cx - pillW / 2}, ${tokenY - 16})`}
                    style={{ cursor: 'pointer' }}
                    onClick={() => setInspectIdx(idx === activeWords.length - 1 ? null : idx)}
                  >
                    <foreignObject width={pillW} height={42} style={{ overflow: 'visible' }}>
                      <div
                        style={{
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          gap: 2,
                          opacity: isFuture ? 0.35 : 1,
                        }}
                      >
                        <div
                          style={{
                            width: '100%',
                            textAlign: 'center',
                            padding: '4px 3px',
                            borderRadius: 7,
                            fontWeight: 700,
                            fontSize: activeWords.length > 8 ? 11.5 : 13,
                            background: isFocus
                              ? '#2563eb'
                              : isStrong
                                ? '#eff6ff'
                                : '#ffffff',
                            color: isFocus ? '#ffffff' : isStrong ? '#1d4ed8' : '#0f172a',
                            border: isFocus
                              ? '2px solid #1d4ed8'
                              : isStrong
                                ? '2px solid #2563eb'
                                : '1.5px solid #cbd5e1',
                          }}
                        >
                          {w}
                        </div>
                        <span style={{ fontSize: 9, color: '#64748b', fontWeight: 600 }}>
                          {isFuture ? 'masked' : `#${idx + 1}`}
                        </span>
                      </div>
                    </foreignObject>
                  </g>
                );
              })}
            </svg>

            {/* Build-your-own prompt chips */}
            <div style={{ marginTop: '0.65rem', paddingTop: '0.65rem', borderTop: '1px solid #e2e8f0' }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: '0.35rem',
                }}
              >
                <span className="metric-label">Click Words to Build or Edit Prompt</span>
                <div style={{ display: 'flex', gap: '0.35rem' }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={promptWords.length <= 1}
                    onClick={() => {
                      setIsGenerating(false);
                      setInspectIdx(null);
                      setPromptWords((p) => p.slice(0, -1));
                    }}
                  >
                    ← Backspace
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      setIsGenerating(false);
                      setInspectIdx(null);
                      setPromptWords(['the']);
                    }}
                  >
                    Clear to "the"
                  </button>
                </div>
              </div>
              <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap' }}>
                {VISIBLE_VOCAB.map((w) => (
                  <button
                    key={w}
                    type="button"
                    className="btn btn-sm"
                    disabled={activeWords.length >= model.maxSeqLen - 1}
                    style={{ padding: '0.2rem 0.5rem', minBlockSize: 28, fontSize: '0.78rem' }}
                    onClick={() => {
                      setIsGenerating(false);
                      setInspectIdx(null);
                      setPromptWords((prev) => [...prev, w]);
                    }}
                  >
                    + {w}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Right: Live Next-Word Probability Bars + Loss Sparkline */}
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">Next-Word Predictions</h3>
                <div className="canvas-panel-sub">
                  Click any predicted word to append it to the sentence
                </div>
              </div>
            </div>

            <div className="prob-list" style={{ marginTop: '0.35rem' }}>
              {rankedNext.map((item, idx) => {
                const pct = Math.round(item.prob * 100);
                return (
                  <button
                    key={item.word}
                    type="button"
                    disabled={!canExtend}
                    onClick={() => {
                      setIsGenerating(false);
                      setInspectIdx(null);
                      setPromptWords((prev) => [...prev, item.word]);
                    }}
                    className="prob-row"
                    style={{
                      gridTemplateColumns: '68px 1fr 44px',
                      border: 0,
                      background: 'transparent',
                      padding: '2px 0',
                      cursor: canExtend ? 'pointer' : 'default',
                      textAlign: 'left',
                    }}
                  >
                    <span className={`prob-label ${idx === 0 ? 'top' : ''}`}>{item.word}</span>
                    <div className="prob-bar-track">
                      <div
                        className={`prob-bar-fill ${idx === 0 ? 'top' : ''}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className="prob-pct">{pct}%</span>
                  </button>
                );
              })}
            </div>

            <div style={{ marginTop: '0.9rem' }}>
              <RangeSlider
                label="Creativity (Temperature)"
                value={temperature}
                min={0.15}
                max={1.6}
                step={0.05}
                displayValue={
                  temperature <= 0.3
                    ? `${temperature.toFixed(2)} (Focused)`
                    : temperature >= 1.1
                      ? `${temperature.toFixed(2)} (Wild)`
                      : `${temperature.toFixed(2)} (Balanced)`
                }
                onChange={setTemperature}
              />
            </div>

            {lossHistory.length > 0 && (
              <div style={{ marginTop: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                <LossSparkline trainHistory={lossHistory} width={180} height={46} />
                <div style={{ fontSize: '0.75rem', color: '#64748b' }}>
                  <strong style={{ color: '#2563eb' }}>Live Training Loss:</strong>{' '}
                  {lossHistory[lossHistory.length - 1]?.toFixed(2)}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Bottom Controls Bar */}
        <div className="controls-bar">
          <button
            type="button"
            className="btn btn-primary"
            disabled={!canExtend || isGenerating || isTrainingLive}
            onClick={stepGenerateOneWord}
          >
            Predict Next Word (+1)
          </button>
          <button
            type="button"
            className="btn btn-soft"
            disabled={!canExtend || isTrainingLive}
            onClick={() => setIsGenerating((g) => !g)}
          >
            {isGenerating ? 'Stop Generating' : 'Generate Full Sentence'}
          </button>
          <button
            type="button"
            className={`btn ${disablePosition ? 'btn-coral' : 'btn-toggle'}`}
            aria-pressed={disablePosition}
            onClick={() => setDisablePosition((v) => !v)}
          >
            Word Order (Position): {disablePosition ? 'OFF' : 'ON'}
          </button>
          <button type="button" className="btn" onClick={resetAndTrainLive}>
            {isTrainingLive ? 'Restart Training From Scratch' : 'Reset & Watch LLM Train Live'}
          </button>
        </div>

        {/* Collapsible Corpus Inspector so skeptics can verify held-out phrases are truly unseen! */}
        <details
          style={{
            marginTop: '0.9rem',
            padding: '0.65rem 0.9rem',
            borderRadius: 10,
            border: '1px solid #e2e8f0',
            background: '#f8fafc',
            fontSize: '0.82rem',
            color: '#334155',
          }}
        >
          <summary style={{ cursor: 'pointer', fontWeight: 600, color: '#0f172a' }}>
            Verify for yourself: Peek at all {TRAINING_CORPUS.length} training sentences
          </summary>
          <p style={{ margin: '0.5rem 0', fontSize: '0.79rem', color: '#64748b' }}>
            Notice that held-out phrases like <code>the bird saw the mouse and</code>,{' '}
            <code>the mouse saw the dog and</code>, and <code>the dog chased the mouse and</code>{' '}
            never appear below — yet the Tiny LLM generalizes to them accurately!
          </p>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(230px, 1fr))',
              gap: '0.25rem 0.75rem',
              fontFamily: 'JetBrains Mono, monospace',
              fontSize: '0.73rem',
              color: '#475569',
              maxHeight: 170,
              overflowY: 'auto',
              paddingTop: '0.25rem',
            }}
          >
            {TRAINING_CORPUS.map((s, idx) => (
              <div key={idx}>{s.join(' ')}</div>
            ))}
          </div>
        </details>
      </div>
    </div>
  );
}
