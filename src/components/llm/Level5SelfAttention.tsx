import { useMemo, useState } from 'react';
import { encodeTokens, LLM_VOCAB } from '../../ml/llmCorpus';
import { getSharedTinyLLM } from '../../ml/pretrainedLLM';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';

type Level5Stage = '5a' | '5b';

const LEVEL5_TOUR: TourStep[] = [
  {
    title: 'Jumping Straight Over a Distractor',
    body: 'Look at the bright blue attention arc from "and" in "the bird saw the mouse and": it leaps right over the distractor "mouse" to put ~99% focus on "bird" (Slot #2), predicting "flew"!',
  },
  {
    title: 'Change One Word 5 Slots Back',
    body: 'We swapped ONLY the subject ("bird" → "dog") while keeping "saw the mouse and" identical. Watch the attention arc lock onto "dog" and flip the top prediction from "flew" to "barked"!',
  },
  {
    title: 'Without Attention, It’s Just Guessing',
    body: 'Turning off Self-Attention so the model only sees "and" forces a flat 25% blind guess across all four actions — showing why looking back across the sentence is the core Transformer breakthrough.',
  },
  {
    title: 'Context Physically Shifts Word Meaning',
    body: 'In "we walked to the money bank", self-attention directs 70% weight to "money" — physically pulling "bank"’s meaning vector out of the neutral middle and into the Finance cluster!',
  },
];

const SUBJECTS = ['dog', 'bird', 'mouse', 'cat'] as const;
const DISTRACTORS = ['cat', 'mouse', 'dog', 'bird'] as const;

export function Level5SelfAttention() {
  const [stage, setStage] = useState<Level5Stage>('5a');
  const model = useMemo(() => getSharedTinyLLM(), []);

  // 5A: Real live self-attention on long-range subject tracking
  const [subject, setSubject] = useState<(typeof SUBJECTS)[number]>('bird');
  const [distractor, setDistractor] = useState<(typeof DISTRACTORS)[number]>('mouse');
  const [focusWordIdx, setFocusWordIdx] = useState<number>(5); // index in visible words (5 = "and")
  const [noAttentionCompare, setNoAttentionCompare] = useState(false);

  // 5B: Context shifts meaning ("river bank" vs "money bank")
  const [contextWord, setContextWord] = useState<'river' | 'money'>('river');

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    if (idx === 0) {
      setStage('5a');
      setSubject('bird');
      setDistractor('mouse');
      setFocusWordIdx(5);
      setNoAttentionCompare(false);
    } else if (idx === 1) {
      setStage('5a');
      setSubject('dog');
      setDistractor('mouse');
      setFocusWordIdx(5);
      setNoAttentionCompare(false);
    } else if (idx === 2) {
      setStage('5a');
      setNoAttentionCompare(true);
    } else {
      setStage('5b');
      setContextWord('money');
    }
  };

  const safeDistractor = distractor === subject ? (subject === 'cat' ? 'mouse' : 'cat') : distractor;
  const words5a = useMemo(
    () => ['the', subject, 'saw', 'the', safeDistractor, 'and'],
    [subject, safeDistractor]
  );

  const trace5a = useMemo(() => {
    const ids = encodeTokens(words5a, true); // [<BOS>, ...words5a]
    return model.forward(ids);
  }, [model, words5a]);

  // Visible attention weights for focusWordIdx (offset by +1 because index 0 is <BOS>)
  const focusPos = Math.min(focusWordIdx, words5a.length - 1);
  const rawAttnRow = trace5a.attn[focusPos + 1] ?? [];
  // Normalize visible word attention (excluding <BOS> for clean human reading)
  const visibleAttn = useMemo(() => {
    const slice = words5a.map((_, i) => (i <= focusPos ? rawAttnRow[i + 1] ?? 0 : 0));
    const sum = slice.reduce((a, b) => a + b, 0) || 1;
    return slice.map((v) => v / sum);
  }, [words5a, focusPos, rawAttnRow]);

  const nextProbs = trace5a.probs[trace5a.probs.length - 1] ?? [];
  const topNext = useMemo(() => {
    return LLM_VOCAB.map((word, id) => ({ word, prob: nextProbs[id] ?? 0 }))
      .filter((x) => x.word !== '<BOS>')
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 4);
  }, [nextProbs]);

  // SVG Attention Arc geometry for 5A
  const svgW = 680;
  const svgH = 215;
  const tokenY = 166;
  const tokenX = (idx: number, count: number) => {
    const padX = 56;
    return padX + (idx / Math.max(1, count - 1)) * (svgW - padX * 2);
  };

  // Stage 5B: Context-shifted meaning map data
  const words5b = ['we', 'walked', 'to', 'the', contextWord, 'bank'];
  const attn5b =
    contextWord === 'river'
      ? [0.03, 0.08, 0.04, 0.05, 0.68, 0.12]
      : [0.03, 0.06, 0.04, 0.05, 0.7, 0.12];

  const contextNodes = [
    { word: 'river', x: -0.82, y: 0.68, group: 'nature' },
    { word: 'stream', x: -0.86, y: 0.28, group: 'nature' },
    { word: 'fish', x: -0.78, y: -0.06, group: 'nature' },
    { word: 'tree', x: -0.34, y: 0.78, group: 'nature' },
    { word: 'money', x: 0.82, y: -0.68, group: 'finance' },
    { word: 'loan', x: 0.42, y: -0.82, group: 'finance' },
    { word: 'vault', x: 0.86, y: -0.24, group: 'finance' },
    { word: 'coin', x: 0.74, y: 0.08, group: 'finance' },
  ];
  const rawBank = { x: 0.0, y: 0.0 };
  const shiftedBank =
    contextWord === 'river' ? { x: -0.44, y: 0.36 } : { x: 0.44, y: -0.36 };

  const mapW = 360;
  const mapH = 250;
  const mPad = 34;
  const mX = (x: number) => mPad + ((x + 1.05) / 2.1) * (mapW - mPad * 2);
  const mY = (y: number) => mapH - mPad - ((y + 1.05) / 2.1) * (mapH - mPad * 2);

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Self-attention demos">
          <button
            type="button"
            aria-pressed={stage === '5a'}
            onClick={() => setStage('5a')}
          >
            2A. Jumping Past Distractors (Live LLM)
          </button>
          <button
            type="button"
            aria-pressed={stage === '5b'}
            onClick={() => setStage('5b')}
          >
            2B. How Context Shifts Word Meaning
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${tourActive ? 'btn-primary' : 'btn-soft'}`}
            onClick={() => {
              if (tourActive) {
                setTourActive(false);
                setTourAutoPlay(false);
              } else {
                setTourActive(true);
                setTourAutoPlay(false);
                applyTourStep(0);
              }
            }}
          >
            {tourActive ? 'Exit Walkthrough' : '▶ Walk Me Through This'}
          </button>
          <span style={{ fontSize: '0.8rem', color: '#64748b', fontWeight: 500 }}>
            Thicker blue arc = stronger attention weight
          </span>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive && (
          <GuidedTourBar
            steps={LEVEL5_TOUR}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyTourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={() => {
              setTourActive(false);
              setTourAutoPlay(false);
            }}
          />
        )}
        {stage === '5a' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>Try this:</strong> Swap the <strong>Subject</strong> (word #2) or the{' '}
                <strong>Distractor</strong> (word #5) below. Watch the real attention arc from{' '}
                <code>and</code> leap right over the distractor to pull in the subject — or click
                any earlier word to see how the <strong>Causal Mask</strong> hides future words to
                its right!
              </span>
            </div>
            )}

            {/* Interactive word swappers */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '1rem',
                flexWrap: 'wrap',
                marginBottom: '0.9rem',
                padding: '0.65rem 0.9rem',
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderRadius: 10,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
                <span className="metric-label">Subject (#2):</span>
                {SUBJECTS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className={`btn btn-sm ${subject === s ? 'btn-primary' : ''}`}
                    onClick={() => setSubject(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
                <span className="metric-label">Distractor (#5):</span>
                {DISTRACTORS.filter((d) => d !== subject).map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={`btn btn-sm ${safeDistractor === d ? 'btn-coral' : ''}`}
                    onClick={() => setDistractor(d)}
                  >
                    {d}
                  </button>
                ))}
              </div>

              <button
                type="button"
                className={`btn btn-sm ${noAttentionCompare ? 'btn-coral' : 'btn-soft'}`}
                style={{ marginLeft: 'auto' }}
                aria-pressed={noAttentionCompare}
                onClick={() => setNoAttentionCompare((v) => !v)}
              >
                {noAttentionCompare
                  ? 'Mode: Last Word Only (No Attention)'
                  : 'Compare: Without Attention'}
              </button>
            </div>

            <div className="panel-grid-2">
              {/* Left: Live Attention Arcs SVG */}
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      Self-Attention From "{words5a[focusPos]}" (Slot #{focusPos + 1})
                    </h3>
                    <div className="canvas-panel-sub">
                      Click any word below to inspect what it looks back at · Future words to the
                      right are masked
                    </div>
                  </div>
                </div>

                <svg
                  role="img"
                  aria-label="Curved self-attention arcs connecting the active word back to earlier words"
                  viewBox={`0 0 ${svgW} ${svgH}`}
                  style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
                >
                  {/* Attention Arcs from focusPos -> every s <= focusPos */}
                  {!noAttentionCompare &&
                    words5a.map((w, s) => {
                      if (s > focusPos) return null;
                      const weight = visibleAttn[s] ?? 0;
                      const x1 = tokenX(focusPos, words5a.length);
                      const x2 = tokenX(s, words5a.length);
                      const dist = Math.abs(focusPos - s);
                      const arcHeight = s === focusPos ? 34 : 36 + dist * 24;
                      const midX = (x1 + x2) / 2;
                      const ctrlY = tokenY - 22 - arcHeight;
                      const pct = Math.round(weight * 100);

                      const pathD =
                        s === focusPos
                          ? `M ${x1 - 10} ${tokenY - 20} C ${x1 - 24} ${tokenY - 62}, ${x1 + 24} ${tokenY - 62}, ${x1 + 10} ${tokenY - 20}`
                          : `M ${x1} ${tokenY - 20} Q ${midX} ${ctrlY} ${x2} ${tokenY - 20}`;

                      return (
                        <g key={`arc-${w}-${s}`}>
                          <path
                            d={pathD}
                            fill="none"
                            stroke="#2563eb"
                            strokeWidth={1 + weight * 8.5}
                            strokeOpacity={0.12 + weight * 0.85}
                            strokeLinecap="round"
                          />
                          {pct >= 12 && (
                            <g
                              transform={`translate(${s === focusPos ? x1 : midX}, ${
                                s === focusPos ? tokenY - 56 : (tokenY - 20 + ctrlY) / 2
                              })`}
                            >
                              <rect
                                x={-18}
                                y={-9}
                                width={36}
                                height={18}
                                rx={9}
                                fill={pct >= 30 ? '#2563eb' : '#eff6ff'}
                                stroke="#bfdbfe"
                              />
                              <text
                                textAnchor="middle"
                                y={3.5}
                                fontSize="10"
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

                  {/* Word Pills along bottom */}
                  {words5a.map((w, idx) => {
                    const cx = tokenX(idx, words5a.length);
                    const isFocus = idx === focusPos;
                    const isFutureMasked = idx > focusPos;
                    const weight = visibleAttn[idx] ?? 0;
                    const isStrongSource = !noAttentionCompare && !isFutureMasked && weight >= 0.25;

                    return (
                      <g
                        key={`${w}-${idx}`}
                        transform={`translate(${cx - 42}, ${tokenY - 18})`}
                        style={{ cursor: 'pointer' }}
                        onClick={() => setFocusWordIdx(idx)}
                      >
                        <foreignObject width={84} height={46} style={{ overflow: 'visible' }}>
                          <div
                            style={{
                              display: 'flex',
                              flexDirection: 'column',
                              alignItems: 'center',
                              gap: 3,
                              opacity: isFutureMasked ? 0.35 : 1,
                            }}
                          >
                            <div
                              style={{
                                width: '100%',
                                textAlign: 'center',
                                padding: '5px 6px',
                                borderRadius: 8,
                                fontWeight: 700,
                                fontSize: 13.5,
                                background: isFocus
                                  ? '#2563eb'
                                  : isStrongSource
                                    ? '#eff6ff'
                                    : '#ffffff',
                                color: isFocus ? '#ffffff' : isStrongSource ? '#1d4ed8' : '#0f172a',
                                border: isFocus
                                  ? '2px solid #1d4ed8'
                                  : isStrongSource
                                    ? '2px solid #2563eb'
                                    : isFutureMasked
                                      ? '1.5px dashed #94a3b8'
                                      : '1.5px solid #cbd5e1',
                              }}
                            >
                              {w}
                            </div>
                            <span
                              style={{
                                fontSize: 9.5,
                                fontWeight: 600,
                                color: isFutureMasked ? '#94a3b8' : '#64748b',
                              }}
                            >
                              {isFutureMasked ? 'masked' : `#${idx + 1}`}
                            </span>
                          </div>
                        </foreignObject>
                      </g>
                    );
                  })}
                </svg>
              </div>

              {/* Right: Resulting Next-Word Prediction */}
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      {noAttentionCompare
                        ? 'Without Attention (Only Seeing "and")'
                        : 'With Self-Attention (Live Prediction)'}
                    </h3>
                    <div className="canvas-panel-sub">
                      {noAttentionCompare
                        ? 'Ignoring earlier words forces blind guessing'
                        : `Attention pulls in "${subject}" from Slot #2`}
                    </div>
                  </div>
                </div>

                {noAttentionCompare ? (
                  <>
                    <div className="prob-list" style={{ marginTop: '0.5rem' }}>
                      {(['barked', 'flew', 'hid', 'ran'] as const).map((w) => (
                        <div key={w} className="prob-row" style={{ gridTemplateColumns: '64px 1fr 44px' }}>
                          <span className="prob-label">{w}</span>
                          <div className="prob-bar-track">
                            <div className="prob-bar-fill" style={{ width: '25%', background: '#fdba74' }} />
                          </div>
                          <span className="prob-pct">25%</span>
                        </div>
                      ))}
                    </div>
                    <p style={{ fontSize: '0.82rem', color: '#c2410c', marginTop: '0.85rem', marginBottom: 0 }}>
                      <strong>Stuck guessing!</strong> Looking only at <code>and</code> (or even{' '}
                      <code>{safeDistractor} and</code>) gives zero clue whether the sentence started
                      with <code>dog</code>, <code>bird</code>, <code>mouse</code>, or{' '}
                      <code>cat</code>.
                    </p>
                  </>
                ) : (
                  <>
                    <div className="prob-list" style={{ marginTop: '0.5rem' }}>
                      {topNext.map((item, idx) => (
                        <div
                          key={item.word}
                          className="prob-row"
                          style={{ gridTemplateColumns: '64px 1fr 44px' }}
                        >
                          <span className={`prob-label ${idx === 0 ? 'top' : ''}`}>
                            {item.word}
                          </span>
                          <div className="prob-bar-track">
                            <div
                              className={`prob-bar-fill ${idx === 0 ? 'top' : ''}`}
                              style={{ width: `${Math.round(item.prob * 100)}%` }}
                            />
                          </div>
                          <span className="prob-pct">{Math.round(item.prob * 100)}%</span>
                        </div>
                      ))}
                    </div>
                    <p style={{ fontSize: '0.82rem', color: '#334155', marginTop: '0.85rem', marginBottom: 0 }}>
                      Even though <strong>{safeDistractor}</strong> sits right next to{' '}
                      <code>and</code>, self-attention weighs earlier words by relevance, pulls the
                      subject <strong>{subject}</strong> forward, and predicts{' '}
                      <strong style={{ color: '#1d4ed8' }}>{topNext[0]?.word}</strong>!
                    </p>
                  </>
                )}
              </div>
            </div>
          </>
        )}

        {stage === '5b' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>Same word, two completely different meanings:</strong> By itself, the word{' '}
                <code>bank</code> sits halfway between nature and finance. Click to swap{' '}
                <strong>river ↔ money</strong> below and watch self-attention pull{' '}
                <code>bank</code>'s meaning vector into the right neighborhood!
              </span>
            </div>
            )}

            <div className="panel-grid-2">
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">Attention From "bank"</h3>
                    <div className="canvas-panel-sub">Toggle the clue word to see attention redirect</div>
                  </div>
                  <div className="segmented" role="group" aria-label="Choose context word">
                    <button
                      type="button"
                      aria-pressed={contextWord === 'river'}
                      onClick={() => setContextWord('river')}
                    >
                      river bank
                    </button>
                    <button
                      type="button"
                      aria-pressed={contextWord === 'money'}
                      onClick={() => setContextWord('money')}
                    >
                      money bank
                    </button>
                  </div>
                </div>

                <svg
                  role="img"
                  aria-label="Attention arcs from the word bank to earlier words in the sentence"
                  viewBox={`0 0 ${svgW} ${svgH}`}
                  style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
                >
                  {words5b.map((w, s) => {
                    const weight = attn5b[s];
                    const x1 = tokenX(5, words5b.length);
                    const x2 = tokenX(s, words5b.length);
                    const dist = 5 - s;
                    const arcHeight = s === 5 ? 32 : 34 + dist * 24;
                    const midX = (x1 + x2) / 2;
                    const ctrlY = tokenY - 22 - arcHeight;
                    const pct = Math.round(weight * 100);
                    const isClue = s === 4;
                    const stroke = isClue && contextWord === 'money' ? '#ea580c' : '#2563eb';
                    const pathD =
                      s === 5
                        ? `M ${x1 - 10} ${tokenY - 20} C ${x1 - 24} ${tokenY - 60}, ${x1 + 24} ${tokenY - 60}, ${x1 + 10} ${tokenY - 20}`
                        : `M ${x1} ${tokenY - 20} Q ${midX} ${ctrlY} ${x2} ${tokenY - 20}`;

                    return (
                      <g key={`${w}-${s}`}>
                        <path
                          d={pathD}
                          fill="none"
                          stroke={stroke}
                          strokeWidth={1 + weight * 9}
                          strokeOpacity={0.14 + weight * 0.84}
                          strokeLinecap="round"
                        />
                        {pct >= 12 && (
                          <g
                            transform={`translate(${s === 5 ? x1 : midX}, ${
                              s === 5 ? tokenY - 54 : (tokenY - 20 + ctrlY) / 2
                            })`}
                          >
                            <rect
                              x={-18}
                              y={-9}
                              width={36}
                              height={18}
                              rx={9}
                              fill={isClue ? stroke : '#eff6ff'}
                              stroke={isClue ? stroke : '#bfdbfe'}
                            />
                            <text
                              textAnchor="middle"
                              y={3.5}
                              fontSize="10"
                              fontWeight="700"
                              fontFamily="JetBrains Mono, monospace"
                              fill={isClue ? '#ffffff' : '#1d4ed8'}
                            >
                              {pct}%
                            </text>
                          </g>
                        )}
                      </g>
                    );
                  })}

                  {words5b.map((w, idx) => {
                    const cx = tokenX(idx, words5b.length);
                    const isBank = idx === 5;
                    const isClue = idx === 4;
                    const clueColor = contextWord === 'river' ? '#2563eb' : '#ea580c';
                    const clueBg = contextWord === 'river' ? '#eff6ff' : '#fff7ed';

                    return (
                      <g
                        key={`${w}-${idx}`}
                        transform={`translate(${cx - 42}, ${tokenY - 18})`}
                        style={{ cursor: isClue ? 'pointer' : 'default' }}
                        onClick={() => {
                          if (isClue) setContextWord((c) => (c === 'river' ? 'money' : 'river'));
                        }}
                      >
                        <foreignObject width={84} height={42} style={{ overflow: 'visible' }}>
                          <div
                            style={{
                              width: '100%',
                              textAlign: 'center',
                              padding: '5px 6px',
                              borderRadius: 8,
                              fontWeight: 700,
                              fontSize: 13.5,
                              background: isBank ? '#0f172a' : isClue ? clueBg : '#ffffff',
                              color: isBank ? '#ffffff' : isClue ? clueColor : '#334155',
                              border: isBank
                                ? '2px solid #0f172a'
                                : isClue
                                  ? `2px solid ${clueColor}`
                                  : '1.5px solid #cbd5e1',
                            }}
                          >
                            {w}
                          </div>
                        </foreignObject>
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">Contextual Meaning Shift</h3>
                    <div className="canvas-panel-sub">
                      Attention blends "{contextWord}" into "bank", sliding its meaning vector
                    </div>
                  </div>
                </div>

                <svg
                  role="img"
                  aria-label="2D meaning map showing the word bank shifting toward Nature or Finance based on context"
                  viewBox={`0 0 ${mapW} ${mapH}`}
                  style={{
                    width: '100%',
                    height: 'auto',
                    display: 'block',
                    background: '#ffffff',
                    border: '1px solid #e2e8f0',
                    borderRadius: 10,
                  }}
                >
                  {/* Region blobs */}
                  <ellipse cx={mX(-0.66)} cy={mY(0.45)} rx={74} ry={58} fill="#eff6ff" />
                  <ellipse cx={mX(0.64)} cy={mY(-0.46)} rx={74} ry={58} fill="#fff7ed" />

                  <text x={mX(-0.66)} y={22} textAnchor="middle" fontSize="10" fontWeight="700" fill="#1d4ed8">
                    WATER / NATURE
                  </text>
                  <text x={mX(0.64)} y={mapH - 10} textAnchor="middle" fontSize="10" fontWeight="700" fill="#c2410c">
                    FINANCE
                  </text>

                  {/* Context reference words */}
                  {contextNodes.map((n) => (
                    <g key={n.word} transform={`translate(${mX(n.x)}, ${mY(n.y)})`}>
                      <circle
                        r={4.2}
                        fill={n.group === 'nature' ? '#2563eb' : '#ea580c'}
                        fillOpacity={n.word === contextWord ? 1 : 0.65}
                      />
                      <text
                        y={-8}
                        textAnchor="middle"
                        fontSize={n.word === contextWord ? '11.5' : '10.5'}
                        fontWeight={n.word === contextWord ? '700' : '500'}
                        fill={n.group === 'nature' ? '#1d4ed8' : '#c2410c'}
                      >
                        {n.word}
                      </text>
                    </g>
                  ))}

                  {/* Raw neutral "bank" origin */}
                  <circle
                    cx={mX(rawBank.x)}
                    cy={mY(rawBank.y)}
                    r={6}
                    fill="#ffffff"
                    stroke="#94a3b8"
                    strokeWidth={1.8}
                    strokeDasharray="3 2"
                  />
                  <text
                    x={mX(rawBank.x)}
                    y={contextWord === 'money' ? mY(rawBank.y) - 11 : mY(rawBank.y) + 17}
                    textAnchor="middle"
                    fontSize="9.5"
                    fill="#64748b"
                  >
                    raw "bank"
                  </text>

                  {/* Shift arrow */}
                  <line
                    x1={mX(rawBank.x)}
                    y1={mY(rawBank.y)}
                    x2={mX(shiftedBank.x)}
                    y2={mY(shiftedBank.y)}
                    stroke={contextWord === 'river' ? '#2563eb' : '#ea580c'}
                    strokeWidth={2.2}
                    strokeDasharray="4 3"
                  />

                  {/* Contextualized "bank" dot */}
                  <g transform={`translate(${mX(shiftedBank.x)}, ${mY(shiftedBank.y)})`}>
                    <circle
                      r={8}
                      fill={contextWord === 'river' ? '#2563eb' : '#ea580c'}
                      stroke="#ffffff"
                      strokeWidth={2}
                    />
                    <text
                      y={-12}
                      textAnchor="middle"
                      fontSize="11.5"
                      fontWeight="700"
                      fill="#0f172a"
                    >
                      "{contextWord} bank"
                    </text>
                  </g>
                </svg>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
