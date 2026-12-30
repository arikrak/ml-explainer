import { useMemo, useState } from 'react';
import { LLM_VOCAB, VOCAB_TO_ID, WORD_CATEGORY, type WordCategory } from '../../ml/llmCorpus';
import { getSharedTinyLLM } from '../../ml/pretrainedLLM';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';

type Level4Stage = '4a' | '4b' | '4c';

const LEVEL4_TOUR: TourStep[] = [
  {
    title: 'Word Order Flips Meaning — Bag-of-Words Can’t Tell',
    body: 'We swapped "dog" and "cat" to say "the cat chased the dog." Look at the orange box below: an unordered word-counting model sees the exact same counts (dog: 1, cat: 1, chased: 1, the: 2)!',
  },
  {
    title: 'Sentences Stretch & Shift Positions',
    body: 'Stretching the sentence pushes "bird" 8 words back with distractors ("cat", "tree") in between. A fixed-slot grid like an 8×8 image cannot handle variable lengths or shifting slots.',
  },
  {
    title: 'Words Become Coordinates in Meaning Space',
    body: 'Every word is learned as a vector of numbers ("embeddings"). On our Tiny LLM’s real 2D Meaning Map, notice how Animals, Actions, Places, and Grammar words naturally cluster together!',
  },
  {
    title: 'Position Stamps Make Order Visible to Math',
    body: 'Turning Position Stamps ON adds a unique Slot #1..#5 vector onto each word. Now "dog at Slot #2" and "dog at Slot #5" produce distinct input vectors for Self-Attention!',
  },
];

const CATEGORY_STYLE: Record<
  WordCategory,
  { label: string; color: string; bg: string; border: string }
> = {
  animal: { label: 'Animals', color: '#1d4ed8', bg: '#eff6ff', border: '#93c5fd' },
  verb: { label: 'Interaction Verbs', color: '#7c3aed', bg: '#f5f3ff', border: '#c4b5fd' },
  action: { label: 'Animal Actions', color: '#c2410c', bg: '#fff7ed', border: '#fdba74' },
  place: { label: 'Places', color: '#047857', bg: '#ecfdf5', border: '#6ee7b7' },
  glue: { label: 'Grammar / Glue', color: '#475569', bg: '#f8fafc', border: '#cbd5e1' },
};

function MiniVectorBars({ values, maxAbs = 1.6 }: { values: number[]; maxAbs?: number }) {
  return (
    <div
      style={{
        display: 'grid',
        gridTemplateColumns: `repeat(${values.length}, 1fr)`,
        gap: 3,
        alignItems: 'center',
        height: 44,
        padding: '4px 6px',
        background: '#f8fafc',
        border: '1px solid #e2e8f0',
        borderRadius: 7,
      }}
    >
      {values.map((v, i) => {
        const norm = Math.max(-1, Math.min(1, v / maxAbs));
        const hPct = Math.max(8, Math.round(Math.abs(norm) * 100));
        return (
          <div
            key={i}
            title={`Dim ${i + 1}: ${v.toFixed(2)}`}
            style={{
              height: '100%',
              display: 'flex',
              alignItems: norm >= 0 ? 'flex-end' : 'flex-start',
              justifyContent: 'center',
            }}
          >
            <div
              style={{
                width: '100%',
                height: `${hPct}%`,
                borderRadius: 2,
                background: norm >= 0 ? '#2563eb' : '#ea580c',
                opacity: 0.35 + Math.abs(norm) * 0.65,
              }}
            />
          </div>
        );
      })}
    </div>
  );
}

export function Level4WordEncoding() {
  const [stage, setStage] = useState<Level4Stage>('4a');

  // 4A state
  const [swappedOrder, setSwappedOrder] = useState(false);
  const [longSentenceMode, setLongSentenceMode] = useState(false);

  // 4B state (Embeddings 2D map)
  const model = useMemo(() => getSharedTinyLLM(), []);
  const projected = useMemo(() => model.projectEmbeddings2D(), [model]);
  const [selectedWord, setSelectedWord] = useState<string>('dog');

  // 4C state (Positional encoding)
  const [posEnabled, setPosEnabled] = useState(false);
  const [posSwapped, setPosSwapped] = useState(false);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    if (idx === 0) {
      setStage('4a');
      setSwappedOrder(true);
      setLongSentenceMode(false);
    } else if (idx === 1) {
      setStage('4a');
      setLongSentenceMode(true);
    } else if (idx === 2) {
      setStage('4b');
      setSelectedWord('dog');
    } else {
      setStage('4c');
      setPosEnabled(true);
      setPosSwapped(true);
    }
  };

  const selectedId = VOCAB_TO_ID[selectedWord] ?? 2;
  const neighbors = useMemo(() => {
    return projected
      .filter((p) => p.word !== selectedWord)
      .map((p) => ({
        ...p,
        sim: model.cosineSimilarity(selectedId, p.id),
      }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 3);
  }, [projected, selectedWord, selectedId, model]);

  const sentence4a = swappedOrder
    ? ['the', 'cat', 'chased', 'the', 'dog']
    : ['the', 'dog', 'chased', 'the', 'cat'];

  const sentence4c = posSwapped
    ? ['the', 'cat', 'chased', 'the', 'dog']
    : ['the', 'dog', 'chased', 'the', 'cat'];

  // 2D SVG map coordinates for 4B with gentle label-overlap repulsion so no two labels touch
  const mapW = 460;
  const mapH = 320;
  const pad = 44;
  const toMapX = (x: number) => pad + ((x + 1.15) / 2.3) * (mapW - pad * 2);
  const toMapY = (y: number) => mapH - pad - ((y + 1.15) / 2.3) * (mapH - pad * 2);

  const mapPoints = useMemo(() => {
    const pts = projected.map((p) => ({
      ...p,
      cx: toMapX(p.x),
      cy: toMapY(p.y),
      lx: toMapX(p.x),
      ly: toMapY(p.y) - 11,
    }));
    // Gentle iterative repulsion on dots & labels so nearby clusters stay clean and readable
    for (let iter = 0; iter < 18; iter++) {
      for (let i = 0; i < pts.length; i++) {
        for (let j = i + 1; j < pts.length; j++) {
          const dx = pts[j].cx - pts[i].cx;
          const dy = pts[j].cy - pts[i].cy;
          const dist = Math.hypot(dx, dy) || 0.1;
          const minDotDist = 30;
          if (dist < minDotDist) {
            const push = (minDotDist - dist) * 0.35;
            const ux = dx / dist;
            const uy = dy / dist;
            pts[i].cx -= ux * push;
            pts[i].cy -= uy * push;
            pts[j].cx += ux * push;
            pts[j].cy += uy * push;
          }
        }
      }
    }
    for (const p of pts) {
      p.cx = Math.max(pad, Math.min(mapW - pad, p.cx));
      p.cy = Math.max(pad, Math.min(mapH - pad, p.cy));
      p.lx = p.cx;
      p.ly = p.cy - 11;
    }
    return pts;
  }, [projected]);

  const selPt = mapPoints.find((p) => p.word === selectedWord);

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Word encoding stages">
          <button
            type="button"
            aria-pressed={stage === '4a'}
            onClick={() => setStage('4a')}
          >
            4A. Why Regular Nets Break
          </button>
          <button
            type="button"
            aria-pressed={stage === '4b'}
            onClick={() => setStage('4b')}
          >
            4B. Word Embeddings (Meaning Map)
          </button>
          <button
            type="button"
            aria-pressed={stage === '4c'}
            onClick={() => setStage('4c')}
          >
            4C. Positional Encoding (Word Order)
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.9rem', flexWrap: 'wrap' }}>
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
          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">Vocabulary</span>
              <span className="metric-value blue">{LLM_VOCAB.length - 1} words</span>
            </div>
            <div className="metric">
              <span className="metric-label">Vector Size</span>
              <span className="metric-value">{model.dModel} numbers / word</span>
            </div>
          </div>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive && (
          <GuidedTourBar
            steps={LEVEL4_TOUR}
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
        {stage === '4a' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>Hit the limit:</strong> In Part 1, every image had a fixed 8×8 grid of
                pixels. Language breaks that assumption in two big ways: <strong>word order</strong>{' '}
                flips the meaning completely, and <strong>sentence length</strong> keeps changing.
                Try both tests below!
              </span>
            </div>
            )}

            <div className="panel-grid-2">
              {/* Limit 1: Order Matters */}
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">Problem 1: Same Words, Opposite Meaning</h3>
                    <div className="canvas-panel-sub">
                      Swap dog and cat — watch what happens to a simple word-counting model
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    onClick={() => setSwappedOrder((v) => !v)}
                  >
                    Swap Dog ↔ Cat
                  </button>
                </div>

                <div
                  style={{
                    display: 'flex',
                    gap: '0.45rem',
                    flexWrap: 'wrap',
                    padding: '0.85rem',
                    borderRadius: 10,
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    marginBottom: '0.85rem',
                    justifyContent: 'center',
                  }}
                >
                  {sentence4a.map((w, i) => {
                    const isActor = w === 'dog' || w === 'cat';
                    return (
                      <span
                        key={i}
                        style={{
                          padding: '0.35rem 0.7rem',
                          borderRadius: 8,
                          fontWeight: 700,
                          fontSize: '0.95rem',
                          background: isActor ? (w === 'dog' ? '#eff6ff' : '#fff7ed') : '#ffffff',
                          color: isActor ? (w === 'dog' ? '#1d4ed8' : '#c2410c') : '#334155',
                          border: isActor
                            ? `1.5px solid ${w === 'dog' ? '#93c5fd' : '#fdba74'}`
                            : '1px solid #cbd5e1',
                        }}
                      >
                        {w}
                      </span>
                    );
                  })}
                </div>

                <div
                  style={{
                    padding: '0.75rem 0.9rem',
                    borderRadius: 10,
                    background: '#fff7ed',
                    border: '1px solid #fed7aa',
                    fontSize: '0.84rem',
                    color: '#0f172a',
                  }}
                >
                  <div style={{ fontWeight: 700, color: '#c2410c', marginBottom: 4 }}>
                    What an unordered ("Bag of Words") neural net sees:
                  </div>
                  <div
                    style={{
                      display: 'flex',
                      gap: '0.5rem',
                      flexWrap: 'wrap',
                      fontFamily: 'JetBrains Mono, monospace',
                      fontSize: '0.78rem',
                      marginBottom: 6,
                    }}
                  >
                    <span>the: 2</span>
                    <span>dog: 1</span>
                    <span>cat: 1</span>
                    <span>chased: 1</span>
                  </div>
                  <div style={{ color: '#475569' }}>
                    <strong>100% identical input!</strong> Even though the real meaning just flipped
                    ({swappedOrder ? 'now the cat is chasing the dog!' : 'the dog is chasing the cat'}),
                    an unordered model can't tell who chased whom.
                  </div>
                </div>
              </div>

              {/* Limit 2: Variable Length & Long-Range Clues */}
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      Problem 2: Variable Length &amp; Distant Clues
                    </h3>
                    <div className="canvas-panel-sub">
                      Important words shift positions and can sit far apart
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm btn-soft"
                    onClick={() => setLongSentenceMode((v) => !v)}
                  >
                    {longSentenceMode ? 'Shorten Sentence' : 'Stretch Sentence'}
                  </button>
                </div>

                <div
                  style={{
                    display: 'flex',
                    gap: '0.35rem',
                    flexWrap: 'wrap',
                    padding: '0.85rem',
                    borderRadius: 10,
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    marginBottom: '0.85rem',
                    justifyContent: 'center',
                    alignItems: 'center',
                  }}
                >
                  {(longSentenceMode
                    ? ['the', 'bird', 'saw', 'the', 'cat', 'near', 'the', 'tree', 'and', '___']
                    : ['the', 'bird', '___']
                  ).map((w, i) => {
                    const isKey = w === 'bird';
                    const isBlank = w === '___';
                    return (
                      <span
                        key={i}
                        style={{
                          padding: '0.3rem 0.55rem',
                          borderRadius: 7,
                          fontWeight: isKey || isBlank ? 700 : 500,
                          fontSize: '0.88rem',
                          background: isKey ? '#eff6ff' : isBlank ? '#2563eb' : '#ffffff',
                          color: isKey ? '#1d4ed8' : isBlank ? '#ffffff' : '#334155',
                          border: isKey ? '1.5px solid #2563eb' : '1px solid #cbd5e1',
                        }}
                      >
                        {isBlank ? 'flew?' : w}
                      </span>
                    );
                  })}
                </div>

                <div
                  style={{
                    padding: '0.75rem 0.9rem',
                    borderRadius: 10,
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    fontSize: '0.84rem',
                    color: '#334155',
                    lineHeight: 1.55,
                  }}
                >
                  {longSentenceMode ? (
                    <>
                      Now <strong>bird</strong> is <strong>8 words back</strong>, with{' '}
                      <code>cat</code> and <code>tree</code> sitting in between! A fixed-size
                      network wired to fixed input slots would have to re-learn the word{' '}
                      <code>bird</code> separately at every single position — and simple "last word"
                      models get distracted by <code>tree</code> and <code>and</code>.
                    </>
                  ) : (
                    <>
                      When <strong>bird</strong> sits right before the blank, predicting{' '}
                      <strong>flew</strong> is easy. Click <strong>Stretch Sentence</strong> to see
                      what happens when extra words appear in the middle!
                    </>
                  )}
                </div>
              </div>
            </div>
          </>
        )}

        {stage === '4b' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>How words become numbers (Embeddings):</strong> Neural networks only do math
                on numbers — so every word is stored as a list of {model.dModel} learnable numbers
                (coordinates in "meaning space"). Below is the <strong>actual 2D map</strong>{' '}
                learned by our Tiny LLM: click any word to inspect its vector and nearest neighbors!
              </span>
            </div>
            )}

            <div className="panel-grid-2">
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">Learned 2D Meaning Map</h3>
                    <div className="canvas-panel-sub">
                      Words used in similar ways automatically cluster together during training
                    </div>
                  </div>
                </div>

                <svg
                  role="img"
                  aria-label="2D scatter map of learned word embeddings grouped by meaning"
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
                  {/* Subtle crosshair */}
                  <line x1={mapW / 2} y1={12} x2={mapW / 2} y2={mapH - 12} stroke="#f1f5f9" />
                  <line x1={12} y1={mapH / 2} x2={mapW - 12} y2={mapH / 2} stroke="#f1f5f9" />

                  {/* Dashed lines to 3 nearest neighbors */}
                  {selPt &&
                    neighbors.map((nb) => {
                      const nbPt = mapPoints.find((m) => m.word === nb.word);
                      if (!nbPt) return null;
                      return (
                        <line
                          key={nb.word}
                          x1={selPt.cx}
                          y1={selPt.cy}
                          x2={nbPt.cx}
                          y2={nbPt.cy}
                          stroke="#2563eb"
                          strokeWidth={1.6}
                          strokeDasharray="4 3"
                          strokeOpacity={0.55}
                        />
                      );
                    })}

                  {/* Word dots & labels */}
                  {mapPoints.map((pt) => {
                    const cat = WORD_CATEGORY[pt.word] ?? 'glue';
                    const st = CATEGORY_STYLE[cat];
                    const isSel = pt.word === selectedWord;
                    const isNb = neighbors.some((n) => n.word === pt.word);

                    return (
                      <g
                        key={pt.word}
                        transform={`translate(${pt.cx}, ${pt.cy})`}
                        style={{ cursor: 'pointer' }}
                        onClick={() => setSelectedWord(pt.word)}
                      >
                        {isSel && <circle r={12} fill={st.bg} stroke={st.color} strokeWidth={1.5} />}
                        <circle
                          r={isSel ? 6 : isNb ? 5.2 : 4.5}
                          fill={st.color}
                          stroke="#ffffff"
                          strokeWidth={1.5}
                        />
                        <text
                          y={-10}
                          textAnchor="middle"
                          fontSize={isSel ? '11.5' : '10.5'}
                          fontWeight={isSel || isNb ? '700' : '600'}
                          fill={isSel ? '#0f172a' : st.color}
                          style={{ paintOrder: 'stroke', stroke: '#ffffff', strokeWidth: 3 }}
                        >
                          {pt.word}
                        </text>
                      </g>
                    );
                  })}
                </svg>

                <div className="legend" style={{ marginTop: '0.6rem' }}>
                  {(Object.keys(CATEGORY_STYLE) as WordCategory[]).map((cat) => (
                    <span key={cat} className="legend-item">
                      <span className="swatch" style={{ background: CATEGORY_STYLE[cat].color }} />
                      {CATEGORY_STYLE[cat].label}
                    </span>
                  ))}
                </div>
              </div>

              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">Inside One Word: "{selectedWord}"</h3>
                    <div className="canvas-panel-sub">
                      Click any word below or on the map to compare its coordinates
                    </div>
                  </div>
                </div>

                <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap', marginBottom: '0.85rem' }}>
                  {projected.map((p) => (
                    <button
                      key={p.word}
                      type="button"
                      className={`btn btn-sm ${p.word === selectedWord ? 'btn-primary' : ''}`}
                      style={{ padding: '0.2rem 0.55rem' }}
                      onClick={() => setSelectedWord(p.word)}
                    >
                      {p.word}
                    </button>
                  ))}
                </div>

                <div style={{ marginBottom: '0.85rem' }}>
                  <div className="metric-label" style={{ marginBottom: '0.35rem' }}>
                    Learned Embedding Vector ({model.dModel} numbers · Blue = positive, Coral =
                    negative)
                  </div>
                  <MiniVectorBars values={model.tokEmb[selectedId]} />
                </div>

                <div>
                  <div className="metric-label" style={{ marginBottom: '0.4rem' }}>
                    Closest Words in Meaning Space
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                    {neighbors.map((nb) => {
                      const pct = Math.max(0, Math.round(nb.sim * 100));
                      return (
                        <div
                          key={nb.word}
                          style={{
                            display: 'grid',
                            gridTemplateColumns: '64px 1fr 48px',
                            alignItems: 'center',
                            gap: '0.5rem',
                            fontSize: '0.84rem',
                          }}
                        >
                          <button
                            type="button"
                            className="btn btn-sm"
                            style={{ padding: '0.15rem 0.4rem', minBlockSize: 26 }}
                            onClick={() => setSelectedWord(nb.word)}
                          >
                            {nb.word}
                          </button>
                          <div className="prob-bar-track">
                            <div
                              className="prob-bar-fill top"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                          <span className="prob-pct">{pct}%</span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div
                  style={{
                    marginTop: '0.85rem',
                    padding: '0.65rem 0.8rem',
                    borderRadius: 8,
                    background: '#eff6ff',
                    border: '1px solid #bfdbfe',
                    fontSize: '0.8rem',
                    color: '#1e3a8a',
                  }}
                >
                  <strong>Why this unlocks unseen phrases:</strong> Because <code>dog</code>,{' '}
                  <code>cat</code>, <code>bird</code>, and <code>mouse</code> live in the same
                  neighborhood, anything the network learns about one animal transfers cleanly to
                  combinations involving another!
                </div>
              </div>
            </div>
          </>
        )}

        {stage === '4c' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>Stamping word order (Positional Encoding):</strong> Each word starts as its
                meaning vector. To capture order, the model simply <strong>adds a Position Stamp</strong>{' '}
                (a unique vector for Slot #1, Slot #2, Slot #3…) onto each word. Toggle Position{' '}
                <strong>OFF vs. ON</strong> and swap <code>dog</code> ↔ <code>cat</code> below!
              </span>
            </div>
            )}

            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">
                    {posEnabled
                      ? 'Position Stamps ON — "dog at Slot #2" ≠ "dog at Slot #5"'
                      : 'Position Stamps OFF — Swapping Words Leaves the Exact Same Vector Set'}
                  </h3>
                  <div className="canvas-panel-sub">
                    Showing the first 8 numbers of each word's vector (blue = positive, coral =
                    negative)
                  </div>
                </div>
                <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-sm btn-soft"
                    onClick={() => setPosSwapped((v) => !v)}
                  >
                    Swap Dog ↔ Cat
                  </button>
                  <button
                    type="button"
                    className={`btn btn-sm ${posEnabled ? 'btn-primary' : 'btn-coral'}`}
                    aria-pressed={posEnabled}
                    onClick={() => setPosEnabled((v) => !v)}
                  >
                    Position Stamps: {posEnabled ? 'ON' : 'OFF'}
                  </button>
                </div>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
                  gap: '0.75rem',
                  marginTop: '0.5rem',
                }}
              >
                {sentence4c.map((word, slotIdx) => {
                  const id = VOCAB_TO_ID[word] ?? 1;
                  const tokVec = model.tokEmb[id].slice(0, 8);
                  const posVec = model.posEmb[slotIdx + 1].slice(0, 8);
                  const combined = tokVec.map((v, d) => (posEnabled ? v + posVec[d] : v));
                  const isActor = word === 'dog' || word === 'cat';

                  return (
                    <div
                      key={slotIdx}
                      style={{
                        padding: '0.65rem',
                        borderRadius: 10,
                        border: isActor ? '1.5px solid #93c5fd' : '1px solid #e2e8f0',
                        background: isActor ? '#f8fbff' : '#ffffff',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '0.45rem',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <strong style={{ fontSize: '0.95rem', color: '#0f172a' }}>{word}</strong>
                        <span
                          style={{
                            fontSize: '0.72rem',
                            fontWeight: 700,
                            fontFamily: 'JetBrains Mono, monospace',
                            padding: '1px 6px',
                            borderRadius: 999,
                            background: posEnabled ? '#eff6ff' : '#f1f5f9',
                            color: posEnabled ? '#1d4ed8' : '#94a3b8',
                            border: posEnabled ? '1px solid #bfdbfe' : '1px solid #e2e8f0',
                          }}
                        >
                          Slot #{slotIdx + 1}
                        </span>
                      </div>

                      <div>
                        <div style={{ fontSize: '0.7rem', color: '#64748b', marginBottom: 2 }}>
                          Word Meaning
                        </div>
                        <MiniVectorBars values={tokVec} />
                      </div>

                      <div style={{ opacity: posEnabled ? 1 : 0.35 }}>
                        <div style={{ fontSize: '0.7rem', color: '#64748b', marginBottom: 2 }}>
                          + Position #{slotIdx + 1} Stamp {posEnabled ? '' : '(off)'}
                        </div>
                        <MiniVectorBars values={posVec} />
                      </div>

                      <div>
                        <div style={{ fontSize: '0.7rem', fontWeight: 700, color: '#1e293b', marginBottom: 2 }}>
                          = Final Input to Attention
                        </div>
                        <MiniVectorBars values={combined} maxAbs={2.1} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
