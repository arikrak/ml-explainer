import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { generateClassificationTask } from '../../ml/datasets2d';
import { MicroMLP, type BackpropTrace } from '../../ml/mlp';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { RangeSlider } from '../shared/RangeSlider';

const BACKPROP_TOUR_STEPS: TourStep[] = [
  {
    title: 'Step 1 — Forward Pass (Left → Right)',
    body: 'We picked one misclassified dot (black ring on the right). Watch its coordinates flow left-to-right through the weights: each hidden neuron ("Designers") computes an activation and sends it to the Output ("Executive"), producing the wrong prediction.',
  },
  {
    title: 'Step 2 — Assign Blame at the Output (Right → Left)',
    body: 'Now compare the prediction against the true label. Connections from hidden neurons that fired strongly toward the wrong color carry the most blame — marked with (−) or (+) — while silent neurons (0.00) get zero blame!',
  },
  {
    title: 'Step 3 — Pass Feedback One Layer Back',
    body: 'Just like executives sending feedback to designers, the output tells each blamed hidden neuron whether to fire LESS (↓) or MORE (↑) on dots like this — and each hidden neuron passes those exact nudges back to its input weights.',
  },
  {
    title: 'Step 4 — Apply the Nudges & Watch Error Drop',
    body: 'We just nudged every connection slightly in the blamed direction. Notice the loss on this dot immediately dropped and the blue/orange boundary shifted slightly — repeat this thousands of times and the whole ring takes shape!',
  },
];

function valueToRGB(v: number): [number, number, number] {
  const clamped = Math.max(-1, Math.min(1, v));
  if (clamped >= 0) {
    const t = clamped * 0.78;
    return [
      Math.round(255 - t * (255 - 37)),
      Math.round(255 - t * (255 - 99)),
      Math.round(255 - t * (255 - 235)),
    ];
  }
  const t = -clamped * 0.78;
  return [
    Math.round(255 - t * (255 - 234)),
    Math.round(255 - t * (255 - 88)),
    Math.round(255 - t * (255 - 12)),
  ];
}

function buildPartiallyTrainedNet(seed: number): MicroMLP {
  const task = generateClassificationTask('plant', 0.08, 77);
  const train = task.points.filter((p) => !p.isTest).map((p) => ({ x: [p.x, p.y], y: p.label }));
  const m = new MicroMLP({ layerSizes: [2, 3, 1], activation: 'relu', outputMode: 'binary', seed });
  for (let e = 0; e < 5; e++) {
    m.trainEpoch(train, { learningRate: 0.04, optimizer: 'adam', batchSize: 28 });
  }
  return m;
}

export function Level2BackpropLab() {
  const task = useMemo(() => generateClassificationTask('plant', 0.08, 77), []);
  const trainSamples = useMemo(
    () => task.points.filter((p) => !p.isTest).map((p) => ({ x: [p.x, p.y], y: p.label })),
    [task]
  );

  const seedRef = useRef(29);
  const netRef = useRef<MicroMLP>(buildPartiallyTrainedNet(29));
  const [version, setVersion] = useState(0);

  const findMistakeIdx = useCallback((): number => {
    const m = netRef.current;
    let worstWrongIdx = -1;
    let worstWrongLoss = -1;
    let worstAnyIdx = 0;
    let worstAnyLoss = -1;
    task.points.forEach((p, idx) => {
      if (p.isTest) return;
      const tr = m.traceSingleExample([p.x, p.y], p.label, false);
      const pred = tr.probs[0] >= 0.5 ? 1 : 0;
      if (pred !== p.label && tr.loss > worstWrongLoss) {
        worstWrongLoss = tr.loss;
        worstWrongIdx = idx;
      }
      if (tr.loss > worstAnyLoss) {
        worstAnyLoss = tr.loss;
        worstAnyIdx = idx;
      }
    });
    return worstWrongIdx !== -1 ? worstWrongIdx : worstAnyIdx;
  }, [task.points]);

  const [pointIdx, setPointIdx] = useState<number>(() => {
    const m = netRef.current;
    let best = 0;
    let bestL = -1;
    task.points.forEach((p, idx) => {
      if (p.isTest) return;
      const tr = m.traceSingleExample([p.x, p.y], p.label, false);
      if ((tr.probs[0] >= 0.5 ? 1 : 0) !== p.label && tr.loss > bestL) {
        bestL = tr.loss;
        best = idx;
      }
    });
    return best;
  });

  const [bpStage, setBpStage] = useState<1 | 2 | 3 | 4>(1);
  const [nudgeLr, setNudgeLr] = useState(0.28);
  const [frozenTrace, setFrozenTrace] = useState<BackpropTrace | null>(null);
  const [afterLoss, setAfterLoss] = useState<number | null>(null);
  const [nudgeCount, setNudgeCount] = useState(0);

  // Guided Tour state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const activePoint = task.points[pointIdx] ?? task.points[0];
  const liveTrace = useMemo(() => {
    if (bpStage === 4 && frozenTrace) return frozenTrace;
    return netRef.current.traceSingleExample([activePoint.x, activePoint.y], activePoint.label, false);
  }, [activePoint, bpStage, frozenTrace, version]);

  const evalTrain = useMemo(() => netRef.current.evaluate(trainSamples, false), [trainSamples, version]);

  const applyOneNudge = () => {
    const trNow = netRef.current.traceSingleExample([activePoint.x, activePoint.y], activePoint.label, false);
    netRef.current.applyTraceUpdate(trNow, nudgeLr);
    const after = netRef.current.traceSingleExample([activePoint.x, activePoint.y], activePoint.label, false);
    setFrozenTrace(trNow);
    setAfterLoss(after.loss);
    setBpStage(4);
    setNudgeCount((c) => c + 1);
    setVersion((v) => v + 1);
  };

  const runBatchEpochs = (epochs: number) => {
    for (let e = 0; e < epochs; e++) {
      netRef.current.trainEpoch(trainSamples, { learningRate: 0.05, optimizer: 'adam', batchSize: 28 });
    }
    setFrozenTrace(null);
    setAfterLoss(null);
    setBpStage(1);
    setPointIdx(findMistakeIdx());
    setVersion((v) => v + 1);
  };

  const resetLab = () => {
    seedRef.current += 5;
    netRef.current = buildPartiallyTrainedNet(seedRef.current);
    setFrozenTrace(null);
    setAfterLoss(null);
    setBpStage(1);
    setNudgeCount(0);
    setVersion((v) => v + 1);
    setPointIdx(findMistakeIdx());
  };

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    if (idx === 0) {
      netRef.current = buildPartiallyTrainedNet(29);
      setFrozenTrace(null);
      setAfterLoss(null);
      setNudgeCount(0);
      setBpStage(1);
      setVersion((v) => v + 1);
      setPointIdx(findMistakeIdx());
    } else if (idx === 1) {
      setFrozenTrace(null);
      setAfterLoss(null);
      setBpStage(2);
    } else if (idx === 2) {
      setFrozenTrace(null);
      setAfterLoss(null);
      setBpStage(3);
    } else {
      applyOneNudge();
    }
  };

  // Draw 2D boundary canvas with clicked dot highlighted
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const size = 290;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const grid = 58;
    const off = document.createElement('canvas');
    off.width = grid;
    off.height = grid;
    const octx = off.getContext('2d');
    if (octx) {
      const img = octx.createImageData(grid, grid);
      const d = img.data;
      for (let py = 0; py < grid; py++) {
        const y = 1 - (py / (grid - 1)) * 2;
        for (let px = 0; px < grid; px++) {
          const x = (px / (grid - 1)) * 2 - 1;
          const p = netRef.current.forward([x, y], false).probs[0];
          const [r, g, b] = valueToRGB(p * 2 - 1);
          const idx = (py * grid + px) * 4;
          d[idx] = r;
          d[idx + 1] = g;
          d[idx + 2] = b;
          d[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.drawImage(off, 0, 0, size, size);
    }

    task.points.forEach((p, idx) => {
      if (p.isTest) return;
      const px = ((p.x + 1) / 2) * size;
      const py = ((1 - p.y) / 2) * size;
      ctx.beginPath();
      ctx.arc(px, py, 4, 0, Math.PI * 2);
      ctx.fillStyle = p.label === 1 ? '#2563eb' : '#ea580c';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.3;
      ctx.stroke();

      if (idx === pointIdx) {
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(px, py, 10.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    });
  }, [task, pointIdx, version]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const y = 1 - ((e.clientY - rect.top) / rect.height) * 2;
    let bestIdx = pointIdx;
    let bestD = Infinity;
    task.points.forEach((p, idx) => {
      if (p.isTest) return;
      const d = Math.hypot(p.x - x, p.y - y);
      if (d < bestD) {
        bestD = d;
        bestIdx = idx;
      }
    });
    if (bestD < 0.25) {
      setPointIdx(bestIdx);
      setFrozenTrace(null);
      setAfterLoss(null);
      setBpStage(1);
    }
  };

  // SVG Layout for the clean 2 -> 3 -> 1 Backprop Lab diagram
  const net = netRef.current;
  const svgW = 540;
  const svgH = 310;
  const cols = [86, 270, 454];
  const yFor = (count: number, i: number) => {
    const span = count === 1 ? 0 : count === 2 ? 120 : 190;
    const start = (svgH - span) / 2 + 12;
    return count === 1 ? svgH / 2 + 12 : start + (i / (count - 1)) * span;
  };

  const prob = liveTrace.probs[0];
  const predCorrect = (prob >= 0.5 ? 1 : 0) === activePoint.label;
  const isTinyError = Math.abs(prob - activePoint.label) < 0.03;

  const caption = useMemo(() => {
    const pct = Math.round(prob * 100);
    const trueStr = activePoint.label === 1 ? 'Thrives (Blue)' : 'Wilts (Coral)';
    if (bpStage === 1) {
      return isTinyError
        ? `Forward Pass: Sunlight (${activePoint.x.toFixed(2)}) & Water (${activePoint.y.toFixed(2)}) flow right → Predicted ${pct}% Thrives, true label is ${trueStr} (already nailed it! Click "Pick a Mistake" to watch a big correction).`
        : `Forward Pass: Sunlight (${activePoint.x.toFixed(2)}) & Water (${activePoint.y.toFixed(2)}) multiply by weights and flow right. Output predicts ${pct}% Thrives, while the true answer is ${trueStr}${predCorrect ? ' (right class, still sharpening confidence).' : ' — a mistake!'}`;
    }
    if (bpStage === 2) {
      if (isTinyError) {
        return `Output Blame: Error is near zero (${liveTrace.loss.toFixed(4)}), so backpropagation leaves weights almost untouched. Click "Pick a Mistake" to see strong blame signals.`;
      }
      const outGrads = liveTrace.weightGrads[1][0];
      const hActs = liveTrace.activations[1];
      let topH = 0;
      for (let i = 1; i < outGrads.length; i++) {
        if (Math.abs(outGrads[i]) > Math.abs(outGrads[topH])) topH = i;
      }
      const dir = outGrads[topH] > 0 ? 'decrease (−)' : 'increase (+)';
      const silent = hActs.filter((a) => Math.abs(a) < 0.01).length;
      return `Output Blame: The prediction was ${prob > activePoint.label ? 'too Blue' : 'too Coral'}. Hidden Neuron H${topH + 1} fired at ${hActs[topH].toFixed(2)} and carries the biggest blame — its weight to Output must ${dir}.${silent > 0 ? ` (${silent} silent neuron${silent > 1 ? 's' : ''} fired at 0.00 → zero blame!)` : ''}`;
    }
    if (bpStage === 3) {
      if (isTinyError) return `Feedback Backward: Because output error is near zero, almost no nudge flows back to Layer 1.`;
      const hDeltas = liveTrace.nodeDeltas[0];
      const dirs = hDeltas.map((d, i) =>
        Math.abs(d) < 0.01 ? `H${i + 1}: stay put` : `H${i + 1}: fire ${d > 0 ? 'LESS ↓' : 'MORE ↑'}`
      );
      return `Pass Feedback Back (Toy-Company Chain): The output tells each hidden neuron how to adjust (${dirs.join(', ')}), and each hidden neuron passes those nudges back to its Sunlight & Water weights!`;
    }
    return `Weights Nudged! Loss on this dot moved from ${liveTrace.loss.toFixed(3)} → ${(afterLoss ?? liveTrace.loss).toFixed(3)}. Click "Apply Nudges" again or run +15 Training Epochs to see repeated nudges shape the entire ring!`;
  }, [bpStage, prob, activePoint, predCorrect, isTinyError, liveTrace, afterLoss]);

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="backprop-steps" style={{ marginBottom: 0 }}>
          <button type="button" className={`bp-pill ${bpStage === 1 ? 'active' : ''}`} onClick={() => setBpStage(1)}>
            1. Forward Pass →
          </button>
          <button type="button" className={`bp-pill ${bpStage === 2 ? 'active' : ''}`} onClick={() => setBpStage(2)}>
            2. ← Output Blame
          </button>
          <button type="button" className={`bp-pill ${bpStage === 3 ? 'active' : ''}`} onClick={() => setBpStage(3)}>
            3. ← Hidden Feedback
          </button>
          <button type="button" className={`bp-pill ${bpStage === 4 ? 'active' : ''}`} onClick={applyOneNudge}>
            4. Apply Nudges ✓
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
              <span className="metric-label">Nudges</span>
              <span className="metric-value">{nudgeCount}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Overall Accuracy</span>
              <span className="metric-value blue">{Math.round(evalTrain.accuracy * 100)}%</span>
            </div>
          </div>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive ? (
          <GuidedTourBar
            steps={BACKPROP_TOUR_STEPS}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyTourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={() => {
              setTourActive(false);
              setTourAutoPlay(false);
            }}
          />
        ) : (
          <div
            className="try-banner"
            style={
              !predCorrect
                ? { background: '#fff7ed', borderColor: '#fed7aa' }
                : { background: '#eff6ff', borderColor: '#bfdbfe' }
            }
          >
            <span>{caption}</span>
          </div>
        )}

        <div className="l2-layout">
          {/* Left: Spacious Backprop SVG (2 -> 3 -> 1) */}
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">
                  Slow-Motion Backpropagation (2 → 3 → 1 Network)
                </h3>
                <div className="canvas-panel-sub">
                  {bpStage === 1
                    ? 'Forward flow (L → R): numbers multiply by weights into each neuron'
                    : bpStage === 2
                      ? 'Backward blame (R → L): thick lines + (−)/(+) show Layer 2 weight updates'
                      : bpStage === 3
                        ? 'Full chain backward (R → L): feedback reaches Layer 1 weights too'
                        : 'Weights updated! Inspect again or pick the next mistake'}
                </div>
              </div>
              <span
                style={{
                  fontSize: '0.73rem',
                  fontWeight: 700,
                  padding: '2px 8px',
                  borderRadius: 999,
                  background: predCorrect ? '#ecfdf5' : '#fff7ed',
                  color: predCorrect ? '#047857' : '#c2410c',
                  border: `1px solid ${predCorrect ? '#a7f3d0' : '#fed7aa'}`,
                }}
              >
                {predCorrect
                  ? `✓ Right (Loss ${liveTrace.loss.toFixed(3)})`
                  : `✗ Mistake (Loss ${liveTrace.loss.toFixed(2)})`}
              </span>
            </div>

            <svg
              role="img"
              aria-label="Slow-motion backpropagation diagram showing forward values and backward weight nudges"
              viewBox={`0 0 ${svgW} ${svgH}`}
              style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
            >
              {/* Toy-company role headers */}
              <text x={cols[0]} y={18} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#64748b">
                INPUTS (RAW DATA)
              </text>
              <text x={cols[1]} y={18} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#1d4ed8">
                HIDDEN (DESIGNERS)
              </text>
              <text x={cols[2]} y={18} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0f172a">
                OUTPUT (EXECUTIVE)
              </text>

              {/* Edges with live weights & (+/-) backprop nudges */}
              {net.weights.map((layerW, l) =>
                layerW.map((row, o) =>
                  row.map((w, i) => {
                    const x1 = cols[l] + 34;
                    const y1 = yFor(net.layerSizes[l], i);
                    const x2 = cols[l + 1] - 34;
                    const y2 = yFor(net.layerSizes[l + 1], o);
                    const grad = liveTrace.weightGrads[l][o][i];
                    const showGrad = (bpStage === 2 && l === 1) || bpStage === 3 || bpStage === 4;

                    const stroke = showGrad
                      ? Math.abs(grad) < 0.015
                        ? '#cbd5e1'
                        : grad > 0
                          ? '#ea580c'
                          : '#2563eb'
                      : w >= 0
                        ? '#2563eb'
                        : '#ea580c';

                    const width = showGrad
                      ? Math.max(1.3, Math.min(7, 1.3 + Math.abs(grad) * 8))
                      : Math.max(1.3, Math.min(6, 1 + Math.abs(w) * 1.9));

                    const mx = (x1 + x2) / 2;
                    const my = (y1 + y2) / 2;

                    return (
                      <g key={`${l}-${o}-${i}`}>
                        <line
                          x1={x1}
                          y1={y1}
                          x2={x2}
                          y2={y2}
                          stroke={stroke}
                          strokeWidth={width}
                          strokeOpacity={showGrad && Math.abs(grad) < 0.015 ? 0.35 : 0.85}
                          strokeDasharray={showGrad && bpStage !== 4 && Math.abs(grad) >= 0.015 ? '6 3' : undefined}
                        />
                        {showGrad && Math.abs(grad) >= 0.02 ? (
                          <g transform={`translate(${mx}, ${my})`}>
                            <rect
                              x={-22}
                              y={-10}
                              width={44}
                              height={20}
                              rx={10}
                              fill={grad > 0 ? '#fff7ed' : '#eff6ff'}
                              stroke={grad > 0 ? '#ea580c' : '#2563eb'}
                              strokeWidth={1.4}
                            />
                            <text
                              textAnchor="middle"
                              y={3.5}
                              fontSize="10"
                              fontWeight="700"
                              fontFamily="JetBrains Mono, monospace"
                              fill={grad > 0 ? '#c2410c' : '#1d4ed8'}
                            >
                              {grad > 0 ? '−' : '+'}
                              {(Math.abs(grad) * nudgeLr).toFixed(2)}
                            </text>
                          </g>
                        ) : (
                          <g transform={`translate(${mx}, ${my})`}>
                            <rect x={-16} y={-8} width={32} height={16} rx={4} fill="rgba(255,255,255,0.9)" />
                            <text
                              textAnchor="middle"
                              y={3.5}
                              fontSize="9.5"
                              fontFamily="JetBrains Mono, monospace"
                              fill="#64748b"
                            >
                              {w >= 0 ? `+${w.toFixed(1)}` : w.toFixed(1)}
                            </text>
                          </g>
                        )}
                      </g>
                    );
                  })
                )
              )}

              {/* Nodes with large crisp activation & feedback readouts */}
              {net.layerSizes.map((sz, l) =>
                Array.from({ length: sz }, (_, i) => {
                  const cx = cols[l];
                  const cy = yFor(sz, i);
                  const act = liveTrace.activations[l][i];
                  const delta = l > 0 ? liveTrace.nodeDeltas[l - 1][i] : 0;
                  const title =
                    l === 0
                      ? i === 0
                        ? 'Sunlight'
                        : 'Water'
                      : l === 1
                        ? `Hidden H${i + 1}`
                        : 'Prediction';
                  const isSilent = l === 1 && Math.abs(act) < 0.01;
                  const showFeedback = l === 1 && bpStage >= 3 && Math.abs(delta) >= 0.015;

                  return (
                    <g key={`n-${l}-${i}`} transform={`translate(${cx - 34}, ${cy - 26})`}>
                      <rect
                        width={68}
                        height={52}
                        rx={10}
                        fill={
                          l === 2
                            ? prob >= 0.5
                              ? '#eff6ff'
                              : '#fff7ed'
                            : isSilent
                              ? '#f8fafc'
                              : '#ffffff'
                        }
                        stroke={
                          l === 2
                            ? predCorrect
                              ? '#059669'
                              : '#ea580c'
                            : showFeedback
                              ? delta > 0
                                ? '#ea580c'
                                : '#2563eb'
                              : '#94a3b8'
                        }
                        strokeWidth={l === 2 || showFeedback ? 2.2 : 1.5}
                      />
                      <text x={34} y={16} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#64748b">
                        {title}
                      </text>
                      <text
                        x={34}
                        y={34}
                        textAnchor="middle"
                        fontSize="13"
                        fontWeight="700"
                        fontFamily="JetBrains Mono, monospace"
                        fill={isSilent ? '#94a3b8' : '#0f172a'}
                      >
                        {l === 2 ? `${Math.round(act * 100)}%` : act.toFixed(2)}
                      </text>
                      {showFeedback && (
                        <text
                          x={34}
                          y={47}
                          textAnchor="middle"
                          fontSize="9"
                          fontWeight="700"
                          fill={delta > 0 ? '#c2410c' : '#1d4ed8'}
                        >
                          {delta > 0 ? 'fire LESS ↓' : 'fire MORE ↑'}
                        </text>
                      )}
                      {l === 2 && (
                        <text
                          x={34}
                          y={47}
                          textAnchor="middle"
                          fontSize="8.8"
                          fontWeight="700"
                          fill={activePoint.label === 1 ? '#1d4ed8' : '#c2410c'}
                        >
                          want {activePoint.label === 1 ? '100%' : '0%'}
                        </text>
                      )}
                    </g>
                  );
                })
              )}
            </svg>
          </div>

          {/* Right: 2D Plot to Pick Any Dot & Watch Boundary Shift */}
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">Pick Any Dot (Plant Survival)</h3>
                <div className="canvas-panel-sub">Black ring = dot currently flowing through the net</div>
              </div>
            </div>
            <canvas
              ref={canvasRef}
              className="interactive-canvas"
              style={{
                width: '100%',
                maxWidth: 290,
                aspectRatio: '1 / 1',
                margin: '0 auto',
                border: '1px solid #e2e8f0',
                cursor: 'pointer',
              }}
              onClick={handleCanvasClick}
            />
            <div style={{ marginTop: '0.7rem', display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-sm btn-soft"
                onClick={() => {
                  setFrozenTrace(null);
                  setAfterLoss(null);
                  setBpStage(1);
                  setPointIdx(findMistakeIdx());
                }}
              >
                Pick a Mistake
              </button>
              <button type="button" className="btn btn-sm btn-primary" onClick={() => runBatchEpochs(15)}>
                +15 Full Training Epochs
              </button>
            </div>
          </div>
        </div>

        <div className="controls-bar">
          {bpStage < 3 && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setBpStage((s) => (s + 1) as 2 | 3)}
            >
              Next Backprop Step →
            </button>
          )}
          {bpStage === 3 && (
            <button type="button" className="btn btn-primary" onClick={applyOneNudge}>
              Apply Weight Nudges →
            </button>
          )}
          {bpStage === 4 && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                setFrozenTrace(null);
                setAfterLoss(null);
                setBpStage(1);
              }}
            >
              Re-Inspect This Dot
            </button>
          )}
          <button type="button" className="btn btn-soft" onClick={applyOneNudge}>
            Nudge 1× Now
          </button>
          <button type="button" className="btn" onClick={resetLab}>
            Reset to Unfinished Net
          </button>
          <RangeSlider
            label="Nudge Size (Learning Rate)"
            value={nudgeLr}
            min={0.05}
            max={0.8}
            step={0.05}
            displayValue={nudgeLr.toFixed(2)}
            onChange={setNudgeLr}
          />
        </div>
      </div>
    </div>
  );
}
