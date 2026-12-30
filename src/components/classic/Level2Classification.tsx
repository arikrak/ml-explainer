import { useEffect, useMemo, useRef, useState } from 'react';
import {
  computeConfusion1D,
  fitLinear1D,
  fitLogistic1D,
  fitLogistic2D,
  getSpam1DDataset,
  sigmoid,
} from '../../ml/classicML';
import { generateClassificationTask } from '../../ml/datasets2d';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { RangeSlider } from '../shared/RangeSlider';

type Stage2 = '2a' | '2b';

const CLASS_TOUR_STEPS: TourStep[] = [
  {
    title: 'Why a Straight Line Breaks on Yes/No Data',
    body: 'We fit a regular straight line to Spam vs. Not-Spam emails with two obvious spam outliers on the far right. Notice how the line shoots absurdly past 100% and gets tilted so far sideways that it misses borderline spam!',
  },
  {
    title: 'The S-Curve (Logistic Regression)',
    body: 'Switching to the Logistic S-Curve squeezes every prediction cleanly between 0% and 100% — and notice how those extreme outliers on the right barely pull the decision boundary at all.',
  },
  {
    title: 'Choosing Your Cutoff Threshold',
    body: 'Raising the Spam Cutoff to 80% eliminates False Alarms (zero real emails sent to spam), at the cost of letting a few borderline spam emails slip through. Real spam filters tune this exact trade-off!',
  },
  {
    title: '2D Boundaries & Hand-Crafted Features',
    body: 'On the 2D Plant Survival ring, a plain straight boundary gets stuck around 50%. Toggle on the hand-crafted feature "Distance² (x² + y²)" — suddenly Classic ML wraps right around the ring! Next tab: how Neural Networks learn features automatically.',
  },
];

export function Level2Classification() {
  const [stage, setStage] = useState<Stage2>('2a');

  // 2A state: 1D Spam classification
  const [modelType, setModelType] = useState<'logistic' | 'linear'>('logistic');
  const [includeOutlier, setIncludeOutlier] = useState(false);
  const [threshold, setThreshold] = useState(0.5);

  // 2B state: 2D Logistic Regression + Hand-crafted radial feature
  const [dataset2d, setDataset2d] = useState<'loan' | 'plant'>('loan');
  const [useRadiusFeature, setUseRadiusFeature] = useState(false);

  // Guided Tour state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const canvas2dRef = useRef<HTMLCanvasElement | null>(null);

  const points1d = useMemo(() => getSpam1DDataset(includeOutlier), [includeOutlier]);
  const lin1d = useMemo(() => fitLinear1D(points1d), [points1d]);
  const log1d = useMemo(() => fitLogistic1D(points1d), [points1d]);

  const predict1d = (x: number) =>
    modelType === 'logistic' ? sigmoid(log1d.w * x + log1d.b) : lin1d.slope * x + lin1d.intercept;

  const conf1d = useMemo(
    () => computeConfusion1D(points1d, predict1d, threshold),
    [points1d, modelType, lin1d, log1d, threshold]
  );

  // Decision boundary x where predict1d(x) === threshold
  const boundaryX = useMemo(() => {
    if (modelType === 'logistic') {
      const logit = Math.log(threshold / (1 - threshold));
      return (logit - log1d.b) / log1d.w;
    }
    return Math.abs(lin1d.slope) > 1e-6 ? (threshold - lin1d.intercept) / lin1d.slope : 5;
  }, [modelType, threshold, log1d, lin1d]);

  // 2B models
  const task2d = useMemo(() => generateClassificationTask(dataset2d, 0.08, 77), [dataset2d]);
  const model2d = useMemo(
    () => fitLogistic2D(task2d.points, dataset2d === 'plant' && useRadiusFeature),
    [task2d, dataset2d, useRadiusFeature]
  );

  // Draw 2B canvas
  useEffect(() => {
    if (stage !== '2b') return;
    const canvas = canvas2dRef.current;
    if (!canvas) return;
    const size = 320;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const grid = 64;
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
          const p = model2d.predict(x, y);
          const v = p * 2 - 1;
          let r = 255;
          let g = 255;
          let b = 255;
          if (v >= 0) {
            const t = v * 0.78;
            r = Math.round(255 - t * (255 - 37));
            g = Math.round(255 - t * (255 - 99));
            b = Math.round(255 - t * (255 - 235));
          } else {
            const t = -v * 0.78;
            r = Math.round(255 - t * (255 - 234));
            g = Math.round(255 - t * (255 - 88));
            b = Math.round(255 - t * (255 - 12));
          }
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

    for (const pt of task2d.points) {
      const px = ((pt.x + 1) / 2) * size;
      const py = ((1 - pt.y) / 2) * size;
      ctx.beginPath();
      ctx.arc(px, py, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 1 ? '#2563eb' : '#ea580c';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }

    ctx.font = '600 11px Inter, sans-serif';
    const xl = `${task2d.xLabel} →`;
    const xw = ctx.measureText(xl).width + 12;
    ctx.fillStyle = 'rgba(255,255,255,0.86)';
    ctx.beginPath();
    ctx.roundRect(size - xw - 6, size - 23, xw, 18, 5);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.textAlign = 'right';
    ctx.fillText(xl, size - 12, size - 10);

    const yl = `↑ ${task2d.yLabel}`;
    const yw = ctx.measureText(yl).width + 12;
    ctx.fillStyle = 'rgba(255,255,255,0.86)';
    ctx.beginPath();
    ctx.roundRect(6, 6, yw, 18, 5);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.textAlign = 'left';
    ctx.fillText(yl, 12, 19);
  }, [stage, model2d, task2d]);

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    if (idx === 0) {
      setStage('2a');
      setModelType('linear');
      setIncludeOutlier(true);
      setThreshold(0.5);
    } else if (idx === 1) {
      setStage('2a');
      setModelType('logistic');
      setIncludeOutlier(true);
      setThreshold(0.5);
    } else if (idx === 2) {
      setStage('2a');
      setModelType('logistic');
      setIncludeOutlier(false);
      setThreshold(0.8);
    } else {
      setStage('2b');
      setDataset2d('plant');
      setUseRadiusFeature(false);
    }
  };

  // 1D SVG plot geometry
  const svgW = 540;
  const svgH = 290;
  const padL = 54;
  const padR = 22;
  const padT = 26;
  const padB = 42;
  const xMax = includeOutlier ? 22 : 10.5;
  const yMin = -0.2;
  const yMax = 1.3;
  const xToPx = (x: number) => padL + (x / xMax) * (svgW - padL - padR);
  const yToPx = (y: number) =>
    svgH - padB - ((y - yMin) / (yMax - yMin)) * (svgH - padT - padB);

  const curvePath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 90; i++) {
      const x = (i / 90) * xMax;
      const y = predict1d(x);
      pts.push(`${i === 0 ? 'M' : 'L'}${xToPx(x).toFixed(1)},${yToPx(y).toFixed(1)}`);
    }
    return pts.join(' ');
  }, [xMax, modelType, lin1d, log1d]);

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Classification stages">
          <button type="button" aria-pressed={stage === '2a'} onClick={() => setStage('2a')}>
            2A. Spam Detection (S-Curve vs. Line)
          </button>
          <button type="button" aria-pressed={stage === '2b'} onClick={() => setStage('2b')}>
            2B. 2D Boundaries &amp; Feature Engineering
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
              <span className="metric-label">Accuracy</span>
              <span className="metric-value blue">
                {stage === '2a'
                  ? `${Math.round(conf1d.accuracy * 100)}%`
                  : `${Math.round(model2d.accuracy * 100)}%`}
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive ? (
          <GuidedTourBar
            steps={CLASS_TOUR_STEPS}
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
          <div className="try-banner">
            {stage === '2a' ? (
              <span>
                <strong>Try this:</strong> Switch between <strong>Logistic S-Curve</strong> and{' '}
                <strong>Straight Line</strong>, then click <strong>Add Spam Outliers</strong>. Watch
                the straight line break above 100% and drift off-target, while the S-curve stays
                bounded between 0% and 100% — then drag the <strong>Cutoff Threshold</strong> to
                trade off False Alarms vs. Missed Spam!
              </span>
            ) : (
              <span>
                <strong>Try this:</strong> Logistic Regression cleanly separates{' '}
                <strong>Loan Approval</strong> with a straight cut, but gets stuck on{' '}
                <strong>Plant Survival (Ring)</strong>. Turn on the hand-crafted feature{' '}
                <code>Distance² (x² + y²)</code> to see how Classic ML relied on human feature
                engineering!
              </span>
            )}
          </div>
        )}

        {stage === '2a' && (
          <div className="panel-grid-2">
            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">Email Spam Probability vs. Suspicious Score</h3>
                  <div className="canvas-panel-sub">
                    Blue dots = Spam (100%) · Orange dots = Normal Email (0%)
                  </div>
                </div>
                <div className="segmented" role="group" aria-label="1D classification model">
                  <button
                    type="button"
                    aria-pressed={modelType === 'logistic'}
                    onClick={() => setModelType('logistic')}
                  >
                    Logistic S-Curve
                  </button>
                  <button
                    type="button"
                    aria-pressed={modelType === 'linear'}
                    onClick={() => setModelType('linear')}
                  >
                    Straight Line
                  </button>
                </div>
              </div>

              <svg
                role="img"
                aria-label="1D spam classification curve comparing logistic S-curve and straight line"
                viewBox={`0 0 ${svgW} ${svgH}`}
                style={{ width: '100%', height: 'auto', display: 'block' }}
              >
                {/* Out-of-bounds warning bands (>100% and <0%) */}
                <rect
                  x={padL}
                  y={padT}
                  width={svgW - padL - padR}
                  height={yToPx(1) - padT}
                  fill="rgba(234, 88, 12, 0.06)"
                />
                <rect
                  x={padL}
                  y={yToPx(0)}
                  width={svgW - padL - padR}
                  height={svgH - padB - yToPx(0)}
                  fill="rgba(234, 88, 12, 0.06)"
                />

                {/* Horizontal probability guides */}
                {[0, 0.5, 1].map((yv) => (
                  <g key={yv}>
                    <line
                      x1={padL}
                      y1={yToPx(yv)}
                      x2={svgW - padR}
                      y2={yToPx(yv)}
                      stroke={yv === 0.5 ? '#e2e8f0' : '#cbd5e1'}
                      strokeDasharray={yv === 0.5 ? '3 3' : undefined}
                    />
                    <text x={padL - 8} y={yToPx(yv) + 4} textAnchor="end" fontSize="10.5" fill="#64748b">
                      {Math.round(yv * 100)}%
                    </text>
                  </g>
                ))}

                {/* Interactive decision threshold line */}
                <line
                  x1={padL}
                  y1={yToPx(threshold)}
                  x2={svgW - padR}
                  y2={yToPx(threshold)}
                  stroke="#0f172a"
                  strokeWidth={1.5}
                  strokeDasharray="5 4"
                />
                {boundaryX >= 0 && boundaryX <= xMax && (
                  <line
                    x1={xToPx(boundaryX)}
                    y1={yToPx(threshold)}
                    x2={xToPx(boundaryX)}
                    y2={yToPx(0)}
                    stroke="#0f172a"
                    strokeWidth={1.3}
                    strokeDasharray="3 3"
                  />
                )}

                {/* Fitted curve clipped cleanly */}
                <defs>
                  <clipPath id="clip-class-1d">
                    <rect x={padL} y={padT} width={svgW - padL - padR} height={svgH - padT - padB} />
                  </clipPath>
                </defs>
                <path
                  d={curvePath}
                  fill="none"
                  stroke={modelType === 'logistic' ? '#2563eb' : '#ea580c'}
                  strokeWidth={2.75}
                  clipPath="url(#clip-class-1d)"
                />

                {/* Data points */}
                {points1d.map((pt, i) => {
                  const pred = predict1d(pt.x) >= threshold ? 1 : 0;
                  const wrong = pred !== pt.y;
                  return (
                    <g key={i} transform={`translate(${xToPx(pt.x)}, ${yToPx(pt.y)})`}>
                      {wrong && (
                        <circle r={8.5} fill="none" stroke="#dc2626" strokeWidth={1.8} strokeDasharray="2 2" />
                      )}
                      <circle
                        r={pt.isOutlier ? 5.8 : 4.5}
                        fill={pt.y === 1 ? '#2563eb' : '#ea580c'}
                        stroke="#ffffff"
                        strokeWidth={1.5}
                      />
                    </g>
                  );
                })}

                {/* Axes labels */}
                <text
                  x={padL + (svgW - padL - padR) / 2}
                  y={svgH - 8}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="600"
                  fill="#334155"
                >
                  Suspicious Link Score →
                </text>
                <text x={padL + 6} y={padT + 12} fontSize="9.5" fill="#c2410c" fontWeight="600">
                  Impossible (&gt;100%)
                </text>
              </svg>
            </div>

            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">Spam Filter Outcome at {Math.round(threshold * 100)}% Cutoff</h3>
                  <div className="canvas-panel-sub">
                    Emails predicted ≥ {Math.round(threshold * 100)}% go to Spam
                  </div>
                </div>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: '0.6rem',
                  marginBottom: '0.9rem',
                }}
              >
                <div style={{ padding: '0.65rem', borderRadius: 9, background: '#eff6ff', border: '1px solid #bfdbfe' }}>
                  <div className="metric-label" style={{ color: '#1d4ed8' }}>Spam Caught ✓</div>
                  <div className="metric-value blue">{conf1d.tp}</div>
                  <div style={{ fontSize: '0.73rem', color: '#475569' }}>Real spam blocked</div>
                </div>
                <div style={{ padding: '0.65rem', borderRadius: 9, background: '#ecfdf5', border: '1px solid #a7f3d0' }}>
                  <div className="metric-label" style={{ color: '#047857' }}>Safe Inbox ✓</div>
                  <div className="metric-value" style={{ color: '#047857' }}>{conf1d.tn}</div>
                  <div style={{ fontSize: '0.73rem', color: '#475569' }}>Normal mail delivered</div>
                </div>
                <div style={{ padding: '0.65rem', borderRadius: 9, background: '#fff7ed', border: '1px solid #fed7aa' }}>
                  <div className="metric-label" style={{ color: '#c2410c' }}>False Alarms ✗</div>
                  <div className="metric-value coral">{conf1d.fp}</div>
                  <div style={{ fontSize: '0.73rem', color: '#475569' }}>Good email sent to spam!</div>
                </div>
                <div style={{ padding: '0.65rem', borderRadius: 9, background: '#fff7ed', border: '1px solid #fed7aa' }}>
                  <div className="metric-label" style={{ color: '#c2410c' }}>Missed Spam ✗</div>
                  <div className="metric-value coral">{conf1d.fn}</div>
                  <div style={{ fontSize: '0.73rem', color: '#475569' }}>Spam reached your inbox</div>
                </div>
              </div>

              <RangeSlider
                label="Decision Threshold (Cutoff)"
                value={threshold}
                min={0.15}
                max={0.85}
                step={0.05}
                displayValue={`${Math.round(threshold * 100)}%`}
                onChange={setThreshold}
              />

              <div style={{ marginTop: '0.75rem' }}>
                <button
                  type="button"
                  className={`btn btn-sm ${includeOutlier ? 'btn-coral' : 'btn-soft'}`}
                  aria-pressed={includeOutlier}
                  onClick={() => setIncludeOutlier((v) => !v)}
                >
                  {includeOutlier
                    ? 'Extreme Spam Outliers Added (Click to Remove)'
                    : 'Add 2 Extreme Spam Outliers'}
                </button>
              </div>
            </div>
          </div>
        )}

        {stage === '2b' && (
          <div className="panel-grid-2">
            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">2D Logistic Regression ({task2d.title})</h3>
                  <div className="canvas-panel-sub">
                    Background shading = predicted probability (Blue = {task2d.class1Label}, Coral ={' '}
                    {task2d.class0Label})
                  </div>
                </div>
              </div>
              <canvas
                ref={canvas2dRef}
                className="interactive-canvas"
                style={{ width: 320, height: 320, margin: '0 auto', border: '1px solid #e2e8f0' }}
              />
            </div>

            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">Where Classic Classification Hits a Wall</h3>
                  <div className="canvas-panel-sub">
                    Compare a linear task vs. a non-linear ring — and try hand-crafting a feature!
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap', marginBottom: '0.9rem' }}>
                <button
                  type="button"
                  className={`btn btn-sm ${dataset2d === 'loan' ? 'btn-primary' : ''}`}
                  onClick={() => {
                    setDataset2d('loan');
                    setUseRadiusFeature(false);
                  }}
                >
                  Loan Approval (Straight Cut Works)
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${dataset2d === 'plant' ? 'btn-primary' : ''}`}
                  onClick={() => setDataset2d('plant')}
                >
                  Plant Survival Ring (Straight Cut Fails)
                </button>
              </div>

              {dataset2d === 'plant' && (
                <div
                  style={{
                    padding: '0.8rem 0.9rem',
                    borderRadius: 10,
                    background: useRadiusFeature ? '#ecfdf5' : '#fff7ed',
                    border: `1.5px solid ${useRadiusFeature ? '#a7f3d0' : '#fed7aa'}`,
                    marginBottom: '0.85rem',
                  }}
                >
                  <div
                    style={{
                      fontSize: '0.82rem',
                      fontWeight: 700,
                      color: useRadiusFeature ? '#047857' : '#c2410c',
                      marginBottom: 6,
                    }}
                  >
                    {useRadiusFeature
                      ? 'Human Feature Engineering Solved It (96%+)!'
                      : 'Raw (Sunlight, Water) Only → Stuck at ~50%!'}
                  </div>
                  <p style={{ margin: '0 0 0.7rem', fontSize: '0.82rem', color: '#334155' }}>
                    {useRadiusFeature
                      ? 'By handing the model a new feature — distance² from center (x² + y²) — a plain linear classifier can now separate inner vs. outer points! That works for simple rings, but nobody can hand-craft formulas for cat photos or language.'
                      : 'Logistic Regression can only slice raw inputs with a single straight line. Click below to hand-craft a new feature for it:'}
                  </p>
                  <button
                    type="button"
                    className={`btn btn-sm ${useRadiusFeature ? 'btn-primary' : 'btn-coral'}`}
                    aria-pressed={useRadiusFeature}
                    onClick={() => setUseRadiusFeature((v) => !v)}
                  >
                    {useRadiusFeature
                      ? '✓ Using Hand-Crafted Feature: x² + y²'
                      : '+ Add Hand-Crafted Feature: Distance² (x² + y²)'}
                  </button>
                </div>
              )}

              <div style={{ fontSize: '0.83rem', color: '#475569', lineHeight: 1.55 }}>
                <strong>Active Input Features:</strong>{' '}
                <code style={{ fontFamily: 'JetBrains Mono, monospace', color: '#1d4ed8' }}>
                  {dataset2d === 'plant' && useRadiusFeature
                    ? '[Sunlight, Water, Sunlight² + Water²]'
                    : `[${task2d.xLabel}, ${task2d.yLabel}]`}
                </code>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
