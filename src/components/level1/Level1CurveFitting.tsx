import { useEffect, useMemo, useRef, useState } from 'react';
import {
  computeDataStats,
  computeLinearGradients,
  computeLinearMSE,
  computePolynomialMSE,
  findOptimalLinearParams,
  fitPolynomial,
  predictLinear,
  sampleLossCurve1D,
  sampleLossGrid2D,
  stepLinearGD,
  type LinearParams,
  type Point2D,
} from '../../ml/regression';
import { getRegressionDataset } from '../../ml/datasets2d';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { RangeSlider } from '../shared/RangeSlider';

const LEVEL1_TOUR_STEPS: TourStep[] = [
  {
    title: 'Measuring Error Visually',
    body: 'We start with a deliberately bad line (Slope = −1.20). Each orange box is the squared error for a dot, and the orange dot sits high up the left wall of the Loss Valley on the right.',
  },
  {
    title: 'Gradient Descent Rolls Downhill',
    body: 'Watch Gradient Descent automatically check the orange tangent line’s steepness and step downhill: the fitted line snaps cleanly through the data as the dot rolls to the bottom of the valley.',
  },
  {
    title: 'Too Big a Step Size Overshoots!',
    body: 'Now we crank Step Size (Learning Rate) up to 1.04 — watch the dot overshoot the bottom and bounce back and forth up opposite sides of the U-shaped bowl!',
  },
  {
    title: 'Curves & Overfitting',
    body: 'Switching to curved braking data with a Degree-8 curve: training error drops near zero as the curve bends to hit every black dot, yet unseen orange test error spikes! Try dialing flexibility back to Degree 2.',
  },
];

type Level1Stage = '1a' | '1b' | '1c';
type ErrorViz = 'bars' | 'squares' | 'none';

export function Level1CurveFitting() {
  const [stage, setStage] = useState<Level1Stage>('1a');
  const [customPoints, setCustomPoints] = useState<Point2D[]>(
    () => getRegressionDataset('heightWeight').points
  );
  const brakingDs = useMemo(() => getRegressionDataset('braking'), []);
  const heightDs = useMemo(() => getRegressionDataset('heightWeight'), []);

  const activeDs = stage === '1c' ? brakingDs : heightDs;
  const activePoints = stage === '1c' ? brakingDs.points : customPoints;
  const trainPoints = useMemo(() => activePoints.filter((p) => !p.isTest), [activePoints]);
  const testPoints = useMemo(() => activePoints.filter((p) => p.isTest), [activePoints]);
  const stats = useMemo(() => computeDataStats(activePoints), [activePoints]);

  // Linear model state (1a & 1b)
  const [params, setParams] = useState<LinearParams>({ slope: -0.9, intercept: 0 });
  const [trail, setTrail] = useState<LinearParams[]>([{ slope: -0.9, intercept: 0 }]);
  const [lr, setLr] = useState(0.18);
  const [isPlaying, setIsPlaying] = useState(false);
  const [stepCount, setStepCount] = useState(0);
  const [errorViz, setErrorViz] = useState<ErrorViz>('bars');

  // Stage 1c state (curves & overfitting)
  const [polyDegree, setPolyDegree] = useState(1);
  const [showTestPoints, setShowTestPoints] = useState(true);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyLevel1TourStep = (idx: number) => {
    setTourIdx(idx);
    if (idx === 0) {
      setIsPlaying(false);
      setStage('1a');
      setErrorViz('squares');
      const start = { slope: -1.2, intercept: 0 };
      setParams(start);
      setTrail([start]);
      setStepCount(0);
      setLr(0.2);
    } else if (idx === 1) {
      setStage('1a');
      setErrorViz('bars');
      const start = { slope: -1.1, intercept: 0 };
      setParams(start);
      setTrail([start]);
      setStepCount(0);
      setLr(0.22);
      setIsPlaying(true);
    } else if (idx === 2) {
      setStage('1a');
      setErrorViz('bars');
      const start = { slope: -0.95, intercept: 0 };
      setParams(start);
      setTrail([start]);
      setStepCount(0);
      setLr(1.04);
      setIsPlaying(true);
    } else {
      setIsPlaying(false);
      setStage('1c');
      setErrorViz('bars');
      setShowTestPoints(true);
      setPolyDegree(8);
    }
  };

  const startTour = () => {
    setTourActive(true);
    setTourAutoPlay(false);
    applyLevel1TourStep(0);
  };

  const exitTour = () => {
    setTourActive(false);
    setTourAutoPlay(false);
    setIsPlaying(false);
  };

  // Interactive plot state
  const [hoverX, setHoverX] = useState<number | null>(null);
  const dragModeRef = useRef<'none' | 'leftHandle' | 'rightHandle'>('none');

  const plotCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lossCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const lockIntercept = stage === '1a';

  // Switch stage cleanly
  const handleStageChange = (next: Level1Stage) => {
    setIsPlaying(false);
    setStage(next);
    if (next === '1a') {
      const start = { slope: -0.9, intercept: 0 };
      setParams(start);
      setTrail([start]);
      setStepCount(0);
      setLr(0.18);
    } else if (next === '1b') {
      const start = { slope: -0.8, intercept: 1.05 };
      setParams(start);
      setTrail([start]);
      setStepCount(0);
      setLr(0.18);
    } else {
      setPolyDegree(1);
    }
  };

  const currentLoss = useMemo(
    () => computeLinearMSE(trainPoints, params, stats),
    [trainPoints, params, stats]
  );
  const currentGrads = useMemo(
    () => computeLinearGradients(trainPoints, params, stats),
    [trainPoints, params, stats]
  );
  const optimalParams = useMemo(
    () => findOptimalLinearParams(trainPoints, stats),
    [trainPoints, stats]
  );
  const lossCurve1D = useMemo(
    () => sampleLossCurve1D(trainPoints, lockIntercept ? 0 : params.intercept, stats, -2.0, 2.6, 90),
    [trainPoints, lockIntercept, params.intercept, stats]
  );
  const lossGrid2D = useMemo(
    () =>
      stage === '1b'
        ? sampleLossGrid2D(trainPoints, stats, -1.6, 2.4, -1.6, 1.6, 56)
        : null,
    [stage, trainPoints, stats]
  );

  // Polynomial model for 1C
  const polyModel = useMemo(
    () => fitPolynomial(trainPoints, polyDegree, activeDs.xDomain[0], activeDs.xDomain[1]),
    [trainPoints, polyDegree, activeDs.xDomain]
  );
  const polyTrainMSE = useMemo(
    () => computePolynomialMSE(trainPoints, polyModel, stats.yScale),
    [trainPoints, polyModel, stats.yScale]
  );
  const polyTestMSE = useMemo(
    () => computePolynomialMSE(testPoints, polyModel, stats.yScale),
    [testPoints, polyModel, stats.yScale]
  );

  const doStep = () => {
    setParams((prev) => {
      const { next } = stepLinearGD(trainPoints, prev, lr, lockIntercept, stats);
      setTrail((t) => [...t.slice(-60), next]);
      return next;
    });
    setStepCount((c) => c + 1);
  };

  const resetLinear = () => {
    setIsPlaying(false);
    const start = stage === '1a' ? { slope: -0.9, intercept: 0 } : { slope: -0.8, intercept: 1.05 };
    setParams(start);
    setTrail([start]);
    setStepCount(0);
  };

  // Auto-play gradient descent loop
  useEffect(() => {
    if (!isPlaying || stage === '1c') return;
    const id = window.setInterval(() => {
      setParams((prev) => {
        const { next, grads } = stepLinearGD(trainPoints, prev, lr, lockIntercept, stats);
        setTrail((t) => [...t.slice(-60), next]);
        const gradMag = Math.abs(grads.dSlope) + (lockIntercept ? 0 : Math.abs(grads.dIntercept));
        if (gradMag < 0.002 && Math.abs(next.slope - prev.slope) < 0.0005) {
          setIsPlaying(false);
        }
        return next;
      });
      setStepCount((c) => c + 1);
    }, 150);
    return () => window.clearInterval(id);
  }, [isPlaying, stage, trainPoints, lr, lockIntercept, stats]);

  // Coordinate helpers for main 2D plot
  const plotDims = { w: 500, h: 340, padL: 52, padR: 20, padT: 20, padB: 42 };
  const xToPx = (x: number) =>
    plotDims.padL +
    ((x - activeDs.xDomain[0]) / (activeDs.xDomain[1] - activeDs.xDomain[0])) *
      (plotDims.w - plotDims.padL - plotDims.padR);
  const yToPx = (y: number) =>
    plotDims.h -
    plotDims.padB -
    ((y - activeDs.yDomain[0]) / (activeDs.yDomain[1] - activeDs.yDomain[0])) *
      (plotDims.h - plotDims.padT - plotDims.padB);
  const pxToX = (px: number) =>
    activeDs.xDomain[0] +
    ((px - plotDims.padL) / (plotDims.w - plotDims.padL - plotDims.padR)) *
      (activeDs.xDomain[1] - activeDs.xDomain[0]);
  const pxToY = (py: number) =>
    activeDs.yDomain[0] +
    ((plotDims.h - plotDims.padB - py) / (plotDims.h - plotDims.padT - plotDims.padB)) *
      (activeDs.yDomain[1] - activeDs.yDomain[0]);

  const leftHandleX = activeDs.xDomain[0] + (activeDs.xDomain[1] - activeDs.xDomain[0]) * 0.14;
  const rightHandleX = activeDs.xDomain[0] + (activeDs.xDomain[1] - activeDs.xDomain[0]) * 0.86;

  // Draw Left 2D Scatter + Fit Canvas
  useEffect(() => {
    const canvas = plotCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = plotDims.w * dpr;
    canvas.height = plotDims.h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Clear
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, plotDims.w, plotDims.h);

    const { padL, padR, padT, padB, w, h } = plotDims;
    const innerW = w - padL - padR;
    const innerH = h - padT - padB;

    // Subtle grid
    ctx.strokeStyle = '#f1f5f9';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (i / 4) * innerW;
      const gy = padT + (i / 4) * innerH;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, h - padB);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(w - padR, gy);
      ctx.stroke();
    }

    // Axes
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, h - padB);
    ctx.lineTo(w - padR, h - padB);
    ctx.stroke();

    // Axis ticks & labels
    ctx.fillStyle = '#64748b';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'center';
    for (let i = 0; i <= 4; i++) {
      const xv = activeDs.xDomain[0] + (i / 4) * (activeDs.xDomain[1] - activeDs.xDomain[0]);
      ctx.fillText(`${Math.round(xv)}`, padL + (i / 4) * innerW, h - padB + 16);
    }
    ctx.textAlign = 'right';
    for (let i = 0; i <= 4; i++) {
      const yv = activeDs.yDomain[0] + (i / 4) * (activeDs.yDomain[1] - activeDs.yDomain[0]);
      ctx.fillText(`${Math.round(yv)}`, padL - 8, h - padB - (i / 4) * innerH + 4);
    }

    ctx.fillStyle = '#334155';
    ctx.font = '600 11.5px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`${activeDs.xLabel} (${activeDs.xUnit})`, padL + innerW / 2, h - 8);
    ctx.save();
    ctx.translate(14, padT + innerH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`${activeDs.yLabel} (${activeDs.yUnit})`, 0, 0);
    ctx.restore();

    const predictY = (x: number) =>
      stage === '1c' ? polyModel.predict(x) : predictLinear(x, params, stats);

    // Clip inner chart region for curves & error geometry
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, innerW, innerH);
    ctx.clip();

    // Error bars or squared-error boxes for training points
    if (errorViz !== 'none') {
      for (const p of trainPoints) {
        const px = xToPx(p.x);
        const py = yToPx(p.y);
        const predPy = yToPx(predictY(p.x));
        const dy = predPy - py;
        if (errorViz === 'squares') {
          const side = Math.abs(dy);
          ctx.fillStyle = 'rgba(234, 88, 12, 0.12)';
          ctx.strokeStyle = 'rgba(234, 88, 12, 0.45)';
          ctx.lineWidth = 1;
          const topY = Math.min(py, predPy);
          ctx.fillRect(px, topY, side, side);
          ctx.strokeRect(px, topY, side, side);
        } else {
          ctx.strokeStyle = 'rgba(234, 88, 12, 0.55)';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([3, 2]);
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(px, predPy);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
    }

    // Fitted line or curve
    ctx.strokeStyle = '#2563eb';
    ctx.lineWidth = 2.75;
    ctx.beginPath();
    const steps = stage === '1c' ? 140 : 2;
    for (let i = 0; i <= steps; i++) {
      const x = activeDs.xDomain[0] + (i / steps) * (activeDs.xDomain[1] - activeDs.xDomain[0]);
      const px = xToPx(x);
      const py = yToPx(predictY(x));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Center pivot indicator in Stage 1a
    if (stage === '1a') {
      const cx = xToPx(stats.xMean);
      const cy = yToPx(stats.yMean);
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#2563eb';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Draggable handles in Stage 1a & 1b
    if (stage !== '1c') {
      const handles = [
        { x: leftHandleX, y: predictLinear(leftHandleX, params, stats) },
        { x: rightHandleX, y: predictLinear(rightHandleX, params, stats) },
      ];
      for (const hd of handles) {
        const hx = xToPx(hd.x);
        const hy = yToPx(hd.y);
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(hx, hy, 7.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // Training points
    for (const p of trainPoints) {
      ctx.fillStyle = '#1e293b';
      ctx.beginPath();
      ctx.arc(xToPx(p.x), yToPx(p.y), 4.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Held-out test points (in 1c when enabled)
    if (stage === '1c' && showTestPoints) {
      for (const p of testPoints) {
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = '#ea580c';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(xToPx(p.x), yToPx(p.y), 4.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // Hover prediction guide
    if (hoverX !== null && hoverX >= activeDs.xDomain[0] && hoverX <= activeDs.xDomain[1]) {
      const pyVal = predictY(hoverX);
      const hx = xToPx(hoverX);
      const hy = yToPx(pyVal);
      ctx.strokeStyle = 'rgba(37, 99, 235, 0.35)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, h - padB);
      ctx.lineTo(hx, hy);
      ctx.lineTo(padL, hy);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#2563eb';
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      const label = `${hoverX.toFixed(1)} ${activeDs.xUnit} → ${pyVal.toFixed(1)} ${activeDs.yUnit}`;
      ctx.font = '600 11px JetBrains Mono, monospace';
      const tw = ctx.measureText(label).width + 14;
      const bx = Math.min(w - padR - tw - 4, Math.max(padL + 4, hx - tw / 2));
      const by = Math.max(padT + 6, hy - 28);
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, 22, 6);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'left';
      ctx.fillText(label, bx + 7, by + 14.5);
    }

    ctx.restore();
  }, [
    stage,
    params,
    trainPoints,
    testPoints,
    stats,
    errorViz,
    polyModel,
    showTestPoints,
    hoverX,
    activeDs,
  ]);

  // Draw Right Loss Panel (1A: 1D U-shaped curve, 1B: 2D Loss Bowl, 1C: Train vs Test Complexity Curve)
  useEffect(() => {
    const canvas = lossCanvasRef.current;
    if (!canvas) return;
    const w = 440;
    const h = 340;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    const padL = 50;
    const padR = 22;
    const padT = 24;
    const padB = 42;
    const innerW = w - padL - padR;
    const innerH = h - padT - padB;

    if (stage === '1a') {
      const minSlope = -2.0;
      const maxSlope = 2.6;
      const maxLoss = Math.max(4.5, ...lossCurve1D.map((d) => d.loss));

      const sToX = (s: number) => padL + ((s - minSlope) / (maxSlope - minSlope)) * innerW;
      const lToY = (l: number) => h - padB - (Math.min(l, maxLoss) / maxLoss) * innerH;

      // Subtle grid
      ctx.strokeStyle = '#f1f5f9';
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const gy = padT + (i / 4) * innerH;
        ctx.beginPath();
        ctx.moveTo(padL, gy);
        ctx.lineTo(w - padR, gy);
        ctx.stroke();
      }

      // Axes
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, h - padB);
      ctx.lineTo(w - padR, h - padB);
      ctx.stroke();

      // Optimal bottom dashed marker
      const optLoss = computeLinearMSE(trainPoints, { slope: optimalParams.slope, intercept: 0 }, stats);
      const optX = sToX(optimalParams.slope);
      const optY = lToY(optLoss);
      ctx.strokeStyle = '#cbd5e1';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(optX, optY);
      ctx.lineTo(optX, h - padB);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#2563eb';
      ctx.beginPath();
      ctx.arc(optX, optY, 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#64748b';
      ctx.font = '600 10.5px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Lowest error', optX, Math.max(padT + 14, optY - 12));

      // U-shaped Loss Curve
      ctx.strokeStyle = '#2563eb';
      ctx.lineWidth = 2.75;
      ctx.beginPath();
      lossCurve1D.forEach((pt, idx) => {
        const px = sToX(pt.slope);
        const py = lToY(pt.loss);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Trail of recent gradient steps
      if (trail.length > 1) {
        ctx.strokeStyle = 'rgba(234, 88, 12, 0.45)';
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        trail.forEach((t, idx) => {
          const tx = sToX(t.slope);
          const ty = lToY(computeLinearMSE(trainPoints, { slope: t.slope, intercept: 0 }, stats));
          if (idx === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        });
        ctx.stroke();

        for (let i = 0; i < trail.length - 1; i++) {
          const t = trail[i];
          const tx = sToX(t.slope);
          const ty = lToY(computeLinearMSE(trainPoints, { slope: t.slope, intercept: 0 }, stats));
          ctx.fillStyle = 'rgba(234, 88, 12, 0.5)';
          ctx.beginPath();
          ctx.arc(tx, ty, 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Current position + tangent line showing local steepness (gradient)
      const cx = sToX(params.slope);
      const cy = lToY(currentLoss);
      const ds = 0.48;
      const x1 = sToX(params.slope - ds);
      const y1 = lToY(currentLoss - currentGrads.dSlope * ds);
      const x2 = sToX(params.slope + ds);
      const y2 = lToY(currentLoss + currentGrads.dSlope * ds);

      ctx.strokeStyle = '#ea580c';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      // Downhill arrow along curve direction
      const dir = currentGrads.dSlope === 0 ? 0 : -Math.sign(currentGrads.dSlope);
      if (Math.abs(currentGrads.dSlope) > 0.04) {
        const arrowLen = Math.min(48, Math.max(18, Math.abs(currentGrads.dSlope) * 18));
        const ax = cx + dir * arrowLen;
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy - 16);
        ctx.lineTo(ax, cy - 16);
        ctx.stroke();
        ctx.fillStyle = '#0f172a';
        ctx.beginPath();
        ctx.moveTo(ax, cy - 16);
        ctx.lineTo(ax - dir * 6, cy - 20);
        ctx.lineTo(ax - dir * 6, cy - 12);
        ctx.closePath();
        ctx.fill();
      }

      // Current dot
      ctx.fillStyle = '#ea580c';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 7.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Axis labels
      ctx.fillStyle = '#334155';
      ctx.font = '600 11.5px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Slope (Model Parameter)', padL + innerW / 2, h - 8);
      ctx.save();
      ctx.translate(14, padT + innerH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText('Error (Loss)', 0, 0);
      ctx.restore();

      ctx.fillStyle = '#64748b';
      ctx.font = '11px Inter, sans-serif';
      for (const tick of [-1.5, 0, 1, 2]) {
        ctx.fillText(tick.toFixed(1), sToX(tick), h - padB + 16);
      }
      return;
    }

    if (stage === '1b' && lossGrid2D) {
      const { gridSize, slopeMin, slopeMax, interceptMin, interceptMax, values, minLoss } = lossGrid2D;
      const cellW = innerW / gridSize;
      const cellH = innerH / gridSize;

      // Draw smooth blue-shaded loss bowl (darker blue = higher error, crisp pale blue/white = lowest error valley)
      for (let r = 0; r < gridSize; r++) {
        for (let c = 0; c < gridSize; c++) {
          const val = values[r * gridSize + c];
          const t = Math.min(1, Math.log1p((val - minLoss) * 1.4) / Math.log1p(9));
          // Interpolate #eff6ff (valley) -> #93c5fd -> #1e40af (high walls)
          const R = Math.round(244 - t * 205);
          const G = Math.round(249 - t * 185);
          const B = Math.round(255 - t * 75);
          ctx.fillStyle = `rgb(${R},${G},${B})`;
          ctx.fillRect(padL + c * cellW, padT + r * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
      }

      // Subtle contour bands
      const levels = [0.25, 0.6, 1.2, 2.2, 3.8, 6.0];
      ctx.fillStyle = 'rgba(255,255,255,0.28)';
      for (let r = 0; r < gridSize - 1; r++) {
        for (let c = 0; c < gridSize - 1; c++) {
          const v0 = values[r * gridSize + c] - minLoss;
          const vRight = values[r * gridSize + c + 1] - minLoss;
          const vDown = values[(r + 1) * gridSize + c] - minLoss;
          for (const lv of levels) {
            if ((v0 - lv) * (vRight - lv) < 0 || (v0 - lv) * (vDown - lv) < 0) {
              ctx.fillRect(padL + c * cellW, padT + r * cellH, 1.8, 1.8);
              break;
            }
          }
        }
      }

      const sToX = (s: number) => padL + ((s - slopeMin) / (slopeMax - slopeMin)) * innerW;
      const iToY = (b: number) =>
        padT + ((interceptMax - b) / (interceptMax - interceptMin)) * innerH;

      // Minimum crosshair
      const ox = sToX(optimalParams.slope);
      const oy = iToY(optimalParams.intercept);
      ctx.strokeStyle = '#2563eb';
      ctx.lineWidth = 1.75;
      ctx.beginPath();
      ctx.moveTo(ox - 6, oy);
      ctx.lineTo(ox + 6, oy);
      ctx.moveTo(ox, oy - 6);
      ctx.lineTo(ox, oy + 6);
      ctx.stroke();

      // Breadcrumb trail
      if (trail.length > 1) {
        ctx.strokeStyle = '#ea580c';
        ctx.lineWidth = 2;
        ctx.beginPath();
        trail.forEach((pt, idx) => {
          const tx = sToX(pt.slope);
          const ty = iToY(pt.intercept);
          if (idx === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        });
        ctx.stroke();
      }

      // Current dot
      const cx = sToX(params.slope);
      const cy = iToY(params.intercept);
      ctx.fillStyle = '#ea580c';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Frame & labels
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = 1.25;
      ctx.strokeRect(padL, padT, innerW, innerH);

      ctx.fillStyle = '#334155';
      ctx.font = '600 11.5px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Slope', padL + innerW / 2, h - 8);
      ctx.save();
      ctx.translate(14, padT + innerH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText('Intercept Shift', 0, 0);
      ctx.restore();

      ctx.fillStyle = '#64748b';
      ctx.font = '11px Inter, sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText('Lighter = lower error', w - padR, padT - 7);
      return;
    }

    // Stage 1C: Degree vs Train & Test Error chart
    const degrees = [1, 2, 3, 4, 5, 6, 7, 8];
    const stats1c = degrees.map((d) => {
      const m = fitPolynomial(trainPoints, d, activeDs.xDomain[0], activeDs.xDomain[1]);
      return {
        d,
        train: computePolynomialMSE(trainPoints, m, stats.yScale),
        test: computePolynomialMSE(testPoints, m, stats.yScale),
      };
    });
    const maxY = Math.min(
      0.5,
      Math.max(0.18, ...stats1c.map((s) => Math.max(s.train, showTestPoints ? s.test : 0)))
    );

    const dToX = (d: number) => padL + ((d - 1) / 7) * innerW;
    const eToY = (e: number) => h - padB - (Math.min(e, maxY) / maxY) * innerH;

    // Grid & axes
    ctx.strokeStyle = '#f1f5f9';
    for (let i = 0; i <= 4; i++) {
      const gy = padT + (i / 4) * innerH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(w - padR, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, h - padB);
    ctx.lineTo(w - padR, h - padB);
    ctx.stroke();

    // Highlight current degree column
    const curX = dToX(polyDegree);
    ctx.fillStyle = 'rgba(37, 99, 235, 0.08)';
    ctx.fillRect(curX - 14, padT, 28, innerH);

    // Train error line
    ctx.strokeStyle = '#2563eb';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    stats1c.forEach((s, i) => {
      const x = dToX(s.d);
      const y = eToY(s.train);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Test error line
    if (showTestPoints) {
      ctx.strokeStyle = '#ea580c';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      stats1c.forEach((s, i) => {
        const x = dToX(s.d);
        const y = eToY(s.test);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Dots on curves
    for (const s of stats1c) {
      const x = dToX(s.d);
      ctx.fillStyle = '#2563eb';
      ctx.beginPath();
      ctx.arc(x, eToY(s.train), s.d === polyDegree ? 6 : 3.5, 0, Math.PI * 2);
      ctx.fill();

      if (showTestPoints) {
        ctx.fillStyle = '#ea580c';
        ctx.beginPath();
        ctx.arc(x, eToY(s.test), s.d === polyDegree ? 6 : 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.fillStyle = '#64748b';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'center';
    for (const d of degrees) {
      ctx.fillText(`${d}`, dToX(d), h - padB + 16);
    }
    ctx.fillStyle = '#334155';
    ctx.font = '600 11.5px Inter, sans-serif';
    ctx.fillText('Curve Flexibility (Polynomial Degree)', padL + innerW / 2, h - 8);
    ctx.save();
    ctx.translate(14, padT + innerH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Error (Lower is Better)', 0, 0);
    ctx.restore();
  }, [
    stage,
    lossCurve1D,
    lossGrid2D,
    params,
    trail,
    currentLoss,
    currentGrads,
    optimalParams,
    trainPoints,
    testPoints,
    stats,
    polyDegree,
    showTestPoints,
    activeDs,
  ]);

  // Pointer handlers for 2D plot (drag line handles or click to add a point)
  const getCanvasCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = plotDims.w / rect.width;
    const scaleY = plotDims.h / rect.height;
    return {
      px: (e.clientX - rect.left) * scaleX,
      py: (e.clientY - rect.top) * scaleY,
    };
  };

  const handlePlotPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { px, py } = getCanvasCoords(e);
    if (stage === '1c') return;

    const lhPx = xToPx(leftHandleX);
    const lhPy = yToPx(predictLinear(leftHandleX, params, stats));
    const rhPx = xToPx(rightHandleX);
    const rhPy = yToPx(predictLinear(rightHandleX, params, stats));

    if (Math.hypot(px - lhPx, py - lhPy) < 18) {
      setIsPlaying(false);
      dragModeRef.current = 'leftHandle';
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }
    if (Math.hypot(px - rhPx, py - rhPy) < 18) {
      setIsPlaying(false);
      dragModeRef.current = 'rightHandle';
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    // Click inside chart area adds a new point!
    if (
      px > plotDims.padL &&
      px < plotDims.w - plotDims.padR &&
      py > plotDims.padT &&
      py < plotDims.h - plotDims.padB
    ) {
      const nx = Number(pxToX(px).toFixed(2));
      const ny = Number(pxToY(py).toFixed(1));
      setCustomPoints((prev) => [...prev, { x: nx, y: ny, isTest: false }]);
    }
  };

  const handlePlotPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { px, py } = getCanvasCoords(e);
    const dataX = pxToX(px);
    if (
      px > plotDims.padL &&
      px < plotDims.w - plotDims.padR &&
      py > plotDims.padT &&
      py < plotDims.h - plotDims.padB
    ) {
      setHoverX(dataX);
    } else {
      setHoverX(null);
    }

    if (dragModeRef.current === 'none' || stage === '1c') return;

    const targetY = pxToY(py);
    const targetYNorm = (targetY - stats.yMean) / stats.yScale;
    const handleX = dragModeRef.current === 'leftHandle' ? leftHandleX : rightHandleX;
    const handleXNorm = (handleX - stats.xMean) / stats.xScale;

    if (stage === '1a') {
      const nextSlope = Math.max(-2.0, Math.min(2.6, targetYNorm / handleXNorm));
      const next = { slope: nextSlope, intercept: 0 };
      setParams(next);
      setTrail([next]);
      setStepCount(0);
    } else {
      // Keep the opposite handle anchored while dragging this handle
      const otherX = dragModeRef.current === 'leftHandle' ? rightHandleX : leftHandleX;
      const otherY = predictLinear(otherX, params, stats);
      const otherXNorm = (otherX - stats.xMean) / stats.xScale;
      const otherYNorm = (otherY - stats.yMean) / stats.yScale;
      const nextSlope = Math.max(
        -1.6,
        Math.min(2.4, (targetYNorm - otherYNorm) / (handleXNorm - otherXNorm))
      );
      const nextIntercept = Math.max(
        -1.6,
        Math.min(1.6, otherYNorm - nextSlope * otherXNorm)
      );
      const next = { slope: nextSlope, intercept: nextIntercept };
      setParams(next);
      setTrail([next]);
      setStepCount(0);
    }
  };

  const handlePlotPointerUp = () => {
    dragModeRef.current = 'none';
  };

  const fitVerdict =
    polyDegree === 1
      ? 'Underfitting — a straight line misses the natural curve.'
      : polyDegree <= 3
        ? 'Sweet spot — captures the true curve and predicts new test points accurately.'
        : polyDegree <= 5
          ? 'Getting wiggly — starts bending to chase noise in training points.'
          : 'Overfitting — hits almost every training dot, but wildly misses unseen test dots!';

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Curve fitting stages">
          <button
            type="button"
            aria-pressed={stage === '1a'}
            onClick={() => handleStageChange('1a')}
          >
            1A. Slope &amp; Loss Valley
          </button>
          <button
            type="button"
            aria-pressed={stage === '1b'}
            onClick={() => handleStageChange('1b')}
          >
            1B. Two Knobs (2D Bowl)
          </button>
          <button
            type="button"
            aria-pressed={stage === '1c'}
            onClick={() => handleStageChange('1c')}
          >
            1C. Curves &amp; Overfitting
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${tourActive ? 'btn-primary' : 'btn-soft'}`}
            onClick={tourActive ? exitTour : startTour}
          >
            {tourActive ? 'Exit Walkthrough' : '▶ Walk Me Through This'}
          </button>

        {stage !== '1c' ? (
          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">Steps</span>
              <span className="metric-value">{stepCount}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Current Error (Loss)</span>
              <span className="metric-value coral">{currentLoss.toFixed(3)}</span>
            </div>
          </div>
        ) : (
          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">Training Error</span>
              <span className="metric-value blue">{polyTrainMSE.toFixed(3)}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Unseen Test Error</span>
              <span className="metric-value coral">{polyTestMSE.toFixed(3)}</span>
            </div>
          </div>
        )}
        </div>
      </div>

      <div className="workbench-body">
        {tourActive ? (
          <GuidedTourBar
            steps={LEVEL1_TOUR_STEPS}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyLevel1TourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={exitTour}
          />
        ) : (
        <div className="try-banner">
          {stage === '1a' && (
            <span>
              <strong>Try this:</strong> Drag the blue circle handles on the line to shrink the orange
              error bars — watch the orange dot roll along the U-shaped Loss Valley on the right. Then
              click <strong>Reset</strong> and press <strong>Train</strong> (or crank{' '}
              <em>Step Size</em> above 0.9 to see it overshoot and bounce!).
            </span>
          )}
          {stage === '1b' && (
            <span>
              <strong>Try this:</strong> Now both <em>Slope</em> and <em>Intercept</em> are unlocked.
              The U-shaped curve becomes a 2D bowl (lighter blue = lower error). Hit{' '}
              <strong>Step</strong> or <strong>Train</strong> to watch gradient descent roll straight
              to the center crosshair.
            </span>
          )}
          {stage === '1c' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
              <span>
                <strong>{fitVerdict}</strong> Slide <em>Curve Flexibility</em> from 1 to 8 and compare
                how the curve fits the solid black training dots versus the hollow orange test dots.
              </span>
              <span style={{ fontSize: '0.83rem', color: '#334155' }}>
                <strong>What is "unseen test data"?</strong> Think of studying for an exam: if you
                memorize the exact practice questions instead of learning the underlying rule, you'll
                score 100% on practice and fail the real test. Here, we hide the hollow orange dots
                while fitting the curve, then grade the curve on them afterward to check whether it
                learned the real trend or just memorized noise.
              </span>
            </div>
          )}
        </div>
        )}

        <div className="panel-grid-2">
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">{activeDs.title}</h3>
                <div className="canvas-panel-sub">
                  {stage !== '1c'
                    ? 'Drag the blue handles on the line · Click empty space to add points'
                    : activeDs.subtitle}
                </div>
              </div>
              {stage !== '1c' && customPoints.length > heightDs.points.length && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setCustomPoints(heightDs.points)}
                >
                  Reset Points
                </button>
              )}
            </div>
            <canvas
              ref={plotCanvasRef}
              className="interactive-canvas"
              style={{ aspectRatio: `${plotDims.w} / ${plotDims.h}`, cursor: stage === '1c' ? 'crosshair' : 'pointer' }}
              onPointerDown={handlePlotPointerDown}
              onPointerMove={handlePlotPointerMove}
              onPointerUp={handlePlotPointerUp}
              onPointerLeave={() => {
                handlePlotPointerUp();
                setHoverX(null);
              }}
            />
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: '0.5rem',
                marginTop: '0.6rem',
                flexWrap: 'wrap',
              }}
            >
              <div className="legend">
                <span className="legend-item">
                  <span className="swatch" style={{ background: '#1e293b' }} /> Training data
                </span>
                {stage === '1c' && showTestPoints && (
                  <span className="legend-item">
                    <span className="swatch ring" style={{ borderColor: '#ea580c' }} /> Unseen test
                    data
                  </span>
                )}
              </div>
              <div className="segmented" role="group" aria-label="Error display style">
                <button
                  type="button"
                  aria-pressed={errorViz === 'bars'}
                  onClick={() => setErrorViz('bars')}
                >
                  Error Bars
                </button>
                <button
                  type="button"
                  aria-pressed={errorViz === 'squares'}
                  onClick={() => setErrorViz('squares')}
                >
                  Squared Error
                </button>
                <button
                  type="button"
                  aria-pressed={errorViz === 'none'}
                  onClick={() => setErrorViz('none')}
                >
                  Hide
                </button>
              </div>
            </div>
          </div>

          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">
                  {stage === '1a' && 'Loss Valley (Error vs. Slope)'}
                  {stage === '1b' && '2D Loss Bowl (Slope & Intercept)'}
                  {stage === '1c' && 'Training vs. Unseen Test Error'}
                </h3>
                <div className="canvas-panel-sub">
                  {stage === '1a' && 'Orange tangent line shows local steepness (the gradient)'}
                  {stage === '1b' && '1 knob = U-curve · 2 knobs = 2D bowl · neural nets = millions'}
                  {stage === '1c' && 'Notice the U-shaped test error curve as flexibility increases'}
                </div>
              </div>
            </div>
            <canvas
              ref={lossCanvasRef}
              className="interactive-canvas"
              style={{ aspectRatio: '440 / 340' }}
            />
            {stage === '1c' && (
              <div className="legend" style={{ marginTop: '0.6rem' }}>
                <span className="legend-item">
                  <span className="swatch blue" /> Training error (keeps falling)
                </span>
                {showTestPoints && (
                  <span className="legend-item">
                    <span className="swatch coral" /> Unseen test error (rises when overfitting)
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="controls-bar">
          {stage !== '1c' ? (
            <>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => setIsPlaying((p) => !p)}
              >
                {isPlaying ? 'Pause' : 'Train (Auto)'}
              </button>
              <button type="button" className="btn btn-soft" onClick={doStep} disabled={isPlaying}>
                Step 1×
              </button>
              <button type="button" className="btn" onClick={resetLinear}>
                Reset
              </button>

              <RangeSlider
                label="Slope"
                value={params.slope}
                min={stage === '1a' ? -2.0 : -1.6}
                max={stage === '1a' ? 2.6 : 2.4}
                step={0.02}
                displayValue={params.slope.toFixed(2)}
                onChange={(v) => {
                  setIsPlaying(false);
                  const next = { ...params, slope: v };
                  setParams(next);
                  setTrail([next]);
                  setStepCount(0);
                }}
              />

              {stage === '1b' && (
                <RangeSlider
                  label="Intercept Shift"
                  value={params.intercept}
                  min={-1.6}
                  max={1.6}
                  step={0.02}
                  displayValue={params.intercept.toFixed(2)}
                  onChange={(v) => {
                    setIsPlaying(false);
                    const next = { ...params, intercept: v };
                    setParams(next);
                    setTrail([next]);
                    setStepCount(0);
                  }}
                />
              )}

              <RangeSlider
                label="Step Size (Learning Rate)"
                value={lr}
                min={0.03}
                max={1.08}
                step={0.03}
                displayValue={lr > 0.92 ? `${lr.toFixed(2)} (too big!)` : lr.toFixed(2)}
                onChange={setLr}
              />
            </>
          ) : (
            <>
              <RangeSlider
                label="Curve Flexibility (Polynomial Degree)"
                value={polyDegree}
                min={1}
                max={8}
                step={1}
                displayValue={`Degree ${polyDegree}${polyDegree === 1 ? ' (Line)' : polyDegree === 2 ? ' (Parabola)' : ''}`}
                onChange={setPolyDegree}
              />
              <button
                type="button"
                className="btn btn-toggle"
                aria-pressed={showTestPoints}
                onClick={() => setShowTestPoints((v) => !v)}
              >
                {showTestPoints ? 'Showing Unseen Test Data' : 'Show Unseen Test Data'}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
