import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  buildCleanHierarchyNet,
  CLEAN_HIERARCHY_LABELS,
  computeLayer2VisualMap,
  getVisionDataset,
  type VisionTaskId,
} from '../../ml/datasetsVision';
import { MicroMLP, neuronKey } from '../../ml/mlp';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';

const LEVEL3_TOUR_STEPS: TourStep[] = [
  {
    title: 'Layer 1 Detects Basic Strokes',
    body: 'With a Plus (+) on the 8×8 pad, look at Layer 1: only Horizontal (—) and Vertical (|) fire in blue, while both diagonal stroke neurons stay quiet at 0.0 — sending clean signal into Layer 2’s Plus (+) neuron.',
  },
  {
    title: 'Layer 2 Composes Higher Concepts',
    body: 'Now add diagonals to form a Star (✳). All 4 basic strokes fire in Layer 1, activating BOTH Plus (+) and Cross (X) in Layer 2 — and those two thick blue wires converge to predict Star (✳) at 100%!',
  },
  {
    title: 'Mute One Mid-Level Concept',
    body: 'We just muted Layer 2’s Plus (+) neuron while keeping the exact same Star (✳) on the pad. Watch the prediction instantly flip from ✳ (100%) to X (99%) — the network literally loses the "+" concept!',
  },
  {
    title: 'The Twist: Free Training From Random Noise',
    body: 'Now watch this exact same 2-layer network train live from random noise via backpropagation. It still climbs to ~100% accuracy — yet its learned neurons invent blended machine shortcuts instead of neat human strokes!',
  },
];

function WeightHeatmap8x8({
  weights,
  size = 68,
}: {
  weights: number[];
  size?: number;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    canvas.width = 8;
    canvas.height = 8;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let maxAbs = 0.05;
    for (let i = 0; i < 64; i++) {
      const a = Math.abs(weights[i]);
      if (a > maxAbs) maxAbs = a;
    }

    const img = ctx.createImageData(8, 8);
    const d = img.data;
    for (let i = 0; i < 64; i++) {
      const norm = Math.max(-1, Math.min(1, weights[i] / maxAbs));
      let r = 255;
      let g = 255;
      let b = 255;
      if (norm > 0.04) {
        r = Math.round(255 - norm * (255 - 37));
        g = Math.round(255 - norm * (255 - 99));
        b = Math.round(255 - norm * (255 - 235));
      } else if (norm < -0.04) {
        const t = -norm;
        r = Math.round(255 - t * (255 - 234));
        g = Math.round(255 - t * (255 - 88));
        b = Math.round(255 - t * (255 - 12));
      }
      d[i * 4] = r;
      d[i * 4 + 1] = g;
      d[i * 4 + 2] = b;
      d[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [weights]);

  return (
    <canvas
      ref={ref}
      width={8}
      height={8}
      style={{
        width: size,
        height: size,
        borderRadius: 6,
        border: '1px solid #e2e8f0',
        imageRendering: 'pixelated',
        display: 'block',
      }}
    />
  );
}

function SampleThumb8x8({ pixels, size = 38 }: { pixels: number[]; size?: number }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    canvas.width = 8;
    canvas.height = 8;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(8, 8);
    const d = img.data;
    for (let i = 0; i < 64; i++) {
      const ink = Math.max(0, Math.min(1, pixels[i]));
      const v = Math.round(255 - ink * 230);
      d[i * 4] = v;
      d[i * 4 + 1] = v;
      d[i * 4 + 2] = Math.min(255, v + 12);
      d[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels]);

  return (
    <canvas
      ref={ref}
      width={8}
      height={8}
      style={{
        width: size,
        height: size,
        borderRadius: 5,
        border: '1px solid #cbd5e1',
        imageRendering: 'pixelated',
        display: 'block',
      }}
    />
  );
}

function EyeToggleIcon({ isMuted }: { isMuted: boolean }) {
  return isMuted ? (
    <svg
      width="11"
      height="11"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.4"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M17.94 17.94A10.94 10.94 0 0 1 12 20c-7 0-11-8-11-8a21.77 21.77 0 0 1 5.06-6.94" />
      <path d="M1 1l22 22" />
    </svg>
  ) : (
    <svg
      width="11"
      height="11"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  );
}

function buildPretrainedNet(taskId: VisionTaskId, seed: number): MicroMLP {
  const ds = getVisionDataset(taskId);
  const train = ds.samples.filter((s) => !s.isTest);
  const net = new MicroMLP({
    layerSizes: [64, ...ds.hiddenLayers, ds.classLabels.length],
    activation: 'relu',
    outputMode: 'multiclass',
    seed,
  });
  for (let e = 0; e < ds.recommendedEpochs; e++) {
    net.trainEpoch(train, {
      learningRate: ds.learningRate,
      l1Lambda: ds.l1Lambda,
      l2Lambda: ds.l2Lambda,
      optimizer: 'adam',
      batchSize: 32,
    });
  }
  return net;
}

type Level3ViewMode = 'network' | 'cards';

interface NeuronRef {
  layer: number; // 1 for Layer 1, 2 for Layer 2
  idx: number;
}

export function Level3ConceptVision() {
  const [taskId, setTaskId] = useState<VisionTaskId>('hierarchy');
  const [viewMode, setViewMode] = useState<Level3ViewMode>('network');
  /** Only applies to 3A ('hierarchy'): toggle between clean human-readable concepts vs. freely trained from random noise */
  const [hierarchyMode, setHierarchyMode] = useState<'clean' | 'trained'>('clean');

  const dataset = useMemo(() => getVisionDataset(taskId), [taskId]);
  const trainSamples = useMemo(() => dataset.samples.filter((s) => !s.isTest), [dataset]);
  const testSamples = useMemo(() => dataset.samples.filter((s) => s.isTest), [dataset]);

  const seedRef = useRef(101);
  const netRef = useRef<MicroMLP>(buildCleanHierarchyNet());
  const [version, setVersion] = useState(0);

  // Start on Star "✳" (class 4) so Layer 1 + Layer 2 + Output hierarchy lights up immediately!
  const [pixels, setPixels] = useState<number[]>(() => [
    ...getVisionDataset('hierarchy').examplesByClass[4],
  ]);
  const [tool, setTool] = useState<'draw' | 'erase'>('draw');
  const isDrawingRef = useRef(false);
  const padCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [selectedNeuron, setSelectedNeuron] = useState<NeuronRef | null>({ layer: 2, idx: 2 });
  const [hoveredNeuron, setHoveredNeuron] = useState<NeuronRef | null>(null);
  const [hoveredOutput, setHoveredOutput] = useState<number | null>(null);
  const [overlaySelected, setOverlaySelected] = useState(false);
  const [isTrainingLive, setIsTrainingLive] = useState(false);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyLevel3TourStep = (idx: number) => {
    setTourIdx(idx);
    setIsTrainingLive(false);
    setTaskId('hierarchy');
    setViewMode('network');
    setHoveredNeuron(null);
    setHoveredOutput(null);
    const hierDs = getVisionDataset('hierarchy');

    if (idx === 0) {
      setHierarchyMode('clean');
      netRef.current = buildCleanHierarchyNet();
      setPixels([...hierDs.examplesByClass[2]]); // "+"
      setSelectedNeuron({ layer: 1, idx: 0 });
      setVersion((v) => v + 1);
    } else if (idx === 1) {
      setHierarchyMode('clean');
      netRef.current = buildCleanHierarchyNet();
      setPixels([...hierDs.examplesByClass[4]]); // "✳"
      setSelectedNeuron({ layer: 2, idx: 2 });
      setVersion((v) => v + 1);
    } else if (idx === 2) {
      setHierarchyMode('clean');
      const cleanNet = buildCleanHierarchyNet();
      cleanNet.toggleMute(2, 2); // Mute Layer 2 Plus (+)
      netRef.current = cleanNet;
      setPixels([...hierDs.examplesByClass[4]]); // "✳" -> flips to "X"!
      setSelectedNeuron({ layer: 2, idx: 2 });
      setVersion((v) => v + 1);
    } else {
      setHierarchyMode('trained');
      seedRef.current += 7;
      netRef.current = new MicroMLP({
        layerSizes: [64, ...hierDs.hiddenLayers, hierDs.classLabels.length],
        activation: 'relu',
        outputMode: 'multiclass',
        seed: seedRef.current,
      });
      setPixels([...hierDs.examplesByClass[4]]);
      setSelectedNeuron({ layer: 1, idx: 0 });
      setVersion((v) => v + 1);
      setIsTrainingLive(true);
    }
  };

  const startTour = () => {
    setTourActive(true);
    setTourAutoPlay(false);
    applyLevel3TourStep(0);
  };

  const exitTour = () => {
    setTourActive(false);
    setTourAutoPlay(false);
    setIsTrainingLive(false);
  };

  const isCleanHierarchy = taskId === 'hierarchy' && hierarchyMode === 'clean';
  const hasTwoHidden = dataset.hiddenLayers.length === 2;

  const handleSelectTask = (nextId: VisionTaskId) => {
    setIsTrainingLive(false);
    setTaskId(nextId);
    const nextDs = getVisionDataset(nextId);
    if (nextId === 'hierarchy') {
      setHierarchyMode('clean');
      netRef.current = buildCleanHierarchyNet();
      setPixels([...nextDs.examplesByClass[4]]); // ✳ Star
      setSelectedNeuron({ layer: 2, idx: 2 }); // Plus (+)
    } else {
      const seed = nextId === 'digits4' ? 202 : 303;
      seedRef.current = seed;
      netRef.current = buildPretrainedNet(nextId, seed);
      setPixels([...nextDs.examplesByClass[nextId === 'digits4' ? 3 : 8]]); // 8
      setSelectedNeuron({ layer: 1, idx: 0 });
    }
    setHoveredNeuron(null);
    setHoveredOutput(null);
    setOverlaySelected(false);
    setVersion((v) => v + 1);
  };

  const switchHierarchyToClean = () => {
    setIsTrainingLive(false);
    setHierarchyMode('clean');
    netRef.current = buildCleanHierarchyNet();
    setSelectedNeuron({ layer: 2, idx: 2 });
    setVersion((v) => v + 1);
  };

  const resetAndWatchLearn = () => {
    setIsTrainingLive(false);
    if (taskId === 'hierarchy') {
      setHierarchyMode('trained');
    }
    seedRef.current += 7;
    netRef.current = new MicroMLP({
      layerSizes: [64, ...dataset.hiddenLayers, dataset.classLabels.length],
      activation: 'relu',
      outputMode: 'multiclass',
      seed: seedRef.current,
    });
    setVersion((v) => v + 1);
    setIsTrainingLive(true);
  };

  useEffect(() => {
    if (!isTrainingLive) return;
    const id = window.setInterval(() => {
      const net = netRef.current;
      net.trainEpoch(trainSamples, {
        learningRate: dataset.learningRate,
        l1Lambda: dataset.l1Lambda,
        l2Lambda: dataset.l2Lambda,
        optimizer: 'adam',
        batchSize: 32,
      });
      setVersion((v) => v + 1);
      if (net.epoch >= dataset.recommendedEpochs) {
        setIsTrainingLive(false);
      }
    }, 80);
    return () => window.clearInterval(id);
  }, [isTrainingLive, trainSamples, dataset]);

  const net = netRef.current;

  const trace = useMemo(() => net.forward(pixels, true), [net, pixels, version]);
  const probs = trace.probs;

  let topClassIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[topClassIdx]) topClassIdx = i;
  }

  const evalTest = useMemo(() => net.evaluate(testSamples, true), [net, testSamples, version]);

  // Helper to get an 8x8 visual weight map for any neuron in Layer 1 or Layer 2
  const getNeuronVisualMap = useCallback(
    (ref: NeuronRef): number[] => {
      if (ref.layer === 1) return net.weights[0]?.[ref.idx] ?? new Array(64).fill(0);
      return computeLayer2VisualMap(net, ref.idx);
    },
    [net, version]
  );

  const getNeuronDisplayName = (ref: NeuronRef): string => {
    if (isCleanHierarchy) {
      return ref.layer === 1
        ? CLEAN_HIERARCHY_LABELS.layer1[ref.idx] ?? `L1-${ref.idx + 1}`
        : CLEAN_HIERARCHY_LABELS.layer2[ref.idx] ?? `L2-${ref.idx + 1}`;
    }
    if (hasTwoHidden) {
      return ref.layer === 1 ? `L1 · #${ref.idx + 1}` : `L2 · #${ref.idx + 1}`;
    }
    return `Neuron #${ref.idx + 1}`;
  };

  // Top 4 real examples from dataset that most strongly excite the selected neuron
  const topActivatingExamples = useMemo(() => {
    if (!selectedNeuron) return [];
    const scored = dataset.samples.map((s) => {
      const a = net.forward(s.x, false).activations[selectedNeuron.layer]?.[selectedNeuron.idx] ?? 0;
      return { sample: s, act: a };
    });
    scored.sort((a, b) => b.act - a.act);
    return scored.slice(0, 4);
  }, [selectedNeuron, dataset.samples, net, version]);

  // Preview map on the 8x8 pad when hovering any hidden neuron (or pinning selected)
  const overlayRef = hoveredNeuron ?? (overlaySelected ? selectedNeuron : null);

  useEffect(() => {
    const canvas = padCanvasRef.current;
    if (!canvas) return;
    const size = 232;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const cell = size / 8;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, size, size);

    const selWeights = overlayRef ? getNeuronVisualMap(overlayRef) : null;
    let maxW = 0.05;
    if (selWeights) {
      for (const w of selWeights) maxW = Math.max(maxW, Math.abs(w));
    }

    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const idx = r * 8 + c;
        const ink = pixels[idx];
        if (ink > 0.01) {
          const shade = Math.round(255 - ink * 235);
          ctx.fillStyle = `rgb(${shade}, ${shade + 4}, ${Math.min(255, shade + 18)})`;
          ctx.fillRect(c * cell, r * cell, cell, cell);
        }
        if (selWeights) {
          const norm = selWeights[idx] / maxW;
          if (Math.abs(norm) > 0.14) {
            ctx.fillStyle =
              norm > 0
                ? `rgba(37, 99, 235, ${(norm * 0.42).toFixed(2)})`
                : `rgba(234, 88, 12, ${(-norm * 0.42).toFixed(2)})`;
            ctx.fillRect(c * cell, r * cell, cell, cell);
          }
        }
      }
    }

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 8; i++) {
      ctx.beginPath();
      ctx.moveTo(i * cell, 0);
      ctx.lineTo(i * cell, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i * cell);
      ctx.lineTo(size, i * cell);
      ctx.stroke();
    }
  }, [pixels, overlayRef, getNeuronVisualMap]);

  const paintAtEvent = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const fx = ((e.clientX - rect.left) / rect.width) * 8;
      const fy = ((e.clientY - rect.top) / rect.height) * 8;
      const col = Math.floor(fx);
      const row = Math.floor(fy);
      if (col < 0 || col > 7 || row < 0 || row > 7) return;

      const isErasing = tool === 'erase' || e.buttons === 2;
      setPixels((prev) => {
        const next = [...prev];
        if (isErasing) {
          next[row * 8 + col] = 0;
        } else {
          next[row * 8 + col] = 1;
          const subX = fx - col;
          const subY = fy - row;
          if (subX < 0.25 && col > 0) next[row * 8 + col - 1] = Math.max(next[row * 8 + col - 1], 0.35);
          if (subX > 0.75 && col < 7) next[row * 8 + col + 1] = Math.max(next[row * 8 + col + 1], 0.35);
          if (subY < 0.25 && row > 0) next[(row - 1) * 8 + col] = Math.max(next[(row - 1) * 8 + col], 0.35);
          if (subY > 0.75 && row < 7) next[(row + 1) * 8 + col] = Math.max(next[(row + 1) * 8 + col], 0.35);
        }
        return next;
      });
    },
    [tool]
  );

  const loadRandomTestSample = () => {
    const pick = testSamples[Math.floor(Math.random() * testSamples.length)];
    if (pick) setPixels([...pick.x]);
  };

  const mutedCount = net.mutedNeurons.size;

  // Geometry for multi-layer wired Network View SVG (handles both 1-hidden and 2-hidden seamlessly!)
  const numHidden = dataset.hiddenLayers.length;
  const maxHiddenCount = Math.max(...dataset.hiddenLayers);
  const outputCount = dataset.classLabels.length;
  const isDenseDigits = maxHiddenCount > 8;
  const svgW = 700;
  const tileSize = isDenseDigits ? 36 : hasTwoHidden ? 46 : 48;
  const rowGap = isDenseDigits ? 44 : hasTwoHidden ? 82 : 68;
  const svgH = Math.max(380, Math.max(maxHiddenCount, outputCount) * rowGap + 60);

  const xInput = 60;
  const xHiddenCols = hasTwoHidden ? [232, 416] : [296];
  const xOutput = hasTwoHidden ? 574 : 560;

  const yForIndex = (count: number, idx: number) => {
    const topPad = 46;
    const bottomPad = 32;
    if (count === 1) return (topPad + svgH - bottomPad) / 2;
    const usable = svgH - topPad - bottomPad;
    const step = Math.min(rowGap, usable / (count - 1));
    const totalSpan = step * (count - 1);
    const startY = topPad + (usable - totalSpan) / 2;
    return startY + idx * step;
  };

  // Max absolute weight per transition layer for consistent wire thickness
  const maxWeightByTransition = useMemo(() => {
    return net.weights.map((layerW) => {
      let m = 0.5;
      for (const row of layerW) {
        for (const w of row) if (Math.abs(w) > m) m = Math.abs(w);
      }
      return m;
    });
  }, [net, version]);

  const hasHoverFocus = hoveredNeuron !== null || hoveredOutput !== null;

  // For Card View: show final hidden layer's votes
  const lastHiddenLayerNum = numHidden; // 1 or 2
  const lastHiddenSize = dataset.hiddenLayers[numHidden - 1];
  const lastHiddenActs = trace.activations[lastHiddenLayerNum] ?? [];
  const maxLastHiddenAct = Math.max(1.2, ...lastHiddenActs);
  const lastHiddenVotes = useMemo(() => {
    const outW = net.weights[numHidden] ?? [];
    return Array.from({ length: lastHiddenSize }, (_, hIdx) => {
      const pairs = dataset.classLabels.map((lbl, cIdx) => ({
        label: lbl,
        weight: outW[cIdx]?.[hIdx] ?? 0,
      }));
      pairs.sort((a, b) => b.weight - a.weight);
      return {
        pos: pairs.filter((p) => p.weight > 0.45).slice(0, 2),
        neg: pairs.filter((p) => p.weight < -0.45).slice(-1).reverse(),
      };
    });
  }, [net, numHidden, lastHiddenSize, dataset.classLabels, version]);

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Vision concept tasks">
          <button
            type="button"
            aria-pressed={taskId === 'hierarchy'}
            onClick={() => handleSelectTask('hierarchy')}
          >
            3A. Multi-Layer Concepts (—, |, +, X, ✳)
          </button>
          <button
            type="button"
            aria-pressed={taskId === 'digits4'}
            onClick={() => handleSelectTask('digits4')}
          >
            3B. Real Digits (0, 1, 4, 8)
          </button>
          <button
            type="button"
            aria-pressed={taskId === 'digits10'}
            onClick={() => handleSelectTask('digits10')}
          >
            3C. All Digits (0–9)
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${tourActive ? 'btn-primary' : 'btn-soft'}`}
            onClick={tourActive ? exitTour : startTour}
          >
            {tourActive ? 'Exit Walkthrough' : '▶ Walk Me Through This'}
          </button>

          <div className="segmented" role="group" aria-label="Visualization layout">
            <button
              type="button"
              aria-pressed={viewMode === 'network'}
              onClick={() => setViewMode('network')}
            >
              Network View
            </button>
            <button
              type="button"
              aria-pressed={viewMode === 'cards'}
              onClick={() => setViewMode('cards')}
            >
              Card View
            </button>
          </div>

          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">{isCleanHierarchy ? 'Mode' : 'Epoch'}</span>
              <span className="metric-value">
                {isCleanHierarchy ? 'Clean' : `${net.epoch}/${dataset.recommendedEpochs}`}
              </span>
            </div>
            <div className="metric">
              <span className="metric-label">Test Accuracy</span>
              <span className="metric-value blue">{Math.round(evalTest.accuracy * 100)}%</span>
            </div>
          </div>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive && (
          <GuidedTourBar
            steps={LEVEL3_TOUR_STEPS}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyLevel3TourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={exitTour}
          />
        )}

        {/* Special Clean vs. Free-Trained comparison bar for 3A */}
        {!tourActive && taskId === 'hierarchy' && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '0.75rem',
              flexWrap: 'wrap',
              padding: '0.7rem 0.95rem',
              marginBottom: '0.85rem',
              borderRadius: 10,
              background: isCleanHierarchy ? '#eff6ff' : '#fff7ed',
              border: isCleanHierarchy ? '1px solid #bfdbfe' : '1px solid #fed7aa',
            }}
          >
            <div style={{ fontSize: '0.86rem', color: '#0f172a', flex: '1 1 340px' }}>
              {isCleanHierarchy ? (
                <>
                  <strong style={{ color: '#1d4ed8' }}>Viewing Clean Human Concepts (2 Hidden Layers):</strong>{' '}
                  Layer 1 detects 4 basic strokes (<code>—</code>, <code>|</code>, <code>/</code>,{' '}
                  <code>\</code>). Layer 2 combines them into higher-level concepts like{' '}
                  <strong>Plus (+)</strong> and <strong>Cross (X)</strong>. Output combines both into
                  a <strong>Star (✳)</strong>. Try muting <em>Plus (+)</em> on the Star — it flips
                  straight to <code>X</code>!
                </>
              ) : (
                <>
                  <strong style={{ color: '#c2410c' }}>Now Viewing Free Backprop Training:</strong>{' '}
                  This is the <em>exact same</em> 2-layer network trained from random noise. It still
                  reaches ~{Math.round(evalTest.accuracy * 100)}% accuracy —{' '}
                  <strong>yet its neurons don't match neat human labels!</strong> Backpropagation
                  only cares about minimizing error, so it often blends clues into "machine
                  shortcuts" that work mathematically without matching human concepts.
                </>
              )}
            </div>

            <div className="segmented" role="group" aria-label="Compare clean concepts vs free training">
              <button
                type="button"
                aria-pressed={isCleanHierarchy}
                onClick={switchHierarchyToClean}
              >
                Clean Human Concepts
              </button>
              <button
                type="button"
                aria-pressed={!isCleanHierarchy}
                onClick={resetAndWatchLearn}
              >
                Re-train From Random Noise
              </button>
            </div>
          </div>
        )}

        {!tourActive && taskId !== 'hierarchy' && (
          <div className="try-banner">
            {taskId === 'digits4' ? (
              <span>
                <strong>Real handwriting (0, 1, 4, 8):</strong> Trained freely from random noise.
                Some neurons look like recognizable parts (outer loops, center ink), while others
                are statistical shortcuts that spot-check just a few telling pixels. Hover{' '}
                <code>8</code> vs. <code>0</code> on the right to see which neurons they share!
              </span>
            ) : (
              <span>
                <strong>All 10 digits (0–9):</strong> Same network scaled up. Hover any digit on the
                right or any hidden neuron in the middle to trace its learned connections and see
                which real handwritten examples excite it most.
              </span>
            )}
          </div>
        )}

        <div className={`l3-layout ${viewMode === 'network' ? 'network-mode' : ''}`}>
          {/* Column 1: Interactive 8x8 Drawing Pad */}
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">8×8 Input Canvas</h3>
                <div className="canvas-panel-sub">
                  {hoveredNeuron
                    ? `Previewing ${getNeuronDisplayName(hoveredNeuron)}`
                    : 'Draw with mouse or touch'}
                </div>
              </div>
              <div style={{ display: 'flex', gap: '0.3rem' }}>
                <button
                  type="button"
                  className="btn btn-sm btn-toggle"
                  aria-pressed={tool === 'draw'}
                  onClick={() => setTool('draw')}
                >
                  Draw
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-toggle"
                  aria-pressed={tool === 'erase'}
                  onClick={() => setTool('erase')}
                >
                  Erase
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setPixels(new Array(64).fill(0))}
                >
                  Clear
                </button>
              </div>
            </div>

            <canvas
              ref={padCanvasRef}
              className="interactive-canvas"
              style={{
                width: 232,
                height: 232,
                margin: '0 auto',
                border: '1.5px solid #cbd5e1',
                cursor: tool === 'draw' ? 'crosshair' : 'cell',
              }}
              onContextMenu={(e) => e.preventDefault()}
              onPointerDown={(e) => {
                isDrawingRef.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
                paintAtEvent(e);
              }}
              onPointerMove={(e) => {
                if (isDrawingRef.current) paintAtEvent(e);
              }}
              onPointerUp={() => {
                isDrawingRef.current = false;
              }}
            />

            <div style={{ marginTop: '0.7rem' }}>
              <div className="metric-label" style={{ marginBottom: '0.35rem' }}>
                Stamp an Example
              </div>
              <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap' }}>
                {dataset.classLabels.map((lbl, idx) => (
                  <button
                    key={lbl}
                    type="button"
                    className="btn btn-sm"
                    style={{
                      minWidth: 32,
                      padding: '0.2rem 0.45rem',
                      fontFamily: 'JetBrains Mono, monospace',
                    }}
                    onClick={() => setPixels([...dataset.examplesByClass[idx]])}
                  >
                    {lbl}
                  </button>
                ))}
                <button
                  type="button"
                  className="btn btn-sm btn-soft"
                  onClick={loadRandomTestSample}
                >
                  Random Test
                </button>
              </div>
            </div>

            {selectedNeuron && (
              <div
                style={{
                  marginTop: '0.7rem',
                  paddingTop: '0.6rem',
                  borderTop: '1px solid #e2e8f0',
                }}
              >
                <button
                  type="button"
                  className="btn btn-sm btn-toggle"
                  style={{ width: '100%' }}
                  aria-pressed={overlaySelected}
                  onClick={() => setOverlaySelected((v) => !v)}
                >
                  {overlaySelected
                    ? `Overlaying ${getNeuronDisplayName(selectedNeuron)}`
                    : `Pin ${getNeuronDisplayName(selectedNeuron)} on Pad`}
                </button>
              </div>
            )}
          </div>

          {/* MODE A: Wired Multi-Layer Neural Network View */}
          {viewMode === 'network' && (
            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">
                    {hasTwoHidden
                      ? `Inside a 2-Hidden-Layer Network (64 → ${dataset.hiddenLayers[0]} → ${dataset.hiddenLayers[1]} → ${outputCount})`
                      : `Inside the Network (64 Pixels → ${dataset.hiddenLayers[0]} Hidden Neurons → ${outputCount} Outputs)`}
                  </h3>
                  <div className="canvas-panel-sub">
                    Hover any neuron or output to trace its wires · Blue = votes for, Coral = votes
                    against · Click eye icon to mute
                  </div>
                </div>
                {mutedCount > 0 && (
                  <button
                    type="button"
                    className="btn btn-sm btn-coral"
                    onClick={() => {
                      net.mutedNeurons.clear();
                      setVersion((v) => v + 1);
                    }}
                  >
                    Unmute All ({mutedCount})
                  </button>
                )}
              </div>

              <svg
                role="img"
                aria-label="Wired neural network showing inputs flowing through hidden layers to output predictions"
                viewBox={`0 0 ${svgW} ${svgH}`}
                style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
              >
                {/* Column Titles */}
                <text x={xInput} y={16} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#64748b">
                  INPUT (64PX)
                </text>
                {hasTwoHidden ? (
                  <>
                    <text
                      x={xHiddenCols[0]}
                      y={16}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill={isCleanHierarchy ? '#1d4ed8' : '#64748b'}
                    >
                      {isCleanHierarchy ? 'LAYER 1: STROKES' : 'HIDDEN LAYER 1'}
                    </text>
                    <text
                      x={xHiddenCols[1]}
                      y={16}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill={isCleanHierarchy ? '#1d4ed8' : '#64748b'}
                    >
                      {isCleanHierarchy ? 'LAYER 2: SHAPES' : 'HIDDEN LAYER 2'}
                    </text>
                  </>
                ) : (
                  <text
                    x={xHiddenCols[0]}
                    y={16}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="#64748b"
                  >
                    HIDDEN LAYER ({dataset.hiddenLayers[0]})
                  </text>
                )}
                <text
                  x={xOutput + 44}
                  y={16}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="700"
                  fill="#64748b"
                >
                  OUTPUTS
                </text>

                {/* Wires: Input (64px) -> Hidden Layer 1 */}
                {Array.from({ length: dataset.hiddenLayers[0] }, (_, hIdx) => {
                  const yIn = svgH / 2;
                  const yH = yForIndex(dataset.hiddenLayers[0], hIdx);
                  const isMuted = net.mutedNeurons.has(neuronKey(1, hIdx));
                  const l1Acts = trace.activations[1] ?? [];
                  const maxL1 = Math.max(1.2, ...l1Acts);
                  const act = l1Acts[hIdx] ?? 0;
                  const strength = Math.min(1, act / maxL1);
                  const isFocused =
                    !hasHoverFocus ||
                    (hoveredNeuron?.layer === 1 && hoveredNeuron.idx === hIdx);
                  const x1 = xInput + 34;
                  const x2 = xHiddenCols[0] - tileSize / 2 - 4;
                  const cx1 = x1 + (x2 - x1) * 0.45;
                  const cx2 = x1 + (x2 - x1) * 0.55;

                  return (
                    <path
                      key={`in-${hIdx}`}
                      d={`M ${x1} ${yIn} C ${cx1} ${yIn}, ${cx2} ${yH}, ${x2} ${yH}`}
                      fill="none"
                      stroke={isMuted ? '#cbd5e1' : act > 0.05 ? '#2563eb' : '#cbd5e1'}
                      strokeWidth={isMuted ? 1.1 : 1.2 + strength * 3.8}
                      strokeOpacity={isMuted ? 0.3 : isFocused ? 0.22 + strength * 0.7 : 0.1}
                      strokeDasharray={isMuted ? '4 4' : undefined}
                    />
                  );
                })}

                {/* Wires: Hidden Layer 1 -> Hidden Layer 2 (when 2 hidden layers!) */}
                {hasTwoHidden &&
                  Array.from({ length: dataset.hiddenLayers[0] }, (_, h1) => {
                    const y1 = yForIndex(dataset.hiddenLayers[0], h1);
                    const isMuted1 = net.mutedNeurons.has(neuronKey(1, h1));
                    const act1 = trace.activations[1]?.[h1] ?? 0;
                    const isActive1 = !isMuted1 && act1 > 0.05;
                    const maxW = maxWeightByTransition[1] ?? 1;

                    return Array.from({ length: dataset.hiddenLayers[1] }, (_, h2) => {
                      const w = net.weights[1]?.[h2]?.[h1] ?? 0;
                      const normW = Math.abs(w) / maxW;
                      if (normW < 0.06) return null;

                      const isMuted2 = net.mutedNeurons.has(neuronKey(2, h2));
                      const y2 = yForIndex(dataset.hiddenLayers[1], h2);
                      const x1 = xHiddenCols[0] + tileSize / 2 + 4;
                      const x2 = xHiddenCols[1] - tileSize / 2 - 4;
                      const cx1 = x1 + (x2 - x1) * 0.45;
                      const cx2 = x1 + (x2 - x1) * 0.55;

                      const isWireFocused =
                        (hoveredNeuron?.layer === 1 && hoveredNeuron.idx === h1) ||
                        (hoveredNeuron?.layer === 2 && hoveredNeuron.idx === h2);

                      let opacity: number;
                      if (isMuted1 || isMuted2) opacity = 0.08;
                      else if (hasHoverFocus) opacity = isWireFocused ? 0.38 + normW * 0.6 : 0.05;
                      else opacity = isActive1 ? 0.25 + normW * 0.7 : 0.08 + normW * 0.15;

                      const strokeW = isWireFocused
                        ? 1.3 + normW * 3.8
                        : isActive1
                          ? 1.1 + normW * 3.2
                          : 0.9 + normW * 1.4;

                      const midX = (x1 + x2) / 2;
                      const midY = (y1 + y2) / 2;

                      return (
                        <g key={`h12-${h1}-${h2}`}>
                          <path
                            d={`M ${x1} ${y1} C ${cx1} ${y1}, ${cx2} ${y2}, ${x2} ${y2}`}
                            fill="none"
                            stroke={w >= 0 ? '#2563eb' : '#ea580c'}
                            strokeWidth={strokeW}
                            strokeOpacity={opacity}
                            strokeDasharray={isMuted1 || isMuted2 ? '4 4' : undefined}
                          />
                          {isWireFocused && normW >= 0.25 && !isMuted1 && !isMuted2 && (
                            <g transform={`translate(${midX}, ${midY})`}>
                              <rect
                                x={-15}
                                y={-8}
                                width={30}
                                height={16}
                                rx={4}
                                fill="#ffffff"
                                stroke={w >= 0 ? '#bfdbfe' : '#fed7aa'}
                              />
                              <text
                                textAnchor="middle"
                                y={3.5}
                                fontSize="9.5"
                                fontWeight="700"
                                fontFamily="JetBrains Mono, monospace"
                                fill={w >= 0 ? '#1d4ed8' : '#c2410c'}
                              >
                                {w >= 0 ? `+${w.toFixed(1)}` : w.toFixed(1)}
                              </text>
                            </g>
                          )}
                        </g>
                      );
                    });
                  })}

                {/* Wires: Last Hidden Layer -> Output Classes */}
                {Array.from({ length: lastHiddenSize }, (_, hIdx) => {
                  const yH = yForIndex(lastHiddenSize, hIdx);
                  const isMuted = net.mutedNeurons.has(neuronKey(lastHiddenLayerNum, hIdx));
                  const act = trace.activations[lastHiddenLayerNum]?.[hIdx] ?? 0;
                  const isActiveNeuron = !isMuted && act > 0.05;
                  const maxW = maxWeightByTransition[numHidden] ?? 1;
                  const xFrom = xHiddenCols[numHidden - 1] + tileSize / 2 + 4;
                  const xTo = xOutput - 16;

                  return dataset.classLabels.map((_, cIdx) => {
                    const w = net.weights[numHidden]?.[cIdx]?.[hIdx] ?? 0;
                    const normW = Math.abs(w) / maxW;
                    const isWireFocused =
                      (hoveredNeuron?.layer === lastHiddenLayerNum && hoveredNeuron.idx === hIdx) ||
                      hoveredOutput === cIdx;

                    if (isDenseDigits && !isWireFocused && normW < 0.26) return null;
                    if (normW < 0.05) return null;

                    const yO = yForIndex(outputCount, cIdx);
                    const cx1 = xFrom + (xTo - xFrom) * 0.45;
                    const cx2 = xFrom + (xTo - xFrom) * 0.55;

                    let opacity: number;
                    if (isMuted) opacity = 0.08;
                    else if (hasHoverFocus) opacity = isWireFocused ? 0.38 + normW * 0.6 : 0.05;
                    else opacity = isActiveNeuron ? 0.25 + normW * 0.72 : 0.07 + normW * 0.14;

                    const strokeW = isWireFocused
                      ? 1.3 + normW * 4.0
                      : isActiveNeuron
                        ? 1.1 + normW * 3.4
                        : 0.9 + normW * 1.4;

                    const midX = (xFrom + xTo) / 2;
                    const midY = (yH + yO) / 2;

                    return (
                      <g key={`ho-${hIdx}-${cIdx}`}>
                        <path
                          d={`M ${xFrom} ${yH} C ${cx1} ${yH}, ${cx2} ${yO}, ${xTo} ${yO}`}
                          fill="none"
                          stroke={w >= 0 ? '#2563eb' : '#ea580c'}
                          strokeWidth={strokeW}
                          strokeOpacity={opacity}
                          strokeDasharray={isMuted ? '4 4' : undefined}
                        />
                        {isWireFocused && normW >= 0.25 && !isMuted && (
                          <g transform={`translate(${midX}, ${midY})`}>
                            <rect
                              x={-16}
                              y={-8}
                              width={32}
                              height={16}
                              rx={4}
                              fill="#ffffff"
                              stroke={w >= 0 ? '#bfdbfe' : '#fed7aa'}
                            />
                            <text
                              textAnchor="middle"
                              y={3.5}
                              fontSize="9.5"
                              fontWeight="700"
                              fontFamily="JetBrains Mono, monospace"
                              fill={w >= 0 ? '#1d4ed8' : '#c2410c'}
                            >
                              {w >= 0 ? `+${w.toFixed(1)}` : w.toFixed(1)}
                            </text>
                          </g>
                        )}
                      </g>
                    );
                  });
                })}

                {/* Input Layer Mirror Node */}
                <g transform={`translate(${xInput - 31}, ${svgH / 2 - 42})`}>
                  <foreignObject width={64} height={88} style={{ overflow: 'visible' }}>
                    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4 }}>
                      <div
                        style={{
                          padding: 3,
                          borderRadius: 9,
                          border: '2px solid #2563eb',
                          background: '#ffffff',
                          boxShadow: '0 2px 8px rgba(37,99,235,0.12)',
                        }}
                      >
                        <SampleThumb8x8 pixels={pixels} size={52} />
                      </div>
                      <span style={{ fontSize: 10, fontWeight: 600, color: '#475569' }}>
                        64 pixels
                      </span>
                    </div>
                  </foreignObject>
                </g>

                {/* Render Hidden Layer Nodes (Layer 1, and Layer 2 if present) */}
                {dataset.hiddenLayers.map((layerSize, hLayerOffset) => {
                  const layerNum = hLayerOffset + 1;
                  const xCol = xHiddenCols[hLayerOffset];
                  const acts = trace.activations[layerNum] ?? [];

                  return Array.from({ length: layerSize }, (_, idx) => {
                    const yPos = yForIndex(layerSize, idx);
                    const key = neuronKey(layerNum, idx);
                    const isMuted = net.mutedNeurons.has(key);
                    const isSelected =
                      selectedNeuron?.layer === layerNum && selectedNeuron.idx === idx;
                    const isHovered =
                      hoveredNeuron?.layer === layerNum && hoveredNeuron.idx === idx;
                    const act = acts[idx] ?? 0;
                    const ref: NeuronRef = { layer: layerNum, idx };
                    const visualWeights = getNeuronVisualMap(ref);
                    const shortLabel = isCleanHierarchy
                      ? layerNum === 1
                        ? CLEAN_HIERARCHY_LABELS.layer1[idx]
                        : CLEAN_HIERARCHY_LABELS.layer2[idx]
                      : hasTwoHidden
                        ? `${layerNum === 1 ? 'H' : 'C'}${idx + 1}`
                        : '';

                    return (
                      <g
                        key={key}
                        transform={`translate(${xCol - tileSize / 2}, ${yPos - tileSize / 2})`}
                        onMouseEnter={() => setHoveredNeuron(ref)}
                        onMouseLeave={() => setHoveredNeuron(null)}
                        onClick={() => setSelectedNeuron(ref)}
                        style={{ cursor: 'pointer' }}
                      >
                        <foreignObject
                          width={tileSize + 24}
                          height={tileSize + 24}
                          style={{ overflow: 'visible' }}
                        >
                          <div
                            style={{
                              width: tileSize,
                              position: 'relative',
                              opacity: isMuted ? 0.42 : 1,
                              display: 'flex',
                              flexDirection: 'column',
                              alignItems: 'center',
                            }}
                          >
                            <div
                              style={{
                                width: tileSize,
                                height: tileSize,
                                borderRadius: 8,
                                border:
                                  isHovered || isSelected
                                    ? '2.5px solid #2563eb'
                                    : act > 0.2 && !isMuted
                                      ? '2px solid #60a5fa'
                                      : '1.5px solid #cbd5e1',
                                background: '#ffffff',
                                padding: 1,
                                boxShadow:
                                  act > 0.2 && !isMuted
                                    ? '0 2px 8px rgba(37, 99, 235, 0.18)'
                                    : '0 1px 3px rgba(15, 23, 42, 0.06)',
                                overflow: 'hidden',
                              }}
                            >
                              <WeightHeatmap8x8 weights={visualWeights} size={tileSize - 4} />
                            </div>

                            {/* Subtle Eye Mute/Unmute button */}
                            <button
                              type="button"
                              title={
                                isMuted
                                  ? `Unmute ${getNeuronDisplayName(ref)}`
                                  : `Mute ${getNeuronDisplayName(ref)}`
                              }
                              aria-label={
                                isMuted
                                  ? `Unmute ${getNeuronDisplayName(ref)}`
                                  : `Mute ${getNeuronDisplayName(ref)}`
                              }
                              aria-pressed={isMuted}
                              onClick={(ev) => {
                                ev.stopPropagation();
                                net.toggleMute(layerNum, idx);
                                setVersion((v) => v + 1);
                              }}
                              style={{
                                position: 'absolute',
                                top: -7,
                                right: -7,
                                width: 19,
                                height: 19,
                                borderRadius: '50%',
                                border: isMuted ? '1px solid #ea580c' : '1px solid #cbd5e1',
                                background: isMuted ? '#ea580c' : '#ffffff',
                                color: isMuted ? '#ffffff' : '#64748b',
                                cursor: 'pointer',
                                display: 'grid',
                                placeItems: 'center',
                                padding: 0,
                              }}
                            >
                              <EyeToggleIcon isMuted={isMuted} />
                            </button>

                            {/* Live firing badge cleanly offset to the left */}
                            <span
                              style={{
                                position: 'absolute',
                                right: tileSize + 8,
                                top: tileSize / 2,
                                transform: 'translateY(-50%)',
                                padding: '1px 5px',
                                borderRadius: 4,
                                background: 'rgba(255,255,255,0.96)',
                                border: '1px solid #e2e8f0',
                                fontSize: 9.5,
                                fontWeight: 700,
                                fontFamily: 'JetBrains Mono, monospace',
                                color: isMuted ? '#94a3b8' : act > 0.05 ? '#1d4ed8' : '#94a3b8',
                                whiteSpace: 'nowrap',
                              }}
                            >
                              {isMuted ? 'off' : act.toFixed(1)}
                            </span>

                            {/* Optional crisp concept label underneath tile */}
                            {shortLabel && (
                              <span
                                style={{
                                  marginTop: 3,
                                  padding: '0 4px',
                                  borderRadius: 4,
                                  background: 'rgba(255,255,255,0.94)',
                                  fontSize: 9.5,
                                  fontWeight: 600,
                                  color: act > 0.1 && !isMuted ? '#0f172a' : '#64748b',
                                  whiteSpace: 'nowrap',
                                }}
                              >
                                {shortLabel}
                              </span>
                            )}
                          </div>
                        </foreignObject>
                      </g>
                    );
                  });
                })}

                {/* Output Class Nodes */}
                {dataset.classLabels.map((lbl, cIdx) => {
                  const yO = yForIndex(outputCount, cIdx);
                  const p = probs[cIdx] ?? 0;
                  const pct = Math.round(p * 100);
                  const isTop = cIdx === topClassIdx;
                  const isHovered = hoveredOutput === cIdx;

                  return (
                    <g
                      key={`out-${lbl}`}
                      transform={`translate(${xOutput - 14}, ${yO - 16})`}
                      onMouseEnter={() => setHoveredOutput(cIdx)}
                      onMouseLeave={() => setHoveredOutput(null)}
                      style={{ cursor: 'pointer' }}
                    >
                      <foreignObject width={128} height={34} style={{ overflow: 'visible' }}>
                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: 6,
                            padding: '3px 7px',
                            borderRadius: 8,
                            border:
                              isHovered || isTop
                                ? '1.5px solid #2563eb'
                                : '1px solid #e2e8f0',
                            background: isTop ? '#eff6ff' : '#ffffff',
                            boxShadow: isTop ? '0 2px 6px rgba(37,99,235,0.12)' : 'none',
                          }}
                        >
                          <span
                            style={{
                              width: 24,
                              height: 24,
                              borderRadius: 6,
                              display: 'grid',
                              placeItems: 'center',
                              fontWeight: 700,
                              fontSize: 13,
                              fontFamily: 'JetBrains Mono, monospace',
                              background: isTop ? '#2563eb' : '#f1f5f9',
                              color: isTop ? '#ffffff' : '#0f172a',
                              flexShrink: 0,
                            }}
                          >
                            {lbl}
                          </span>
                          <div style={{ flex: 1, minWidth: 32 }}>
                            <div
                              style={{
                                height: 7,
                                background: '#e2e8f0',
                                borderRadius: 999,
                                overflow: 'hidden',
                              }}
                            >
                              <div
                                style={{
                                  width: `${pct}%`,
                                  height: '100%',
                                  background: isTop ? '#2563eb' : '#93c5fd',
                                  borderRadius: 999,
                                  transition: 'width 100ms ease',
                                }}
                              />
                            </div>
                          </div>
                          <span
                            style={{
                              fontSize: 11,
                              fontWeight: isTop ? 700 : 500,
                              fontFamily: 'JetBrains Mono, monospace',
                              color: isTop ? '#1d4ed8' : '#64748b',
                              width: 30,
                              textAlign: 'right',
                            }}
                          >
                            {pct}%
                          </span>
                        </div>
                      </foreignObject>
                    </g>
                  );
                })}
              </svg>

              {/* Selected Neuron Evidence Strip */}
              {selectedNeuron && (
                <div
                  style={{
                    marginTop: '0.7rem',
                    padding: '0.65rem 0.85rem',
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    borderRadius: 10,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '0.75rem',
                    flexWrap: 'wrap',
                  }}
                >
                  <div style={{ fontSize: '0.8rem', color: '#334155', maxWidth: 310 }}>
                    <strong>Selected: {getNeuronDisplayName(selectedNeuron)}</strong>{' '}
                    <span style={{ color: '#64748b' }}>(Layer {selectedNeuron.layer})</span>
                    <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: 2 }}>
                      Dataset examples that excite this neuron the most (click any to load on pad):
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.45rem', alignItems: 'center' }}>
                    {topActivatingExamples.map((item, idx) => (
                      <button
                        key={idx}
                        type="button"
                        aria-label={`Load example labeled ${dataset.classLabels[item.sample.y]}`}
                        onClick={() => setPixels([...item.sample.x])}
                        style={{
                          border: 0,
                          background: 'transparent',
                          padding: 0,
                          cursor: 'pointer',
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          gap: 2,
                        }}
                      >
                        <SampleThumb8x8 pixels={item.sample.x} size={38} />
                        <span
                          style={{
                            fontSize: '0.68rem',
                            fontWeight: 700,
                            fontFamily: 'JetBrains Mono, monospace',
                            color: '#475569',
                          }}
                        >
                          {dataset.classLabels[item.sample.y]}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* MODE B: Card View */}
          {viewMode === 'cards' && (
            <>
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      {hasTwoHidden
                        ? `Final Hidden Layer (${lastHiddenSize} Composed Concepts)`
                        : `Hidden Layer (${lastHiddenSize} Learned Neurons)`}
                    </h3>
                    <div className="canvas-panel-sub">
                      Blue = prefers ink here, Coral = prefers blank space · Switch to Network View
                      to see all layers wired together
                    </div>
                  </div>
                  {mutedCount > 0 && (
                    <button
                      type="button"
                      className="btn btn-sm btn-coral"
                      onClick={() => {
                        net.mutedNeurons.clear();
                        setVersion((v) => v + 1);
                      }}
                    >
                      Unmute All ({mutedCount})
                    </button>
                  )}
                </div>

                <div className="concept-grid">
                  {Array.from({ length: lastHiddenSize }, (_, hIdx) => {
                    const ref: NeuronRef = { layer: lastHiddenLayerNum, idx: hIdx };
                    const key = neuronKey(lastHiddenLayerNum, hIdx);
                    const isMuted = net.mutedNeurons.has(key);
                    const isSelected =
                      selectedNeuron?.layer === lastHiddenLayerNum && selectedNeuron.idx === hIdx;
                    const act = lastHiddenActs[hIdx] ?? 0;
                    const pct = Math.min(100, Math.round((act / maxLastHiddenAct) * 100));
                    const votes = lastHiddenVotes[hIdx];

                    return (
                      <div
                        key={hIdx}
                        className={`concept-card ${isSelected ? 'selected' : ''} ${isMuted ? 'muted' : ''}`}
                        onClick={() => setSelectedNeuron(ref)}
                        onMouseEnter={() => setHoveredNeuron(ref)}
                        onMouseLeave={() => setHoveredNeuron(null)}
                      >
                        <div
                          style={{
                            width: '100%',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            fontSize: '0.72rem',
                            fontWeight: 700,
                            color: '#475569',
                          }}
                        >
                          <span style={{ whiteSpace: 'nowrap' }}>{getNeuronDisplayName(ref)}</span>
                          <button
                            type="button"
                            aria-label={isMuted ? `Unmute ${getNeuronDisplayName(ref)}` : `Mute ${getNeuronDisplayName(ref)}`}
                            aria-pressed={isMuted}
                            onClick={(ev) => {
                              ev.stopPropagation();
                              net.toggleMute(lastHiddenLayerNum, hIdx);
                              setVersion((v) => v + 1);
                            }}
                            style={{
                              border: '1px solid #cbd5e1',
                              background: isMuted ? '#ea580c' : '#ffffff',
                              color: isMuted ? '#ffffff' : '#64748b',
                              borderRadius: 5,
                              fontSize: '0.66rem',
                              fontWeight: 600,
                              padding: '1px 5px',
                              cursor: 'pointer',
                            }}
                          >
                            {isMuted ? 'Muted' : 'Mute'}
                          </button>
                        </div>

                        <WeightHeatmap8x8 weights={getNeuronVisualMap(ref)} size={66} />

                        <div style={{ width: '100%' }}>
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              fontSize: '0.68rem',
                              color: '#64748b',
                              marginBottom: 2,
                            }}
                          >
                            <span>Firing</span>
                            <span
                              style={{
                                fontFamily: 'JetBrains Mono, monospace',
                                color: act > 0.05 ? '#2563eb' : '#94a3b8',
                              }}
                            >
                              {act.toFixed(1)}
                            </span>
                          </div>
                          <div className="activation-track">
                            <div className="activation-fill" style={{ width: `${pct}%` }} />
                          </div>
                        </div>

                        <div
                          style={{
                            display: 'flex',
                            gap: 3,
                            flexWrap: 'wrap',
                            justifyContent: 'center',
                            minHeight: 18,
                          }}
                        >
                          {votes.pos.map((v) => (
                            <span
                              key={`+${v.label}`}
                              style={{
                                fontSize: '0.66rem',
                                fontWeight: 700,
                                fontFamily: 'JetBrains Mono, monospace',
                                background: '#eff6ff',
                                color: '#1d4ed8',
                                border: '1px solid #bfdbfe',
                                borderRadius: 4,
                                padding: '0 4px',
                              }}
                            >
                              +{v.label}
                            </span>
                          ))}
                          {votes.neg.map((v) => (
                            <span
                              key={`-${v.label}`}
                              style={{
                                fontSize: '0.66rem',
                                fontWeight: 700,
                                fontFamily: 'JetBrains Mono, monospace',
                                background: '#fff7ed',
                                color: '#c2410c',
                                border: '1px solid #fed7aa',
                                borderRadius: 4,
                                padding: '0 4px',
                              }}
                            >
                              −{v.label}
                            </span>
                          ))}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">Prediction</h3>
                    <div className="canvas-panel-sub">Combines hidden neuron votes</div>
                  </div>
                </div>

                <div
                  style={{
                    textAlign: 'center',
                    padding: '0.7rem 0.5rem',
                    marginBottom: '0.75rem',
                    borderRadius: 10,
                    background: '#eff6ff',
                    border: '1px solid #bfdbfe',
                  }}
                >
                  <div
                    style={{
                      fontSize: '0.72rem',
                      fontWeight: 600,
                      color: '#1d4ed8',
                      textTransform: 'uppercase',
                      letterSpacing: '0.05em',
                    }}
                  >
                    Top Guess
                  </div>
                  <div
                    style={{
                      fontSize: '2.1rem',
                      fontWeight: 700,
                      fontFamily: 'JetBrains Mono, monospace',
                      color: '#0f172a',
                      lineHeight: 1.15,
                    }}
                  >
                    {dataset.classLabels[topClassIdx]}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: '#2563eb', fontWeight: 600 }}>
                    {Math.round((probs[topClassIdx] ?? 0) * 100)}% confident
                  </div>
                </div>

                <div className="prob-list">
                  {dataset.classLabels.map((lbl, idx) => {
                    const p = probs[idx] ?? 0;
                    const isTop = idx === topClassIdx;
                    return (
                      <div key={lbl} className="prob-row">
                        <span className={`prob-label ${isTop ? 'top' : ''}`}>{lbl}</span>
                        <div className="prob-bar-track">
                          <div
                            className={`prob-bar-fill ${isTop ? 'top' : ''}`}
                            style={{ width: `${Math.round(p * 100)}%` }}
                          />
                        </div>
                        <span className="prob-pct">{Math.round(p * 100)}%</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>

        {/* Bottom Controls Bar */}
        <div className="controls-bar">
          <button type="button" className="btn btn-primary" onClick={resetAndWatchLearn}>
            {isTrainingLive
              ? 'Restart Training From Noise'
              : taskId === 'hierarchy' && isCleanHierarchy
                ? 'Re-train Same Network From Random Noise'
                : 'Reset & Watch It Learn From Noise'}
          </button>
          {taskId === 'hierarchy' && !isCleanHierarchy && (
            <button type="button" className="btn btn-soft" onClick={switchHierarchyToClean}>
              Restore Clean Human Concepts
            </button>
          )}
          <button
            type="button"
            className="btn btn-soft"
            disabled={!isTrainingLive}
            onClick={() => setIsTrainingLive(false)}
          >
            Pause Training
          </button>
          <button
            type="button"
            className="btn"
            disabled={isTrainingLive || isCleanHierarchy || net.epoch >= dataset.recommendedEpochs}
            onClick={() => setIsTrainingLive(true)}
          >
            Resume Training
          </button>
          <span style={{ fontSize: '0.8rem', color: '#64748b', marginLeft: 'auto' }}>
            {isTrainingLive
              ? 'Training live in your browser — watch random weights organize…'
              : isCleanHierarchy
                ? '100% real neural net math — click "Re-train From Random Noise" to compare!'
                : 'Trained live with ReLU + weight decay so unused pixels stay white.'}
          </span>
        </div>
      </div>
    </div>
  );
}
