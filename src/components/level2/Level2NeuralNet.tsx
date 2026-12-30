import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  generateClassificationTask,
  type ClassificationTaskId,
} from '../../ml/datasets2d';
import { MicroMLP, neuronKey, type HiddenActivation } from '../../ml/mlp';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { LossSparkline } from '../shared/LossSparkline';
import { RangeSlider } from '../shared/RangeSlider';

type FeatureKey = 'x1' | 'x2' | 'x1sq' | 'x2sq' | 'x1x2';

const EXTRA_FEATURES: { key: FeatureKey; label: string; desc: string }[] = [
  { key: 'x1sq', label: 'X₁²', desc: 'Squared horizontal coordinate' },
  { key: 'x2sq', label: 'X₂²', desc: 'Squared vertical coordinate' },
  { key: 'x1x2', label: 'X₁·X₂', desc: 'Product of both coordinates' },
];

function buildFeatureVector(x: number, y: number, activeFeatures: FeatureKey[]): number[] {
  return activeFeatures.map((k) => {
    if (k === 'x1') return x;
    if (k === 'x2') return y;
    if (k === 'x1sq') return x * x * 2 - 1;
    if (k === 'x2sq') return y * y * 2 - 1;
    return x * y * 1.6;
  });
}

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

function NeuronHeatmapCanvas({
  net,
  layerIdx,
  neuronIdx,
  activeFeatures,
  version,
  size = 44,
}: {
  net: MicroMLP;
  layerIdx: number;
  neuronIdx: number;
  activeFeatures: FeatureKey[];
  version: number;
  size?: number;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const res = 22;
    canvas.width = res;
    canvas.height = res;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(res, res);
    const data = img.data;

    for (let py = 0; py < res; py++) {
      const y = 1 - (py / (res - 1)) * 2;
      for (let px = 0; px < res; px++) {
        const x = (px / (res - 1)) * 2 - 1;
        const feats = buildFeatureVector(x, y, activeFeatures);
        let val: number;
        if (layerIdx === 0) {
          val = feats[neuronIdx] ?? 0;
        } else {
          const tr = net.forward(feats, true);
          const raw = tr.activations[layerIdx]?.[neuronIdx] ?? 0;
          if (layerIdx === net.layerSizes.length - 1) {
            val = raw * 2 - 1;
          } else if (net.activation === 'relu') {
            val = Math.tanh(raw * 1.1);
          } else {
            val = Math.tanh(raw);
          }
        }
        const [r, g, b] = valueToRGB(val);
        const idx = (py * res + px) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [net, layerIdx, neuronIdx, activeFeatures, version]);

  return (
    <canvas
      ref={ref}
      width={22}
      height={22}
      style={{
        width: size,
        height: size,
        borderRadius: 6,
        display: 'block',
      }}
    />
  );
}

const NEURAL_STEP1_TOUR: TourStep[] = [
  {
    title: 'The Linear Trap (Why Activation Matters)',
    body: 'We trained 4 hidden neurons with Linear activation on the Plant Survival ring. Stacking linear layers still collapses into a single straight boundary (~55% accuracy).',
  },
  {
    title: 'Approach A — Deep Learning (Add ReLU Non-Linearity)',
    body: 'Keeping ONLY raw (Sunlight, Water) inputs and flipping Activation to ReLU lets the 4 hidden neurons bend and combine into a closed blue ring — hitting 100% accuracy automatically!',
  },
  {
    title: 'Proof: Mute One Hidden Neuron',
    body: 'We just muted one of the strongest hidden neurons (coral slashed eye). Look at the Decision Boundary on the right — one side immediately opens up, showing each neuron owns one piece of the shape.',
  },
  {
    title: 'Approach B — Feature Engineering (Zero Hidden Layers!)',
    body: 'Just like Classic ML, if a human hand-crafts X₁² and X₂² inputs, you can solve the ring with ZERO hidden layers! Deep Learning shines when you can’t guess the right formula upfront (try the Spiral!).',
  },
];

interface SelectedEdge {
  layer: number;
  outIdx: number;
  inIdx: number;
}

export function Level2NeuralNet() {
  const [taskId, setTaskId] = useState<ClassificationTaskId>('loan');
  const [noise, setNoise] = useState(0.08);
  const task = useMemo(() => generateClassificationTask(taskId, noise, 77), [taskId, noise]);

  const [extraFeatures, setExtraFeatures] = useState<FeatureKey[]>([]);
  const activeFeatures: FeatureKey[] = useMemo(
    () => ['x1', 'x2', ...extraFeatures],
    [extraFeatures]
  );

  const [hiddenLayers, setHiddenLayers] = useState<number[]>([]);
  const [activation, setActivation] = useState<HiddenActivation>('linear');
  const [lr, setLr] = useState(0.06);
  const [isPlaying, setIsPlaying] = useState(false);
  const [showTestData, setShowTestData] = useState(true);

  const seedRef = useRef(17);
  const netRef = useRef<MicroMLP>(
    new MicroMLP({
      layerSizes: [2, 1],
      activation: 'linear',
      outputMode: 'binary',
      seed: 17,
    })
  );

  const [version, setVersion] = useState(0);
  const [trainHistory, setTrainHistory] = useState<number[]>([]);
  const [testHistory, setTestHistory] = useState<number[]>([]);
  const [hoveredNeuron, setHoveredNeuron] = useState<string | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<SelectedEdge | null>(null);

  // Guided Tour state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const boundaryCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const trainSamples = useMemo(
    () =>
      task.points
        .filter((p) => !p.isTest)
        .map((p) => ({ x: buildFeatureVector(p.x, p.y, activeFeatures), y: p.label })),
    [task, activeFeatures]
  );
  const testSamples = useMemo(
    () =>
      task.points
        .filter((p) => p.isTest)
        .map((p) => ({ x: buildFeatureVector(p.x, p.y, activeFeatures), y: p.label })),
    [task, activeFeatures]
  );

  const rebuildNetwork = useCallback(
    (inCount: number, layers: number[], act: HiddenActivation, newSeed?: number) => {
      setIsPlaying(false);
      setSelectedEdge(null);
      if (newSeed !== undefined) seedRef.current = newSeed;
      netRef.current = new MicroMLP({
        layerSizes: [inCount, ...layers, 1],
        activation: act,
        outputMode: 'binary',
        seed: seedRef.current,
      });
      setTrainHistory([]);
      setTestHistory([]);
      setVersion((v) => v + 1);
    },
    []
  );

  const handleSelectTask = (nextId: ClassificationTaskId) => {
    setTaskId(nextId);
    setExtraFeatures([]);
    if (nextId === 'loan') {
      setHiddenLayers([]);
      setActivation('linear');
      setLr(0.08);
      rebuildNetwork(2, [], 'linear', 17);
    } else if (nextId === 'plant') {
      setHiddenLayers([4]);
      setActivation('linear');
      setLr(0.05);
      rebuildNetwork(2, [4], 'linear', 23);
    } else if (nextId === 'xor') {
      setHiddenLayers([4]);
      setActivation('tanh');
      setLr(0.05);
      rebuildNetwork(2, [4], 'tanh', 31);
    } else {
      setHiddenLayers([6, 6]);
      setActivation('tanh');
      setLr(0.04);
      rebuildNetwork(2, [6, 6], 'tanh', 41);
    }
  };

  const toggleExtraFeature = (key: FeatureKey) => {
    const nextExtra = extraFeatures.includes(key)
      ? extraFeatures.filter((k) => k !== key)
      : [...extraFeatures, key];
    setExtraFeatures(nextExtra);
    rebuildNetwork(2 + nextExtra.length, hiddenLayers, activation);
  };

  const runEpochs = useCallback(
    (count: number) => {
      const net = netRef.current;
      let trLoss = 0;
      for (let i = 0; i < count; i++) {
        trLoss = net.trainEpoch(trainSamples, {
          learningRate: lr,
          optimizer: 'adam',
          batchSize: 28,
        }).loss;
      }
      const teLoss = net.evaluate(testSamples, true).loss;
      setTrainHistory((h) => [...h.slice(-119), trLoss]);
      setTestHistory((h) => [...h.slice(-119), teLoss]);
      setVersion((v) => v + 1);
    },
    [trainSamples, testSamples, lr]
  );

  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    let last = 0;
    const tick = (now: number) => {
      if (now - last >= 55) {
        last = now;
        runEpochs(2);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, runEpochs]);

  const evalTrain = useMemo(
    () => netRef.current.evaluate(trainSamples, true),
    [trainSamples, version]
  );
  const evalTest = useMemo(
    () => netRef.current.evaluate(testSamples, true),
    [testSamples, version]
  );

  // Draw Output Decision Boundary Canvas
  useEffect(() => {
    const canvas = boundaryCanvasRef.current;
    if (!canvas) return;
    const size = 340;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const grid = 68;
    const off = document.createElement('canvas');
    off.width = grid;
    off.height = grid;
    const octx = off.getContext('2d');
    if (octx) {
      const img = octx.createImageData(grid, grid);
      const d = img.data;
      const net = netRef.current;
      for (let py = 0; py < grid; py++) {
        const y = 1 - (py / (grid - 1)) * 2;
        for (let px = 0; px < grid; px++) {
          const x = (px / (grid - 1)) * 2 - 1;
          const prob = net.forward(buildFeatureVector(x, y, activeFeatures), true).probs[0];
          const [r, g, b] = valueToRGB(prob * 2 - 1);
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

    ctx.strokeStyle = 'rgba(15, 23, 42, 0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(size / 2, 0);
    ctx.lineTo(size / 2, size);
    ctx.moveTo(0, size / 2);
    ctx.lineTo(size, size / 2);
    ctx.stroke();

    task.points.forEach((p) => {
      if (p.isTest && !showTestData) return;
      const px = ((p.x + 1) / 2) * size;
      const py = ((1 - p.y) / 2) * size;
      ctx.beginPath();
      ctx.arc(px, py, p.isTest ? 4.4 : 4.2, 0, Math.PI * 2);
      if (p.isTest) {
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = p.label === 1 ? '#1d4ed8' : '#c2410c';
        ctx.lineWidth = 2.2;
        ctx.stroke();
      } else {
        ctx.fillStyle = p.label === 1 ? '#2563eb' : '#ea580c';
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    });

    ctx.font = '600 11px Inter, sans-serif';
    const xl = `${task.xLabel} →`;
    const xw = ctx.measureText(xl).width + 12;
    ctx.fillStyle = 'rgba(255,255,255,0.86)';
    ctx.beginPath();
    ctx.roundRect(size - xw - 6, size - 23, xw, 18, 5);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.textAlign = 'right';
    ctx.fillText(xl, size - 12, size - 10);

    const yl = `↑ ${task.yLabel}`;
    const yw = ctx.measureText(yl).width + 12;
    ctx.fillStyle = 'rgba(255,255,255,0.86)';
    ctx.beginPath();
    ctx.roundRect(6, 6, yw, 18, 5);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.textAlign = 'left';
    ctx.fillText(yl, 12, 19);
  }, [task, activeFeatures, version, showTestData]);

  // Guided Tour steps
  const applyTourStep = useCallback((idx: number) => {
    setTourIdx(idx);
    setIsPlaying(false);
    setSelectedEdge(null);
    const plantTask = generateClassificationTask('plant', 0.08, 77);
    setTaskId('plant');
    setNoise(0.08);
    setLr(0.05);

    if (idx === 0) {
      const feats: FeatureKey[] = ['x1', 'x2'];
      setExtraFeatures([]);
      setHiddenLayers([4]);
      setActivation('linear');
      const m = new MicroMLP({ layerSizes: [2, 4, 1], activation: 'linear', outputMode: 'binary', seed: 23 });
      const trData = plantTask.points.filter((p) => !p.isTest).map((p) => ({ x: buildFeatureVector(p.x, p.y, feats), y: p.label }));
      const teData = plantTask.points.filter((p) => p.isTest).map((p) => ({ x: buildFeatureVector(p.x, p.y, feats), y: p.label }));
      const trH: number[] = [];
      const teH: number[] = [];
      for (let e = 0; e < 35; e++) {
        trH.push(m.trainEpoch(trData, { learningRate: 0.05, optimizer: 'adam', batchSize: 28 }).loss);
        teH.push(m.evaluate(teData, true).loss);
      }
      netRef.current = m;
      setTrainHistory(trH);
      setTestHistory(teH);
      setVersion((v) => v + 1);
    } else if (idx === 1) {
      const feats: FeatureKey[] = ['x1', 'x2'];
      setExtraFeatures([]);
      setHiddenLayers([4]);
      setActivation('relu');
      const m = new MicroMLP({ layerSizes: [2, 4, 1], activation: 'relu', outputMode: 'binary', seed: 23 });
      const trData = plantTask.points.filter((p) => !p.isTest).map((p) => ({ x: buildFeatureVector(p.x, p.y, feats), y: p.label }));
      const teData = plantTask.points.filter((p) => p.isTest).map((p) => ({ x: buildFeatureVector(p.x, p.y, feats), y: p.label }));
      const trH: number[] = [];
      const teH: number[] = [];
      for (let e = 0; e < 120; e++) {
        trH.push(m.trainEpoch(trData, { learningRate: 0.05, optimizer: 'adam', batchSize: 28 }).loss);
        if (e % 2 === 0) teH.push(m.evaluate(teData, true).loss);
      }
      netRef.current = m;
      setTrainHistory(trH.slice(-60));
      setTestHistory(teH.slice(-60));
      setVersion((v) => v + 1);
    } else if (idx === 2) {
      const feats: FeatureKey[] = ['x1', 'x2'];
      setExtraFeatures([]);
      setHiddenLayers([4]);
      setActivation('relu');
      const m = new MicroMLP({ layerSizes: [2, 4, 1], activation: 'relu', outputMode: 'binary', seed: 23 });
      const trData = plantTask.points.filter((p) => !p.isTest).map((p) => ({ x: buildFeatureVector(p.x, p.y, feats), y: p.label }));
      for (let e = 0; e < 120; e++) {
        m.trainEpoch(trData, { learningRate: 0.05, optimizer: 'adam', batchSize: 28 });
      }
      const outW = m.weights[1][0];
      let bestH = 0;
      for (let i = 1; i < outW.length; i++) {
        if (Math.abs(outW[i]) > Math.abs(outW[bestH])) bestH = i;
      }
      m.toggleMute(1, bestH);
      netRef.current = m;
      setVersion((v) => v + 1);
    } else {
      // Approach B: Feature engineering X1^2 + X2^2 solves the Ring with ZERO hidden layers!
      const extra: FeatureKey[] = ['x1sq', 'x2sq'];
      const feats: FeatureKey[] = ['x1', 'x2', ...extra];
      setExtraFeatures(extra);
      setHiddenLayers([]);
      setActivation('linear');
      const m = new MicroMLP({ layerSizes: [4, 1], activation: 'linear', outputMode: 'binary', seed: 19 });
      const trData = plantTask.points.filter((p) => !p.isTest).map((p) => ({ x: buildFeatureVector(p.x, p.y, feats), y: p.label }));
      const teData = plantTask.points.filter((p) => p.isTest).map((p) => ({ x: buildFeatureVector(p.x, p.y, feats), y: p.label }));
      const trH: number[] = [];
      const teH: number[] = [];
      for (let e = 0; e < 80; e++) {
        trH.push(m.trainEpoch(trData, { learningRate: 0.08, optimizer: 'adam', batchSize: 28 }).loss);
        teH.push(m.evaluate(teData, true).loss);
      }
      netRef.current = m;
      setTrainHistory(trH.slice(-60));
      setTestHistory(teH.slice(-60));
      setVersion((v) => v + 1);
    }
  }, []);

  const net = netRef.current;
  const numLayers = net.layerSizes.length;
  const svgW = 520;
  const maxNodes = Math.max(...net.layerSizes);
  const svgH = Math.max(300, maxNodes * 74 + 44);
  const colX = (l: number) => {
    if (numLayers === 2) return l === 0 ? 115 : 405;
    const padX = 76;
    return padX + (l / (numLayers - 1)) * (svgW - padX * 2);
  };
  const nodeY = (layerSize: number, idx: number) => {
    const span = Math.min(svgH - 76, (layerSize - 1) * 74);
    const start = (svgH - span) / 2;
    return layerSize === 1 ? svgH / 2 : start + (idx / (layerSize - 1)) * span;
  };

  const featureLabel = (k: FeatureKey) => {
    if (k === 'x1') return task.xLabel.slice(0, 8);
    if (k === 'x2') return task.yLabel.slice(0, 8);
    if (k === 'x1sq') return 'X₁²';
    if (k === 'x2sq') return 'X₂²';
    return 'X₁·X₂';
  };

  const isStuckLinearOnPlant =
    taskId === 'plant' && activation === 'linear' && hiddenLayers.length > 0 && extraFeatures.length === 0;

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Classification tasks">
          {(['loan', 'plant', 'xor', 'spiral'] as ClassificationTaskId[]).map((id) => {
            const labels: Record<ClassificationTaskId, string> = {
              loan: '1. Straight Line (Loan)',
              plant: '2. Ring (Plant Survival)',
              xor: '3. Corners (XOR)',
              spiral: '4. Spiral (Deep)',
            };
            return (
              <button
                key={id}
                type="button"
                aria-pressed={taskId === id}
                onClick={() => handleSelectTask(id)}
              >
                {labels[id]}
              </button>
            );
          })}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.9rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${tourActive ? 'btn-primary' : 'btn-soft'}`}
            onClick={() => {
              if (tourActive) {
                setTourActive(false);
                setTourAutoPlay(false);
                setIsPlaying(false);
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
              <span className="metric-value">{net.epoch}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Train</span>
              <span className="metric-value blue">{Math.round(evalTrain.accuracy * 100)}%</span>
            </div>
            <div className="metric">
              <span className="metric-label">Test</span>
              <span className="metric-value coral">{Math.round(evalTest.accuracy * 100)}%</span>
            </div>
          </div>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive ? (
          <GuidedTourBar
            steps={NEURAL_STEP1_TOUR}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyTourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={() => {
              setTourActive(false);
              setTourAutoPlay(false);
              setIsPlaying(false);
            }}
          />
        ) : (
          <div className="try-banner">
            {taskId === 'loan' && (
              <span>
                <strong>Try this ({task.title}):</strong> Click either connection line to drag its
                weight manually until Blue and Coral dots separate — or press <strong>Train</strong>{' '}
                to watch the network learn the weights itself.
              </span>
            )}
            {isStuckLinearOnPlant && (
              <span>
                <strong>Hit the Linear Trap:</strong> Press <strong>Train</strong> with{' '}
                <em>Linear</em> activation first — even with 4 hidden neurons, it stays stuck on a
                straight line! Then either switch Activation to <strong>ReLU</strong> (deep
                learning) OR turn on engineered features <strong>X₁² + X₂²</strong> below!
              </span>
            )}
            {taskId === 'plant' && !isStuckLinearOnPlant && (
              <span>
                <strong>Watch concepts combine:</strong> Each hidden neuron's mini-square shows
                where it outputs positive (blue) vs. negative/off (orange). Click the{' '}
                <strong>eye icon</strong> on any hidden neuron to mute it and watch its piece of the
                boundary disappear.
              </span>
            )}
            {taskId === 'xor' && (
              <span>
                <strong>Try two ways to solve XOR:</strong> Train with 1 hidden layer + Tanh — OR
                remove the hidden layer and check <strong>X₁·X₂</strong> below to solve it with pure
                feature engineering!
              </span>
            )}
            {taskId === 'spiral' && (
              <span>
                <strong>Deep composition ({task.title}):</strong> Try solving the spiral with 2
                hidden layers (deep learning) vs. adding engineered features (`X₁²`, `X₂²`, `X₁·X₂`)
                to help the network learn faster!
              </span>
            )}
          </div>
        )}

        {/* Feature Engineering vs. Depth Strip */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '0.75rem',
            flexWrap: 'wrap',
            padding: '0.55rem 0.85rem',
            marginBottom: '0.9rem',
            borderRadius: 10,
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
            <span className="metric-label">Extra Hand-Crafted Inputs (Feature Engineering):</span>
            {EXTRA_FEATURES.map((f) => {
              const on = extraFeatures.includes(f.key);
              return (
                <button
                  key={f.key}
                  type="button"
                  title={f.desc}
                  className={`btn btn-sm ${on ? 'btn-primary' : ''}`}
                  aria-pressed={on}
                  onClick={() => toggleExtraFeature(f.key)}
                >
                  {on ? `✓ ${f.label}` : `+ ${f.label}`}
                </button>
              );
            })}
          </div>
          <span style={{ fontSize: '0.76rem', color: '#64748b' }}>
            Compare: hand-crafted inputs vs. adding hidden layers + ReLU
          </span>
        </div>

        <div className="l2-layout">
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">Inside the Neural Network</h3>
                <div className="canvas-panel-sub">
                  Each mini-square maps that neuron's output (blue = high, orange = low). Click any
                  line to edit weight · Click eye icon to mute.
                </div>
              </div>
              <div style={{ display: 'flex', gap: '0.35rem', alignItems: 'center', flexShrink: 0 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={hiddenLayers.length === 0}
                  onClick={() => {
                    const next = hiddenLayers.slice(0, -1);
                    setHiddenLayers(next);
                    rebuildNetwork(activeFeatures.length, next, activation);
                  }}
                >
                  − Layer
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={hiddenLayers.length >= 2}
                  onClick={() => {
                    const next = [...hiddenLayers, 4];
                    setHiddenLayers(next);
                    const nextAct = activation === 'linear' && taskId !== 'loan' ? 'relu' : activation;
                    setActivation(nextAct);
                    rebuildNetwork(activeFeatures.length, next, nextAct);
                  }}
                >
                  + Layer
                </button>
              </div>
            </div>

            <div
              style={{
                display: 'flex',
                justifyContent: 'space-around',
                alignItems: 'center',
                fontSize: '0.76rem',
                fontWeight: 600,
                color: '#64748b',
                marginBottom: '0.25rem',
              }}
            >
              <span>Inputs ({activeFeatures.length})</span>
              {hiddenLayers.map((sz, hIdx) => (
                <span key={hIdx} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                  Hidden {hiddenLayers.length > 1 ? hIdx + 1 : ''} ({sz})
                  <button
                    type="button"
                    aria-label={`Remove neuron from hidden layer ${hIdx + 1}`}
                    className="btn btn-sm"
                    style={{ padding: '0 6px', minBlockSize: 22 }}
                    disabled={sz <= 2}
                    onClick={() => {
                      const next = hiddenLayers.map((s, i) => (i === hIdx ? Math.max(2, s - 1) : s));
                      setHiddenLayers(next);
                      rebuildNetwork(activeFeatures.length, next, activation);
                    }}
                  >
                    −
                  </button>
                  <button
                    type="button"
                    aria-label={`Add neuron to hidden layer ${hIdx + 1}`}
                    className="btn btn-sm"
                    style={{ padding: '0 6px', minBlockSize: 22 }}
                    disabled={sz >= 6}
                    onClick={() => {
                      const next = hiddenLayers.map((s, i) => (i === hIdx ? Math.min(6, s + 1) : s));
                      setHiddenLayers(next);
                      rebuildNetwork(activeFeatures.length, next, activation);
                    }}
                  >
                    +
                  </button>
                </span>
              ))}
              <span>Output</span>
            </div>

            <svg
              role="img"
              aria-label="Interactive neural network diagram"
              viewBox={`0 0 ${svgW} ${svgH}`}
              style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
            >
              {net.weights.map((layerW, l) =>
                layerW.map((row, o) =>
                  row.map((w, i) => {
                    const x1 = colX(l) + 25;
                    const y1 = nodeY(net.layerSizes[l], i);
                    const x2 = colX(l + 1) - 25;
                    const y2 = nodeY(net.layerSizes[l + 1], o);
                    const srcKey = neuronKey(l, i);
                    const dstKey = neuronKey(l + 1, o);
                    const isMuted = net.mutedNeurons.has(srcKey) || net.mutedNeurons.has(dstKey);
                    const isHovered =
                      hoveredNeuron === null || hoveredNeuron === srcKey || hoveredNeuron === dstKey;
                    const isSelected =
                      selectedEdge &&
                      selectedEdge.layer === l &&
                      selectedEdge.outIdx === o &&
                      selectedEdge.inIdx === i;

                    return (
                      <g
                        key={`${l}-${o}-${i}`}
                        style={{ cursor: 'pointer' }}
                        onClick={() => setSelectedEdge({ layer: l, outIdx: o, inIdx: i })}
                      >
                        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="transparent" strokeWidth={14} />
                        <line
                          x1={x1}
                          y1={y1}
                          x2={x2}
                          y2={y2}
                          stroke={w >= 0 ? '#2563eb' : '#ea580c'}
                          strokeWidth={
                            (isSelected ? 2 : 0) + Math.max(1.1, Math.min(6, Math.abs(w) * 1.9 + 0.7))
                          }
                          strokeOpacity={isMuted ? 0.14 : isHovered ? 0.85 : 0.18}
                          strokeDasharray={isMuted ? '4 4' : undefined}
                        />
                      </g>
                    );
                  })
                )
              )}

              {net.layerSizes.map((size, l) =>
                Array.from({ length: size }, (_, i) => {
                  const cx = colX(l);
                  const cy = nodeY(size, i);
                  const key = neuronKey(l, i);
                  const isHidden = l > 0 && l < numLayers - 1;
                  const isMuted = net.mutedNeurons.has(key);

                  return (
                    <g
                      key={key}
                      transform={`translate(${cx - 25}, ${cy - 25})`}
                      onMouseEnter={() => setHoveredNeuron(key)}
                      onMouseLeave={() => setHoveredNeuron(null)}
                    >
                      <foreignObject width={58} height={66} style={{ overflow: 'visible' }}>
                        <div
                          style={{
                            width: 50,
                            display: 'flex',
                            flexDirection: 'column',
                            alignItems: 'center',
                            position: 'relative',
                            opacity: isMuted ? 0.42 : 1,
                          }}
                        >
                          <div
                            style={{
                              width: 50,
                              height: 50,
                              borderRadius: 8,
                              border:
                                hoveredNeuron === key
                                  ? '2.5px solid #2563eb'
                                  : isMuted
                                    ? '2px dashed #94a3b8'
                                    : '2px solid #cbd5e1',
                              background: '#ffffff',
                              padding: 1,
                              boxShadow: '0 2px 6px rgba(15,23,42,0.08)',
                              overflow: 'hidden',
                            }}
                          >
                            <NeuronHeatmapCanvas
                              net={net}
                              layerIdx={l}
                              neuronIdx={i}
                              activeFeatures={activeFeatures}
                              version={version}
                              size={44}
                            />
                          </div>

                          {isHidden && (
                            <button
                              type="button"
                              title={isMuted ? `Unmute H${i + 1}` : `Mute H${i + 1}`}
                              aria-label={isMuted ? `Unmute hidden neuron ${i + 1}` : `Mute hidden neuron ${i + 1}`}
                              aria-pressed={isMuted}
                              onClick={(ev) => {
                                ev.stopPropagation();
                                net.toggleMute(l, i);
                                setVersion((v) => v + 1);
                              }}
                              style={{
                                position: 'absolute',
                                top: -7,
                                right: -7,
                                width: 21,
                                height: 21,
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
                              {isMuted ? (
                                <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
                                  <path d="M17.94 17.94A10.94 10.94 0 0 1 12 20c-7 0-11-8-11-8a21.77 21.77 0 0 1 5.06-6.94" />
                                  <path d="M1 1l22 22" />
                                </svg>
                              ) : (
                                <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" aria-hidden="true">
                                  <path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z" />
                                  <circle cx="12" cy="12" r="3" />
                                </svg>
                              )}
                            </button>
                          )}

                          <span
                            style={{
                              marginTop: 3,
                              padding: '0 4px',
                              borderRadius: 4,
                              background: 'rgba(255,255,255,0.94)',
                              fontSize: 10,
                              fontWeight: 600,
                              fontFamily: 'JetBrains Mono, monospace',
                              color: '#475569',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {l === 0
                              ? featureLabel(activeFeatures[i] ?? 'x1')
                              : isHidden
                                ? `H${i + 1}`
                                : 'Prob'}
                          </span>
                        </div>
                      </foreignObject>
                    </g>
                  );
                })
              )}
            </svg>

            {selectedEdge && (
              <div
                style={{
                  marginTop: '0.65rem',
                  padding: '0.65rem 0.85rem',
                  background: '#f8fafc',
                  border: '1px solid #bfdbfe',
                  borderRadius: 10,
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.85rem',
                  flexWrap: 'wrap',
                }}
              >
                <RangeSlider
                  label={`Selected Connection Weight (Layer ${selectedEdge.layer + 1})`}
                  value={net.weights[selectedEdge.layer][selectedEdge.outIdx][selectedEdge.inIdx]}
                  min={-3.5}
                  max={3.5}
                  step={0.05}
                  displayValue={net.weights[selectedEdge.layer][selectedEdge.outIdx][
                    selectedEdge.inIdx
                  ].toFixed(2)}
                  onChange={(val) => {
                    setIsPlaying(false);
                    net.setWeight(selectedEdge.layer, selectedEdge.outIdx, selectedEdge.inIdx, val);
                    setVersion((v) => v + 1);
                  }}
                />
                <button type="button" className="btn btn-sm" onClick={() => setSelectedEdge(null)}>
                  Done
                </button>
              </div>
            )}
          </div>

          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">Decision Boundary ({task.title})</h3>
                <div className="canvas-panel-sub">
                  Background shading = network prediction across every point on the grid
                </div>
              </div>
            </div>

            <canvas
              ref={boundaryCanvasRef}
              className="interactive-canvas"
              style={{
                aspectRatio: '1 / 1',
                maxWidth: 340,
                margin: '0 auto',
                border: '1px solid #e2e8f0',
              }}
            />

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem',
                marginTop: '0.6rem',
                fontSize: '0.74rem',
                color: '#64748b',
              }}
            >
              <span style={{ color: '#c2410c', fontWeight: 600 }}>{task.class0Label}</span>
              <div
                aria-hidden="true"
                style={{
                  flex: 1,
                  height: 8,
                  borderRadius: 999,
                  border: '1px solid #e2e8f0',
                  background: 'linear-gradient(to right, #ea580c, #ffffff 50%, #2563eb)',
                }}
              />
              <span style={{ color: '#1d4ed8', fontWeight: 600 }}>{task.class1Label}</span>
            </div>

            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: '0.5rem',
                marginTop: '0.5rem',
                flexWrap: 'wrap',
              }}
            >
              <div className="legend">
                <span className="legend-item">
                  <span className="swatch blue" /> {task.class1Label}
                </span>
                <span className="legend-item">
                  <span className="swatch coral" /> {task.class0Label}
                </span>
                {showTestData && (
                  <span className="legend-item">
                    <span className="swatch ring" /> Test
                  </span>
                )}
              </div>
              <button
                type="button"
                className="btn btn-sm btn-toggle"
                aria-pressed={showTestData}
                onClick={() => setShowTestData((v) => !v)}
              >
                Test Dots
              </button>
            </div>

            <div
              style={{
                marginTop: '0.75rem',
                display: 'flex',
                alignItems: 'center',
                gap: '0.75rem',
                flexWrap: 'wrap',
              }}
            >
              <LossSparkline trainHistory={trainHistory} testHistory={testHistory} width={210} height={50} />
              <div style={{ fontSize: '0.76rem', color: '#64748b', lineHeight: 1.5 }}>
                <div>
                  <strong style={{ color: '#2563eb' }}>Train Loss:</strong> {evalTrain.loss.toFixed(3)}
                </div>
                <div>
                  <strong style={{ color: '#ea580c' }}>Test Loss:</strong> {evalTest.loss.toFixed(3)}
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="controls-bar">
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setIsPlaying((p) => !p)}
          >
            {isPlaying ? 'Pause' : 'Train'}
          </button>
          <button
            type="button"
            className="btn btn-soft"
            disabled={isPlaying}
            onClick={() => runEpochs(1)}
          >
            Step 1 Epoch
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => rebuildNetwork(activeFeatures.length, hiddenLayers, activation, seedRef.current + 1)}
          >
            Reset Weights
          </button>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
            <span className="metric-label">Activation Function</span>
            <div className="segmented" role="group" aria-label="Hidden activation function">
              {(['linear', 'relu', 'tanh'] as HiddenActivation[]).map((fn) => (
                <button
                  key={fn}
                  type="button"
                  aria-pressed={activation === fn}
                  onClick={() => {
                    setActivation(fn);
                    netRef.current.activation = fn;
                    setVersion((v) => v + 1);
                  }}
                >
                  {fn === 'linear' ? 'Linear' : fn === 'relu' ? 'ReLU' : 'Tanh'}
                </button>
              ))}
            </div>
          </div>

          <RangeSlider
            label="Learning Rate"
            value={lr}
            min={0.01}
            max={0.15}
            step={0.01}
            displayValue={lr.toFixed(2)}
            onChange={setLr}
          />
          <RangeSlider
            label="Data Noise"
            value={noise}
            min={0}
            max={0.25}
            step={0.01}
            displayValue={`${Math.round(noise * 100)}%`}
            onChange={setNoise}
          />
        </div>
      </div>
    </div>
  );
}
