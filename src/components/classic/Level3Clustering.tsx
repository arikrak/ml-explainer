import { useEffect, useMemo, useRef, useState } from 'react';
import {
  assignClusters,
  computeInertia,
  getClusterDataset,
  initRandomCentroids,
  recomputeCentroids,
  type Centroid,
  type ClusterDatasetId,
  type ClusterPoint,
} from '../../ml/classicML';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { LossSparkline } from '../shared/LossSparkline';
import { RangeSlider } from '../shared/RangeSlider';

const CLUSTER_COLORS = [
  { main: '#2563eb', soft: 'rgba(37, 99, 235, 0.10)' },
  { main: '#ea580c', soft: 'rgba(234, 88, 12, 0.10)' },
  { main: '#059669', soft: 'rgba(5, 150, 105, 0.10)' },
  { main: '#7c3aed', soft: 'rgba(124, 58, 237, 0.10)' },
  { main: '#d97706', soft: 'rgba(217, 119, 6, 0.10)' },
  { main: '#db2777', soft: 'rgba(219, 39, 119, 0.10)' },
];

const KMEANS_TOUR_STEPS: TourStep[] = [
  {
    title: 'Unlabeled Data + Random Starting Centers',
    body: 'Nobody gave us labels! We dropped K = 3 random cluster centers (the big colored rings) onto unlabeled shopper data. Right now the groups are messy and total spread (Inertia) is high.',
  },
  {
    title: 'The Two-Beat K-Means Dance',
    body: 'Watch K-Means alternate two dead-simple steps: (1) Assign every dot to its nearest center, then (2) Move each center to the middle of its assigned dots. Within a few steps, 3 clean customer segments lock in!',
  },
  {
    title: 'Choosing the Number of Groups (K)',
    body: 'K-Means doesn’t know how many groups exist — you have to pick K. Here we set K = 2 on 4 distinct clusters, forcing unrelated groups to merge. Try sliding K to 4!',
  },
  {
    title: 'Where Distance Clustering Hits Its Limit',
    body: 'On Concentric Rings, humans immediately see an inner circle and outer ring — but K-Means can only partition space with straight midlines, slicing both rings in half!',
  },
];

export function Level3Clustering() {
  const [datasetId, setDatasetId] = useState<ClusterDatasetId>('customers');
  const baseDs = useMemo(() => getClusterDataset(datasetId), [datasetId]);
  const [points, setPoints] = useState<ClusterPoint[]>(() => getClusterDataset('customers').points);
  const [k, setK] = useState(3);
  const [seed, setSeed] = useState(19);
  const [centroids, setCentroids] = useState<Centroid[]>(() => initRandomCentroids(3, 19));
  const [phase, setPhase] = useState<'assign' | 'recenter'>('assign');
  const [hasAssigned, setHasAssigned] = useState(false);
  const [stepCount, setStepCount] = useState(0);
  const [converged, setConverged] = useState(false);
  const [inertiaHistory, setInertiaHistory] = useState<number[]>([]);
  const [isPlaying, setIsPlaying] = useState(false);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingCentroidRef = useRef<number | null>(null);

  const assignments = useMemo(
    () => (hasAssigned ? assignClusters(points, centroids) : points.map(() => -1)),
    [points, centroids, hasAssigned]
  );

  const currentInertia = useMemo(
    () => (hasAssigned ? computeInertia(points, assignments, centroids) : computeInertia(points, assignClusters(points, centroids), centroids)),
    [points, assignments, centroids, hasAssigned]
  );

  const resetClusterRun = (nextDsId: ClusterDatasetId, nextK: number, nextSeed: number) => {
    setIsPlaying(false);
    const ds = getClusterDataset(nextDsId);
    setDatasetId(nextDsId);
    setPoints(ds.points);
    setK(nextK);
    setSeed(nextSeed);
    const initC = initRandomCentroids(nextK, nextSeed);
    setCentroids(initC);
    setHasAssigned(false);
    setPhase('assign');
    setStepCount(0);
    setConverged(false);
    setInertiaHistory([]);
  };

  const doOneBeat = () => {
    if (!hasAssigned || phase === 'assign') {
      const nextA = assignClusters(points, centroids);
      setHasAssigned(true);
      setPhase('recenter');
      setInertiaHistory((h) => [...h.slice(-30), computeInertia(points, nextA, centroids)]);
      return;
    }
    const curA = assignClusters(points, centroids);
    const { next, maxMove } = recomputeCentroids(points, curA, centroids);
    setCentroids(next);
    setPhase('assign');
    setStepCount((s) => s + 1);
    const nextIn = computeInertia(points, assignClusters(points, next), next);
    setInertiaHistory((h) => [...h.slice(-30), nextIn]);
    if (maxMove < 0.002) {
      setConverged(true);
      setIsPlaying(false);
    }
  };

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      doOneBeat();
    }, 360);
    return () => window.clearInterval(id);
  });

  // Draw K-Means Canvas (Voronoi background + dots + draggable centroids)
  const size = 380;
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, size, size);

    // Draw Voronoi territories once assigned
    if (hasAssigned) {
      const res = 76;
      const cell = size / res;
      for (let py = 0; py < res; py++) {
        const y = 1 - (py + 0.5) / res;
        for (let px = 0; px < res; px++) {
          const x = (px + 0.5) / res;
          let best = 0;
          let bestD = Infinity;
          for (let c = 0; c < centroids.length; c++) {
            const d = (x - centroids[c].x) ** 2 + (y - centroids[c].y) ** 2;
            if (d < bestD) {
              bestD = d;
              best = c;
            }
          }
          ctx.fillStyle = CLUSTER_COLORS[best % CLUSTER_COLORS.length].soft;
          ctx.fillRect(px * cell, py * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
    }

    // Subtle grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const g = (i / 4) * size;
      ctx.beginPath();
      ctx.moveTo(g, 0);
      ctx.lineTo(g, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, g);
      ctx.lineTo(size, g);
      ctx.stroke();
    }

    // Connector lines from dots to assigned centroids (subtle)
    if (hasAssigned) {
      ctx.lineWidth = 1;
      points.forEach((p, idx) => {
        const c = centroids[assignments[idx]];
        if (!c) return;
        const col = CLUSTER_COLORS[assignments[idx] % CLUSTER_COLORS.length].main;
        ctx.strokeStyle = `${col}26`;
        ctx.beginPath();
        ctx.moveTo(p.x * size, (1 - p.y) * size);
        ctx.lineTo(c.x * size, (1 - c.y) * size);
        ctx.stroke();
      });
    }

    // Dots
    points.forEach((p, idx) => {
      const a = assignments[idx];
      ctx.beginPath();
      ctx.arc(p.x * size, (1 - p.y) * size, 4.4, 0, Math.PI * 2);
      ctx.fillStyle = a >= 0 ? CLUSTER_COLORS[a % CLUSTER_COLORS.length].main : '#475569';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.3;
      ctx.stroke();
    });

    // Centroids (draggable!)
    centroids.forEach((c, idx) => {
      const cx = c.x * size;
      const cy = (1 - c.y) * size;
      const col = CLUSTER_COLORS[idx % CLUSTER_COLORS.length].main;

      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = col;
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.arc(cx, cy, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.font = '700 10px JetBrains Mono, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${idx + 1}`, cx, cy + 3.5);
    });

    // Axis labels
    ctx.font = '600 11px Inter, sans-serif';
    ctx.fillStyle = '#334155';
    ctx.textAlign = 'right';
    ctx.fillText(`${baseDs.xLabel} →`, size - 10, size - 10);
    ctx.textAlign = 'left';
    ctx.fillText(`↑ ${baseDs.yLabel}`, 10, 18);
  }, [points, centroids, assignments, hasAssigned, baseDs]);

  const toNormCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0.03, Math.min(0.97, 1 - (e.clientY - rect.top) / rect.height)),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { x, y } = toNormCoords(e);
    for (let i = 0; i < centroids.length; i++) {
      if (Math.hypot(centroids[i].x - x, centroids[i].y - y) < 0.055) {
        setIsPlaying(false);
        setConverged(false);
        draggingCentroidRef.current = i;
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
    }
    // Otherwise click adds an unlabeled dot!
    setPoints((prev) => [...prev, { x, y }]);
    setConverged(false);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const idx = draggingCentroidRef.current;
    if (idx === null) return;
    const { x, y } = toNormCoords(e);
    setCentroids((prev) => prev.map((c, i) => (i === idx ? { x, y } : c)));
    setHasAssigned(true);
    setPhase('recenter');
  };

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    if (idx === 0) {
      resetClusterRun('customers', 3, 19);
    } else if (idx === 1) {
      resetClusterRun('customers', 3, 19);
      setIsPlaying(true);
    } else if (idx === 2) {
      resetClusterRun('fourGroups', 2, 23);
      setIsPlaying(true);
    } else {
      resetClusterRun('rings', 2, 31);
      setIsPlaying(true);
    }
  };

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Clustering datasets">
          <button
            type="button"
            aria-pressed={datasetId === 'customers'}
            onClick={() => resetClusterRun('customers', 3, 19)}
          >
            Customer Segments
          </button>
          <button
            type="button"
            aria-pressed={datasetId === 'fourGroups'}
            onClick={() => resetClusterRun('fourGroups', 4, 23)}
          >
            Four Clusters
          </button>
          <button
            type="button"
            aria-pressed={datasetId === 'rings'}
            onClick={() => resetClusterRun('rings', 2, 31)}
          >
            Concentric Rings (Limit)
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
              <span className="metric-label">Iterations</span>
              <span className="metric-value">{stepCount}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Spread (Inertia)</span>
              <span className="metric-value blue">{currentInertia.toFixed(2)}</span>
            </div>
          </div>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive ? (
          <GuidedTourBar
            steps={KMEANS_TOUR_STEPS}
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
            <span>
              <strong>Try this ({baseDs.title}):</strong> {baseDs.subtitle} Click{' '}
              <strong>Next Beat</strong> to alternate <em>Assign Dots</em> → <em>Re-center</em>,
              drag any numbered ring to test a different starting guess, or click empty space to
              drop new unlabeled dots!
            </span>
          </div>
        )}

        <div className="panel-grid-2">
          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">Unlabeled 2D Data &amp; Cluster Centers</h3>
                <div className="canvas-panel-sub">
                  Drag numbered centers · Click empty space to add dots
                </div>
              </div>
              {converged && (
                <span
                  style={{
                    fontSize: '0.74rem',
                    fontWeight: 700,
                    padding: '2px 8px',
                    borderRadius: 999,
                    background: '#ecfdf5',
                    color: '#047857',
                    border: '1px solid #a7f3d0',
                  }}
                >
                  ✓ Converged
                </span>
              )}
            </div>

            <canvas
              ref={canvasRef}
              className="interactive-canvas"
              style={{
                width: '100%',
                maxWidth: 380,
                aspectRatio: '1 / 1',
                margin: '0 auto',
                border: '1px solid #e2e8f0',
                cursor: 'pointer',
              }}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={() => {
                draggingCentroidRef.current = null;
              }}
            />
          </div>

          <div className="canvas-panel">
            <div className="canvas-panel-head">
              <div>
                <h3 className="canvas-panel-title">How K-Means Finds Groups Without Labels</h3>
                <div className="canvas-panel-sub">
                  Next beat:{' '}
                  <strong>
                    {!hasAssigned || phase === 'assign'
                      ? '1. Assign each dot to its nearest center'
                      : '2. Slide each center to the middle of its dots'}
                  </strong>
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem', marginBottom: '0.9rem' }}>
              <div
                style={{
                  padding: '0.6rem 0.75rem',
                  borderRadius: 9,
                  border:
                    !hasAssigned || phase === 'assign' ? '1.5px solid #2563eb' : '1px solid #e2e8f0',
                  background: !hasAssigned || phase === 'assign' ? '#eff6ff' : '#ffffff',
                  fontSize: '0.83rem',
                }}
              >
                <strong style={{ color: '#1d4ed8' }}>Beat 1 · Assign Dots:</strong> Every dot looks
                at the {k} numbered centers and joins whichever one is closest.
              </div>
              <div
                style={{
                  padding: '0.6rem 0.75rem',
                  borderRadius: 9,
                  border:
                    hasAssigned && phase === 'recenter' ? '1.5px solid #2563eb' : '1px solid #e2e8f0',
                  background: hasAssigned && phase === 'recenter' ? '#eff6ff' : '#ffffff',
                  fontSize: '0.83rem',
                }}
              >
                <strong style={{ color: '#1d4ed8' }}>Beat 2 · Re-center:</strong> Each center moves
                to the exact average position of the dots assigned to it.
              </div>
            </div>

            <RangeSlider
              label="Number of Groups (K)"
              value={k}
              min={2}
              max={6}
              step={1}
              displayValue={`K = ${k} groups`}
              onChange={(nextK) => resetClusterRun(datasetId, nextK, seed)}
            />

            <div style={{ marginTop: '0.8rem' }}>
              <div className="metric-label" style={{ marginBottom: 4 }}>
                Cluster Spread (Inertia — Lower = Tighter Groups)
              </div>
              <LossSparkline trainHistory={inertiaHistory} width={220} height={52} />
            </div>

            <div className="controls-bar" style={{ marginTop: '0.85rem', paddingTop: '0.85rem' }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  setConverged(false);
                  setIsPlaying((p) => !p);
                }}
              >
                {isPlaying ? 'Pause' : 'Run K-Means (Auto)'}
              </button>
              <button
                type="button"
                className="btn btn-soft"
                disabled={isPlaying}
                onClick={doOneBeat}
              >
                {!hasAssigned || phase === 'assign' ? 'Step: Assign Dots' : 'Step: Re-center'}
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => resetClusterRun(datasetId, k, seed + 7)}
              >
                New Random Centers
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
