import { gaussianRandom, mulberry32 } from './datasets2d';

// ============================================================================
// TAB 1, LEVEL 2: Logistic Regression (1D & 2D) + Feature Engineering
// ============================================================================

export interface Point1DClass {
  x: number; // e.g., Suspicious Link Score 0..10
  y: 0 | 1; // 0 = Not Spam, 1 = Spam
  isOutlier?: boolean;
}

export function getSpam1DDataset(includeOutlier = false): Point1DClass[] {
  const base: Point1DClass[] = [
    { x: 0.6, y: 0 },
    { x: 1.1, y: 0 },
    { x: 1.5, y: 0 },
    { x: 2.0, y: 0 },
    { x: 2.4, y: 0 },
    { x: 2.9, y: 0 },
    { x: 3.3, y: 0 },
    { x: 3.8, y: 0 },
    { x: 4.3, y: 0 },
    { x: 4.6, y: 1 },
    { x: 5.1, y: 0 },
    { x: 5.4, y: 1 },
    { x: 5.9, y: 1 },
    { x: 6.3, y: 1 },
    { x: 6.8, y: 1 },
    { x: 7.4, y: 1 },
    { x: 7.9, y: 1 },
    { x: 8.5, y: 1 },
    { x: 9.1, y: 1 },
    { x: 9.5, y: 1 },
  ];
  if (includeOutlier) {
    // Two extreme spam emails far to the right — drags Linear Regression's straight line
    // heavily sideways so it misclassifies borderline spam, while Logistic S-curve barely budges!
    base.push({ x: 18.5, y: 1, isOutlier: true });
    base.push({ x: 20.5, y: 1, isOutlier: true });
  }
  return base;
}

export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/** Ordinary Least Squares straight line y = m*x + b on 1D 0/1 points (to show why linear fails!) */
export function fitLinear1D(points: Point1DClass[]): { slope: number; intercept: number } {
  const n = points.length;
  if (n === 0) return { slope: 0, intercept: 0.5 };
  const mx = points.reduce((s, p) => s + p.x, 0) / n;
  const my = points.reduce((s, p) => s + p.y, 0) / n;
  let num = 0;
  let den = 0;
  for (const p of points) {
    num += (p.x - mx) * (p.y - my);
    den += (p.x - mx) * (p.x - mx);
  }
  const slope = den > 1e-9 ? num / den : 0;
  return { slope, intercept: my - slope * mx };
}

/** Fit 1D Logistic Regression P(y=1|x) = sigmoid(w * x + b) via exact gradient descent */
export function fitLogistic1D(
  points: Point1DClass[],
  steps = 300,
  lr = 0.25
): { w: number; b: number; loss: number } {
  let w = 0.3;
  let b = -1.5;
  const n = points.length || 1;
  let loss = 0;
  const eps = 1e-12;

  for (let s = 0; s < steps; s++) {
    let gw = 0;
    let gb = 0;
    loss = 0;
    for (const p of points) {
      const prob = sigmoid(w * p.x + b);
      const err = prob - p.y;
      gw += err * p.x;
      gb += err;
      const pc = Math.min(1 - eps, Math.max(eps, prob));
      loss += -(p.y * Math.log(pc) + (1 - p.y) * Math.log(1 - pc));
    }
    w -= (lr * gw) / n;
    b -= (lr * gb) / n;
  }
  return { w, b, loss: loss / n };
}

export function computeConfusion1D(
  points: Point1DClass[],
  predictProb: (x: number) => number,
  threshold: number
): { tp: number; fp: number; tn: number; fn: number; accuracy: number } {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (const p of points) {
    const pred = predictProb(p.x) >= threshold ? 1 : 0;
    if (pred === 1 && p.y === 1) tp++;
    else if (pred === 1 && p.y === 0) fp++;
    else if (pred === 0 && p.y === 0) tn++;
    else fn++;
  }
  return { tp, fp, tn, fn, accuracy: points.length > 0 ? (tp + tn) / points.length : 0 };
}

/** 2D Logistic Regression supporting optional hand-crafted radial feature r^2 = x^2 + y^2 */
export interface Logistic2DModel {
  weights: number[]; // [wx, wy] or [wx, wy, wr2]
  bias: number;
  useRadiusFeature: boolean;
  predict: (x: number, y: number) => number;
  accuracy: number;
}

export function fitLogistic2D(
  points: { x: number; y: number; label: 0 | 1 }[],
  useRadiusFeature: boolean,
  steps = 220,
  lr = 0.6
): Logistic2DModel {
  const dim = useRadiusFeature ? 3 : 2;
  const w = new Array(dim).fill(0);
  let b = 0;
  const n = points.length || 1;

  for (let s = 0; s < steps; s++) {
    const gw = new Array(dim).fill(0);
    let gb = 0;
    for (const p of points) {
      const feats = useRadiusFeature ? [p.x, p.y, p.x * p.x + p.y * p.y] : [p.x, p.y];
      let z = b;
      for (let i = 0; i < dim; i++) z += w[i] * feats[i];
      const err = sigmoid(z) - p.label;
      gb += err;
      for (let i = 0; i < dim; i++) gw[i] += err * feats[i];
    }
    b -= (lr * gb) / n;
    for (let i = 0; i < dim; i++) w[i] -= (lr * gw[i]) / n;
  }

  const predict = (x: number, y: number) => {
    const feats = useRadiusFeature ? [x, y, x * x + y * y] : [x, y];
    let z = b;
    for (let i = 0; i < dim; i++) z += w[i] * feats[i];
    return sigmoid(z);
  };

  let correct = 0;
  for (const p of points) {
    if ((predict(p.x, p.y) >= 0.5 ? 1 : 0) === p.label) correct++;
  }

  return {
    weights: w,
    bias: b,
    useRadiusFeature,
    predict,
    accuracy: points.length > 0 ? correct / points.length : 0,
  };
}

// ============================================================================
// TAB 1, LEVEL 3: Unsupervised Clustering (K-Means)
// ============================================================================

export type ClusterDatasetId = 'customers' | 'fourGroups' | 'rings';

export interface ClusterPoint {
  x: number; // [0, 1]
  y: number; // [0, 1]
}

export interface Centroid {
  x: number;
  y: number;
}

export interface ClusterDataset {
  id: ClusterDatasetId;
  title: string;
  subtitle: string;
  xLabel: string;
  yLabel: string;
  recommendedK: number;
  points: ClusterPoint[];
}

export function getClusterDataset(id: ClusterDatasetId): ClusterDataset {
  if (id === 'customers') {
    const rng = mulberry32(314);
    const centers = [
      { cx: 0.22, cy: 0.25, spread: 0.085, count: 28 }, // Occasional Bargain Shoppers
      { cx: 0.55, cy: 0.54, spread: 0.095, count: 32 }, // Regulars
      { cx: 0.80, cy: 0.82, spread: 0.08, count: 26 },  // Frequent VIP Spenders
    ];
    const points: ClusterPoint[] = [];
    for (const c of centers) {
      for (let i = 0; i < c.count; i++) {
        const x = Math.max(0.05, Math.min(0.95, c.cx + gaussianRandom(rng) * c.spread));
        const y = Math.max(0.05, Math.min(0.95, c.cy + gaussianRandom(rng) * c.spread));
        points.push({ x, y });
      }
    }
    return {
      id: 'customers',
      title: 'Shopper Behavior (Unlabeled)',
      subtitle: 'No labels exist yet — watch K-Means discover 3 natural customer segments on its own.',
      xLabel: 'Visits per Month',
      yLabel: 'Average Spend',
      recommendedK: 3,
      points,
    };
  }

  if (id === 'fourGroups') {
    const rng = mulberry32(512);
    const centers = [
      { cx: 0.24, cy: 0.76, spread: 0.075, count: 22 },
      { cx: 0.76, cy: 0.74, spread: 0.075, count: 22 },
      { cx: 0.26, cy: 0.26, spread: 0.075, count: 22 },
      { cx: 0.76, cy: 0.25, spread: 0.075, count: 22 },
    ];
    const points: ClusterPoint[] = [];
    for (const c of centers) {
      for (let i = 0; i < c.count; i++) {
        points.push({
          x: Math.max(0.05, Math.min(0.95, c.cx + gaussianRandom(rng) * c.spread)),
          y: Math.max(0.05, Math.min(0.95, c.cy + gaussianRandom(rng) * c.spread)),
        });
      }
    }
    return {
      id: 'fourGroups',
      title: 'Four Distinct Clusters',
      subtitle: 'Try K=2 vs K=4 vs K=6 — K-Means needs YOU to tell it how many groups to look for.',
      xLabel: 'Feature 1',
      yLabel: 'Feature 2',
      recommendedK: 4,
      points,
    };
  }

  // Concentric Rings — shows where distance-to-center clustering hits its limit!
  const rng = mulberry32(808);
  const points: ClusterPoint[] = [];
  for (let i = 0; i < 36; i++) {
    const a = (i / 36) * Math.PI * 2 + (rng() - 0.5) * 0.15;
    const r = 0.11 + (rng() - 0.5) * 0.03;
    points.push({ x: 0.5 + r * Math.cos(a), y: 0.5 + r * Math.sin(a) });
  }
  for (let i = 0; i < 64; i++) {
    const a = (i / 64) * Math.PI * 2 + (rng() - 0.5) * 0.1;
    const r = 0.36 + (rng() - 0.5) * 0.03;
    points.push({ x: 0.5 + r * Math.cos(a), y: 0.5 + r * Math.sin(a) });
  }
  return {
    id: 'rings',
    title: 'Concentric Rings (Where K-Means Fails)',
    subtitle: 'Humans clearly see an inner circle and outer ring — but K-Means can only slice space with straight midlines!',
    xLabel: 'Feature 1',
    yLabel: 'Feature 2',
    recommendedK: 2,
    points,
  };
}

export function initRandomCentroids(k: number, seed = 19): Centroid[] {
  const rng = mulberry32(seed);
  return Array.from({ length: k }, () => ({
    x: 0.16 + rng() * 0.68,
    y: 0.16 + rng() * 0.68,
  }));
}

export function assignClusters(points: ClusterPoint[], centroids: Centroid[]): number[] {
  return points.map((p) => {
    let best = 0;
    let bestDist = Infinity;
    for (let c = 0; c < centroids.length; c++) {
      const dx = p.x - centroids[c].x;
      const dy = p.y - centroids[c].y;
      const d = dx * dx + dy * dy;
      if (d < bestDist) {
        bestDist = d;
        best = c;
      }
    }
    return best;
  });
}

export function recomputeCentroids(
  points: ClusterPoint[],
  assignments: number[],
  currentCentroids: Centroid[]
): { next: Centroid[]; maxMove: number } {
  const k = currentCentroids.length;
  const sumX = new Array(k).fill(0);
  const sumY = new Array(k).fill(0);
  const counts = new Array(k).fill(0);

  points.forEach((p, i) => {
    const c = assignments[i];
    if (c >= 0 && c < k) {
      sumX[c] += p.x;
      sumY[c] += p.y;
      counts[c] += 1;
    }
  });

  let maxMove = 0;
  const next = currentCentroids.map((old, c) => {
    if (counts[c] === 0) return { ...old };
    const nx = sumX[c] / counts[c];
    const ny = sumY[c] / counts[c];
    const move = Math.hypot(nx - old.x, ny - old.y);
    if (move > maxMove) maxMove = move;
    return { x: nx, y: ny };
  });

  return { next, maxMove };
}

/** Total within-cluster sum of squared distances (compactness metric K-Means minimizes) */
export function computeInertia(
  points: ClusterPoint[],
  assignments: number[],
  centroids: Centroid[]
): number {
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    const c = centroids[assignments[i]];
    if (!c) continue;
    const dx = points[i].x - c.x;
    const dy = points[i].y - c.y;
    sum += dx * dx + dy * dy;
  }
  return sum;
}
