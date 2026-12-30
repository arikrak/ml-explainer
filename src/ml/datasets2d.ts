import type { Point2D } from './regression';

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussianRandom(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-7);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export interface RegressionDataset {
  id: 'heightWeight' | 'braking';
  title: string;
  subtitle: string;
  xLabel: string;
  yLabel: string;
  xUnit: string;
  yUnit: string;
  xDomain: [number, number];
  yDomain: [number, number];
  points: Point2D[];
}

export function getRegressionDataset(id: 'heightWeight' | 'braking'): RegressionDataset {
  if (id === 'heightWeight') {
    const rng = mulberry32(42);
    const points: Point2D[] = [];
    // 22 training points + 8 test points, Height (in) -> Weight (lbs)
    for (let i = 0; i < 30; i++) {
      const t = (i + 0.5) / 30;
      const x = 61 + t * 14 + (rng() - 0.5) * 0.6;
      const trueY = 112 + (x - 60) * 5.8;
      const y = trueY + gaussianRandom(rng) * 7.5;
      points.push({ x: Number(x.toFixed(2)), y: Number(y.toFixed(1)), isTest: i % 4 === 3 });
    }
    return {
      id: 'heightWeight',
      title: 'Height vs. Weight',
      subtitle: 'Roughly linear relationship — a single straight line works surprisingly well.',
      xLabel: 'Height',
      yLabel: 'Weight',
      xUnit: 'in',
      yUnit: 'lbs',
      xDomain: [59, 77],
      yDomain: [95, 225],
      points,
    };
  }

  // Braking Distance vs Speed (curved quadratic relationship — great for curves & overfitting!)
  const rng = mulberry32(109);
  const points: Point2D[] = [];
  // 10 train points with realistic measurement jitter so deg 2 nails the curve while deg 8 visibly overfits
  const trainSpeeds = [11, 18, 24, 30, 36, 43, 50, 56, 62, 68];
  const trainJitter = [16, -20, 22, -16, 18, -22, 19, -18, 21, -15];
  trainSpeeds.forEach((s, i) => {
    const x = s + (rng() - 0.5) * 0.8;
    const trueY = 0.046 * x * x + 0.55 * x;
    const y = Math.max(6, trueY + trainJitter[i]);
    points.push({ x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), isTest: false });
  });
  const testSpeeds = [14, 21, 27, 33, 39, 46, 53, 59, 65, 70];
  for (const s of testSpeeds) {
    const x = s + (rng() - 0.5) * 0.8;
    const trueY = 0.046 * x * x + 0.55 * x;
    const y = Math.max(6, trueY + gaussianRandom(rng) * 9);
    points.push({ x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), isTest: true });
  }

  return {
    id: 'braking',
    title: 'Car Speed vs. Braking Distance',
    subtitle: 'Curved physics — doubling speed roughly quadruples stopping distance.',
    xLabel: 'Speed',
    yLabel: 'Stopping Distance',
    xUnit: 'mph',
    yUnit: 'ft',
    xDomain: [8, 74],
    yDomain: [0, 290],
    points,
  };
}

export interface ClassificationPoint {
  x: number; // [-1, 1]
  y: number; // [-1, 1]
  label: 0 | 1; // 1 = Blue, 0 = Coral
  isTest: boolean;
}

export type ClassificationTaskId = 'loan' | 'plant' | 'xor' | 'spiral';

export interface ClassificationTask {
  id: ClassificationTaskId;
  title: string;
  shortTitle: string;
  story: string;
  xLabel: string;
  yLabel: string;
  class1Label: string; // Blue
  class0Label: string; // Coral
  recommendedLayers: number[];
  recommendedActivation: 'linear' | 'relu' | 'tanh';
  points: ClassificationPoint[];
}

export function generateClassificationTask(
  id: ClassificationTaskId,
  noise = 0.08,
  seed = 77
): ClassificationTask {
  const rng = mulberry32(seed);
  const points: ClassificationPoint[] = [];

  if (id === 'loan') {
    const total = 140;
    for (let i = 0; i < total; i++) {
      const label: 0 | 1 = i < total / 2 ? 1 : 0;
      const cx = label === 1 ? 0.42 : -0.42;
      const cy = label === 1 ? -0.38 : 0.38;
      const x = Math.max(-0.95, Math.min(0.95, cx + gaussianRandom(rng) * (0.24 + noise * 0.6)));
      const y = Math.max(-0.95, Math.min(0.95, cy + gaussianRandom(rng) * (0.24 + noise * 0.6)));
      points.push({ x, y, label, isTest: i % 5 === 0 });
    }
    return {
      id: 'loan',
      title: 'Loan Approval',
      shortTitle: '1. Straight Line',
      story: 'Higher income and lower debt lead to approval. A single straight boundary is enough.',
      xLabel: 'Income',
      yLabel: 'Existing Debt',
      class1Label: 'Approved',
      class0Label: 'Denied',
      recommendedLayers: [],
      recommendedActivation: 'linear',
      points,
    };
  }

  if (id === 'plant') {
    const total = 160;
    for (let i = 0; i < total; i++) {
      const label: 0 | 1 = i < total / 2 ? 1 : 0;
      const angle = rng() * Math.PI * 2;
      const baseR = label === 1 ? Math.sqrt(rng()) * 0.42 : 0.64 + rng() * 0.28;
      const r = Math.max(0.02, Math.min(0.96, baseR + gaussianRandom(rng) * noise * 0.55));
      const x = r * Math.cos(angle);
      const y = r * Math.sin(angle);
      points.push({ x, y, label, isTest: i % 5 === 0 });
    }
    return {
      id: 'plant',
      title: 'Plant Survival ("Goldilocks Zone")',
      shortTitle: '2. Ring (Non-Linear)',
      story: 'Too little or too much sunlight and water kills the plant. No single straight line can enclose the middle.',
      xLabel: 'Sunlight',
      yLabel: 'Water',
      class1Label: 'Thrives',
      class0Label: 'Wilts',
      recommendedLayers: [4],
      recommendedActivation: 'relu',
      points,
    };
  }

  if (id === 'xor') {
    const total = 160;
    for (let i = 0; i < total; i++) {
      const quad = i % 4;
      const sx = quad === 0 || quad === 3 ? 1 : -1;
      const sy = quad === 0 || quad === 1 ? 1 : -1;
      const label: 0 | 1 = sx * sy > 0 ? 1 : 0;
      const x = Math.max(-0.95, Math.min(0.95, sx * (0.16 + rng() * 0.72) + gaussianRandom(rng) * noise * 0.5));
      const y = Math.max(-0.95, Math.min(0.95, sy * (0.16 + rng() * 0.72) + gaussianRandom(rng) * noise * 0.5));
      points.push({ x, y, label, isTest: i % 5 === 0 });
    }
    return {
      id: 'xor',
      title: 'Opposite Corners (XOR)',
      shortTitle: '3. Corners (XOR)',
      story: 'Two inputs interact: matching high-high or low-low works, while mismatched pairs fail.',
      xLabel: 'Feature X₁',
      yLabel: 'Feature X₂',
      class1Label: 'Match',
      class0Label: 'Mismatch',
      recommendedLayers: [4],
      recommendedActivation: 'tanh',
      points,
    };
  }

  // Spiral
  const perArm = 90;
  for (let arm = 0; arm < 2; arm++) {
    for (let i = 0; i < perArm; i++) {
      const frac = i / perArm;
      const r = 0.08 + frac * 0.84;
      const theta = frac * 3.1 * Math.PI + (arm === 1 ? Math.PI : 0);
      const x = Math.max(-0.96, Math.min(0.96, r * Math.cos(theta) + gaussianRandom(rng) * noise * 0.35));
      const y = Math.max(-0.96, Math.min(0.96, r * Math.sin(theta) + gaussianRandom(rng) * noise * 0.35));
      points.push({ x, y, label: arm === 0 ? 1 : 0, isTest: i % 5 === 0 });
    }
  }
  return {
    id: 'spiral',
    title: 'Intertwined Spiral',
    shortTitle: '4. Spiral (Deep)',
    story: 'A genuinely hard pattern that needs multiple layers composing simple shapes into twisting curves.',
    xLabel: 'Feature X₁',
    yLabel: 'Feature X₂',
    class1Label: 'Group A',
    class0Label: 'Group B',
    recommendedLayers: [6, 6],
    recommendedActivation: 'tanh',
    points,
  };
}
