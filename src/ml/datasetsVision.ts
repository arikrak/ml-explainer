import { RAW_DIGITS_BY_CLASS } from './digitsData';
import { mulberry32 } from './datasets2d';
import { MicroMLP } from './mlp';

export type VisionTaskId = 'hierarchy' | 'digits4' | 'digits10';

export interface VisionSample {
  x: number[]; // length 64 (8x8), values in [0, 1]
  y: number; // class index 0..classLabels.length-1
  isTest: boolean;
}

export interface VisionDataset {
  id: VisionTaskId;
  title: string;
  subtitle: string;
  classLabels: string[];
  /** Hidden layer sizes, e.g. [4, 4] for 2-layer hierarchy or [6] for digits4 */
  hiddenLayers: number[];
  l1Lambda: number;
  l2Lambda: number;
  learningRate: number;
  recommendedEpochs: number;
  samples: VisionSample[];
  /** Canonical clean drawings (one per class) so users can click to test examples */
  examplesByClass: number[][];
}

const CHAR_MAP = '0123456789abcdefg';

function decodeDigitString(str: string): number[] {
  const arr = new Array(64);
  for (let i = 0; i < 64; i++) {
    const idx = CHAR_MAP.indexOf(str[i]);
    arr[i] = idx >= 0 ? idx / 16 : 0;
  }
  return arr;
}

/** Stroke primitives for the 2-layer compositional concept network (8x8) */
function makeStrokeTemplate(kind: 'h' | 'v' | 'slash' | 'backslash'): number[] {
  const g = new Array(64).fill(0);
  if (kind === 'h') {
    // Centered horizontal bar (rows 3 & 4, cols 1..6)
    for (let c = 1; c <= 6; c++) {
      g[3 * 8 + c] = 0.9;
      g[4 * 8 + c] = 0.9;
    }
  } else if (kind === 'v') {
    // Centered vertical bar (cols 3 & 4, rows 1..6)
    for (let r = 1; r <= 6; r++) {
      g[r * 8 + 3] = 0.9;
      g[r * 8 + 4] = 0.9;
    }
  } else if (kind === 'slash') {
    // Forward slash "/" from bottom-left to top-right
    for (let i = 1; i <= 6; i++) {
      g[i * 8 + (7 - i)] = 1.0;
    }
  } else {
    // Backslash "\" from top-left to bottom-right
    for (let i = 1; i <= 6; i++) {
      g[i * 8 + i] = 1.0;
    }
  }
  return g;
}

function drawHierarchySample(kind: 0 | 1 | 2 | 3 | 4, rng: () => number, clean = false): number[] {
  // 0: "—", 1: "|", 2: "+", 3: "X", 4: "✳" (Star = + and X combined!)
  const grid = new Array(64).fill(0);
  const dx = clean ? 0 : Math.round((rng() - 0.5) * 1.0);
  const dy = clean ? 0 : Math.round((rng() - 0.5) * 1.0);

  const stamp = (r: number, c: number, val: number) => {
    const rr = r + dy;
    const cc = c + dx;
    if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
      grid[rr * 8 + cc] = Math.min(1, Math.max(grid[rr * 8 + cc], val));
    }
  };

  const addH = () => {
    const r = clean ? 3 : rng() > 0.5 ? 3 : 4;
    for (let c = 1; c <= 6; c++) {
      stamp(r, c, 0.95);
      if (clean || rng() < 0.45) stamp(r === 3 ? 4 : 3, c, clean ? 0.5 : 0.4);
    }
  };
  const addV = () => {
    const c = clean ? 3 : rng() > 0.5 ? 3 : 4;
    for (let r = 1; r <= 6; r++) {
      stamp(r, c, 0.95);
      if (clean || rng() < 0.45) stamp(r, c === 3 ? 4 : 3, clean ? 0.5 : 0.4);
    }
  };
  const addSlash = () => {
    for (let i = 1; i <= 6; i++) {
      stamp(i, 7 - i, 0.95);
    }
  };
  const addBackslash = () => {
    for (let i = 1; i <= 6; i++) {
      stamp(i, i, 0.95);
    }
  };

  if (kind === 0) addH();
  else if (kind === 1) addV();
  else if (kind === 2) {
    addH();
    addV();
  } else if (kind === 3) {
    addSlash();
    addBackslash();
  } else {
    addH();
    addV();
    addSlash();
    addBackslash();
  }

  if (!clean) {
    for (let i = 0; i < 64; i++) {
      if (grid[i] > 0) {
        grid[i] = Math.min(1, Math.max(0.2, grid[i] + (rng() - 0.5) * 0.2));
      } else if (rng() < 0.04) {
        grid[i] = rng() * 0.12;
      }
    }
  }
  return grid;
}

export const CLEAN_HIERARCHY_LABELS = {
  layer1: ['Horizontal —', 'Vertical |', 'Slash /', 'Backslash \\'],
  layer2: ['Line —', 'Line |', 'Plus (+)', 'Cross (X)'],
};

/**
 * Construct a real, exact 2-hidden-layer MicroMLP ([64, 4, 4, 5]) whose layers
 * cleanly encode human-relatable concepts:
 *   Layer 1 (4 Basic Strokes):  Horizontal —, Vertical |, Slash /, Backslash \
 *   Layer 2 (4 Shape Concepts): Line —, Line |, Plus (+), Cross (X)
 *   Output  (5 Final Symbols):  —, |, +, X, ✳ (Star = Plus + Cross)
 */
export function buildCleanHierarchyNet(): MicroMLP {
  const net = new MicroMLP({
    layerSizes: [64, 4, 4, 5],
    activation: 'relu',
    outputMode: 'multiclass',
    seed: 1,
  });

  // Layer 1: 4 crisp stroke templates (zero background noise!)
  const tH = makeStrokeTemplate('h');
  const tV = makeStrokeTemplate('v');
  const tS = makeStrokeTemplate('slash');
  const tB = makeStrokeTemplate('backslash');

  // Scale so a drawn stroke gives ~5.0 before bias; orthogonal/diagonal intersection gives <= 1.8
  // Subtracting bias -2.3 guarantees zero cross-talk while allowing single-row hand-drawn bars!
  const scaleH = 0.72;
  const scaleV = 0.72;
  const scaleDiag = 0.92;

  net.weights[0] = [
    tH.map((v) => v * scaleH),
    tV.map((v) => v * scaleV),
    tS.map((v) => v * scaleDiag),
    tB.map((v) => v * scaleDiag),
  ];
  // Carefully chosen thresholds so a single-pixel-thick drawn stroke (dot ~3.8-5.2) fires strongly (~2.0-3.0),
  // while an orthogonal stroke hitting only the center 2 pixels (dot ~1.4-1.8) stays at 0!
  net.biases[0] = [-2.0, -2.0, -2.1, -2.1];

  // Layer 2: 4 mid-level shape concepts built purely by combining Layer 1 strokes!
  //   0: "Line —"   = H without V, /, \
  //   1: "Line |"   = V without H, /, \
  //   2: "Plus (+)" = BOTH H and V (fires on + and ✳)
  //   3: "Cross (X)"= BOTH / and \ (fires on X and ✳)
  net.weights[1] = [
    [1.0, -1.2, -0.6, -0.6],
    [-1.2, 1.0, -0.6, -0.6],
    [1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0],
  ];
  net.biases[1] = [0.0, 0.0, -3.2, -3.2];

  // Output Layer: combines Layer 2 concepts into final 5 classes: [—, |, +, X, ✳]
  net.weights[2] = [
    [2.8, -0.8, -0.6, -0.6], // —
    [-0.8, 2.8, -0.6, -0.6], // |
    [-0.6, -0.6, 3.0, -2.6], // + (Plus WITHOUT Cross)
    [-0.6, -0.6, -2.6, 3.0], // X (Cross WITHOUT Plus)
    [-1.0, -1.0, 2.6, 2.6],  // ✳ (BOTH Plus AND Cross!)
  ];
  net.biases[2] = [0.0, 0.0, 0.0, 0.0, -3.6];
  net.epoch = 0;

  return net;
}

/**
 * Compute an 8x8 effective visual map for a Layer 2 neuron by linearly combining
 * Layer 1's 8x8 weight maps according to Layer 2's incoming weights.
 */
export function computeLayer2VisualMap(net: MicroMLP, l2Idx: number): number[] {
  const out = new Array(64).fill(0);
  const wL2 = net.weights[1]?.[l2Idx] ?? [];
  const wL1 = net.weights[0] ?? [];
  for (let h1 = 0; h1 < wL2.length; h1++) {
    const coeff = wL2[h1];
    const tpl = wL1[h1];
    if (!tpl) continue;
    for (let p = 0; p < 64; p++) {
      out[p] += coeff * tpl[p];
    }
  }
  return out;
}

export function getVisionDataset(id: VisionTaskId): VisionDataset {
  if (id === 'hierarchy') {
    const rng = mulberry32(2026);
    const samples: VisionSample[] = [];
    const examplesByClass: number[][] = [];
    for (let cls = 0; cls < 5; cls++) {
      examplesByClass.push(drawHierarchySample(cls as 0 | 1 | 2 | 3 | 4, rng, true));
      for (let n = 0; n < 70; n++) {
        samples.push({
          x: drawHierarchySample(cls as 0 | 1 | 2 | 3 | 4, rng, false),
          y: cls,
          isTest: n >= 56,
        });
      }
    }
    return {
      id: 'hierarchy',
      title: 'Multi-Layer Concepts (Strokes → Shapes → Star)',
      subtitle:
        'See how Layer 1 detects basic strokes, Layer 2 composes them into + and X, and Output combines both into a Star (✳) — then re-train from random noise to see the contrast!',
      classLabels: ['—', '|', '+', 'X', '✳'],
      hiddenLayers: [4, 4],
      l1Lambda: 0.045,
      l2Lambda: 0.08,
      learningRate: 0.03,
      recommendedEpochs: 45,
      samples,
      examplesByClass,
    };
  }

  const digitClasses = id === 'digits4' ? [0, 1, 4, 8] : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const samples: VisionSample[] = [];
  const examplesByClass: number[][] = [];

  digitClasses.forEach((digit, classIdx) => {
    const rawList = RAW_DIGITS_BY_CLASS[digit] ?? [];
    const decoded = rawList.map(decodeDigitString);
    const mean = new Array(64).fill(0);
    for (const img of decoded) {
      for (let i = 0; i < 64; i++) mean[i] += img[i] / decoded.length;
    }
    let bestImg = decoded[0] ?? new Array(64).fill(0);
    let bestDist = Infinity;
    for (const img of decoded) {
      let d = 0;
      for (let i = 0; i < 64; i++) d += (img[i] - mean[i]) ** 2;
      if (d < bestDist) {
        bestDist = d;
        bestImg = img;
      }
    }
    examplesByClass.push(bestImg);

    decoded.forEach((x, idx) => {
      samples.push({
        x,
        y: classIdx,
        isTest: idx % 5 === 4,
      });
    });
  });

  if (id === 'digits4') {
    return {
      id: 'digits4',
      title: 'Real Handwritten Digits (0, 1, 4, 8)',
      subtitle:
        'Trained freely from random noise on real 8×8 handwriting. Notice the mix of recognizable parts (loops, stems) and statistical shortcuts.',
      classLabels: ['0', '1', '4', '8'],
      hiddenLayers: [6],
      l1Lambda: 0.055,
      l2Lambda: 0.09,
      learningRate: 0.03,
      recommendedEpochs: 45,
      samples,
      examplesByClass,
    };
  }

  return {
    id: 'digits10',
    title: 'All Handwritten Digits (0–9)',
    subtitle:
      'Full 10-digit recognition trained live on real 8×8 handwriting — same network mechanics scaled up.',
    classLabels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
    hiddenLayers: [12],
    l1Lambda: 0.035,
    l2Lambda: 0.06,
    learningRate: 0.025,
    recommendedEpochs: 55,
    samples,
    examplesByClass,
  };
}
