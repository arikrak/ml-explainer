export interface Point2D {
  x: number;
  y: number;
  isTest?: boolean;
}

export interface LinearParams {
  /** Slope in normalized centered coordinates: y = yMean + (slope * yScale) * ((x - xMean) / xScale) + intercept * yScale */
  slope: number;
  /** Vertical shift in normalized units (0 means line passes through (xMean, yMean)) */
  intercept: number;
}

export interface DataStats {
  xMean: number;
  yMean: number;
  xScale: number;
  yScale: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

export function computeDataStats(points: Point2D[]): DataStats {
  const train = points.filter((p) => !p.isTest);
  const src = train.length > 0 ? train : points;
  if (src.length === 0) {
    return { xMean: 0, yMean: 0, xScale: 1, yScale: 1, xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
  }
  const n = src.length;
  const xMean = src.reduce((s, p) => s + p.x, 0) / n;
  const yMean = src.reduce((s, p) => s + p.y, 0) / n;
  const xVar = src.reduce((s, p) => s + (p.x - xMean) ** 2, 0) / n;
  const yVar = src.reduce((s, p) => s + (p.y - yMean) ** 2, 0) / n;
  const xScale = Math.max(Math.sqrt(xVar), 1e-4);
  const yScale = Math.max(Math.sqrt(yVar), 1e-4);

  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const p of points) {
    if (p.x < xMin) xMin = p.x;
    if (p.x > xMax) xMax = p.x;
    if (p.y < yMin) yMin = p.y;
    if (p.y > yMax) yMax = p.y;
  }

  return { xMean, yMean, xScale, yScale, xMin, xMax, yMin, yMax };
}

/** Predict y in original data units from normalized centered parameters */
export function predictLinear(x: number, params: LinearParams, stats: DataStats): number {
  const xNorm = (x - stats.xMean) / stats.xScale;
  const yNorm = params.slope * xNorm + params.intercept;
  return stats.yMean + yNorm * stats.yScale;
}

/** Convert normalized params into real-world slope (dy/dx) and y-intercept (at x=0) */
export function toRealLinearEquation(
  params: LinearParams,
  stats: DataStats
): { realSlope: number; realIntercept: number } {
  const realSlope = (params.slope * stats.yScale) / stats.xScale;
  const realIntercept = stats.yMean + params.intercept * stats.yScale - realSlope * stats.xMean;
  return { realSlope, realIntercept };
}

/** Mean squared error in normalized y units (clean, scale-free loss curve) */
export function computeLinearMSE(points: Point2D[], params: LinearParams, stats: DataStats): number {
  if (points.length === 0) return 0;
  let sum = 0;
  for (const p of points) {
    const xNorm = (p.x - stats.xMean) / stats.xScale;
    const yNorm = (p.y - stats.yMean) / stats.yScale;
    const err = params.slope * xNorm + params.intercept - yNorm;
    sum += err * err;
  }
  return sum / points.length;
}

/** Exact analytical gradients of normalized MSE w.r.t. slope and intercept */
export function computeLinearGradients(
  points: Point2D[],
  params: LinearParams,
  stats: DataStats
): { dSlope: number; dIntercept: number } {
  if (points.length === 0) return { dSlope: 0, dIntercept: 0 };
  let dSlope = 0;
  let dIntercept = 0;
  for (const p of points) {
    const xNorm = (p.x - stats.xMean) / stats.xScale;
    const yNorm = (p.y - stats.yMean) / stats.yScale;
    const err = params.slope * xNorm + params.intercept - yNorm;
    dSlope += 2 * err * xNorm;
    dIntercept += 2 * err;
  }
  return {
    dSlope: dSlope / points.length,
    dIntercept: dIntercept / points.length,
  };
}

export function stepLinearGD(
  points: Point2D[],
  params: LinearParams,
  learningRate: number,
  lockIntercept: boolean,
  stats: DataStats
): { next: LinearParams; grads: { dSlope: number; dIntercept: number }; loss: number } {
  const grads = computeLinearGradients(points, params, stats);
  const nextSlope = Math.max(-4.5, Math.min(4.5, params.slope - learningRate * grads.dSlope));
  const nextIntercept = lockIntercept
    ? params.intercept
    : Math.max(-3.5, Math.min(3.5, params.intercept - learningRate * grads.dIntercept));
  const next: LinearParams = { slope: nextSlope, intercept: nextIntercept };
  const loss = computeLinearMSE(points, next, stats);
  return { next, grads, loss };
}

export function findOptimalLinearParams(points: Point2D[], stats: DataStats): LinearParams {
  if (points.length === 0) return { slope: 0, intercept: 0 };
  let sumX = 0;
  let sumY = 0;
  let sumXX = 0;
  let sumXY = 0;
  for (const p of points) {
    const xn = (p.x - stats.xMean) / stats.xScale;
    const yn = (p.y - stats.yMean) / stats.yScale;
    sumX += xn;
    sumY += yn;
    sumXX += xn * xn;
    sumXY += xn * yn;
  }
  const n = points.length;
  const denom = n * sumXX - sumX * sumX;
  if (Math.abs(denom) < 1e-10) {
    return { slope: 0, intercept: sumY / n };
  }
  const slope = (n * sumXY - sumX * sumY) / denom;
  const intercept = (sumY - slope * sumX) / n;
  return { slope, intercept };
}

export interface LossCurvePoint {
  slope: number;
  loss: number;
}

export function sampleLossCurve1D(
  points: Point2D[],
  intercept: number,
  stats: DataStats,
  minSlope = -2.2,
  maxSlope = 2.8,
  steps = 80
): LossCurvePoint[] {
  const out: LossCurvePoint[] = [];
  for (let i = 0; i <= steps; i++) {
    const slope = minSlope + (i / steps) * (maxSlope - minSlope);
    out.push({
      slope,
      loss: computeLinearMSE(points, { slope, intercept }, stats),
    });
  }
  return out;
}

export interface LossGrid2D {
  gridSize: number;
  slopeMin: number;
  slopeMax: number;
  interceptMin: number;
  interceptMax: number;
  values: Float64Array;
  minLoss: number;
  maxLoss: number;
}

export function sampleLossGrid2D(
  points: Point2D[],
  stats: DataStats,
  slopeMin = -1.6,
  slopeMax = 2.6,
  interceptMin = -1.8,
  interceptMax = 1.8,
  gridSize = 48
): LossGrid2D {
  const values = new Float64Array(gridSize * gridSize);
  let minLoss = Infinity;
  let maxLoss = -Infinity;
  for (let row = 0; row < gridSize; row++) {
    // row 0 = interceptMax (top), row gridSize-1 = interceptMin (bottom)
    const intercept = interceptMax - (row / (gridSize - 1)) * (interceptMax - interceptMin);
    for (let col = 0; col < gridSize; col++) {
      const slope = slopeMin + (col / (gridSize - 1)) * (slopeMax - slopeMin);
      const loss = computeLinearMSE(points, { slope, intercept }, stats);
      values[row * gridSize + col] = loss;
      if (loss < minLoss) minLoss = loss;
      if (loss > maxLoss) maxLoss = loss;
    }
  }
  return { gridSize, slopeMin, slopeMax, interceptMin, interceptMax, values, minLoss, maxLoss };
}

/** Fit polynomial of given degree (1..8) using ridge-stabilized Gaussian elimination */
export interface PolynomialModel {
  degree: number;
  coeffs: number[];
  predict: (x: number) => number;
}

export function fitPolynomial(
  trainPoints: Point2D[],
  degree: number,
  xMin: number,
  xMax: number
): PolynomialModel {
  const d = Math.max(1, Math.min(8, degree));
  const m = d + 1;
  const span = Math.max(xMax - xMin, 1e-4);
  const toU = (x: number) => ((x - xMin) / span) * 2 - 1; // [-1, 1]

  // Build normal equations A * c = b
  const A: number[][] = Array.from({ length: m }, () => new Array(m).fill(0));
  const b: number[] = new Array(m).fill(0);

  for (const p of trainPoints) {
    const u = toU(p.x);
    const powers = new Array(m);
    powers[0] = 1;
    for (let k = 1; k < m; k++) powers[k] = powers[k - 1] * u;
    for (let r = 0; r < m; r++) {
      b[r] += powers[r] * p.y;
      for (let c = 0; c < m; c++) {
        A[r][c] += powers[r] * powers[c];
      }
    }
  }

  // Tiny ridge penalty only for numerical invertibility while still letting high degrees visibly overfit
  const ridge = 1e-7;
  for (let i = 1; i < m; i++) {
    A[i][i] += ridge;
  }

  const coeffs = solveLinearSystem(A, b);
  return {
    degree: d,
    coeffs,
    predict: (x: number) => {
      const u = toU(x);
      let val = 0;
      let pow = 1;
      for (let k = 0; k < m; k++) {
        val += coeffs[k] * pow;
        pow *= u;
      }
      return val;
    },
  };
}

function solveLinearSystem(matrix: number[][], rhs: number[]): number[] {
  const n = rhs.length;
  const M = matrix.map((row, i) => [...row, rhs[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const a = Math.abs(M[r][col]);
      if (a > maxAbs) {
        maxAbs = a;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-12) continue;

    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n];
    for (let c = r + 1; c < n; c++) {
      sum -= M[r][c] * x[c];
    }
    x[r] = Math.abs(M[r][r]) < 1e-12 ? 0 : sum / M[r][r];
  }
  return x;
}

export function computePolynomialMSE(
  points: Point2D[],
  model: PolynomialModel,
  yScale: number
): number {
  if (points.length === 0) return 0;
  let sum = 0;
  const invScale = 1 / Math.max(yScale, 1e-4);
  for (const p of points) {
    const err = (model.predict(p.x) - p.y) * invScale;
    sum += err * err;
  }
  return sum / points.length;
}
