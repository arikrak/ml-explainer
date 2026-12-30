import { describe, it, expect } from 'vitest';
import {
  assignClusters,
  computeConfusion1D,
  computeInertia,
  fitLinear1D,
  fitLogistic1D,
  fitLogistic2D,
  getClusterDataset,
  getSpam1DDataset,
  initRandomCentroids,
  recomputeCentroids,
  sigmoid,
} from '../classicML';
import { generateClassificationTask } from '../datasets2d';

describe('Tab 1 — Classic ML: Logistic Regression & K-Means', () => {
  it('shows Logistic Regression resists outliers and bounds probabilities in (0, 1) while Linear Regression breaks', () => {
    const clean = getSpam1DDataset(false);
    const withOutlier = getSpam1DDataset(true);

    const linClean = fitLinear1D(clean);
    const linOut = fitLinear1D(withOutlier);
    const logClean = fitLogistic1D(clean);
    const logOut = fitLogistic1D(withOutlier);

    // Linear regression shoots outside [0, 1] on outliers & shifts its 0.5 boundary heavily!
    const linOutPredAt20 = linOut.slope * 20.5 + linOut.intercept;
    expect(linOutPredAt20).toBeGreaterThan(1.1);
    const linMidClean = (0.5 - linClean.intercept) / linClean.slope;
    const linMidOut = (0.5 - linOut.intercept) / linOut.slope;
    const logMidClean = -logClean.b / logClean.w;
    const logMidOut = -logOut.b / logOut.w;
    expect(Math.abs(linMidOut - linMidClean)).toBeGreaterThan(0.55);
    expect(Math.abs(logMidOut - logMidClean)).toBeLessThan(0.15);
    expect(Math.abs(linMidOut - linMidClean)).toBeGreaterThan(
      Math.abs(logMidOut - logMidClean) * 4
    );

    const conf = computeConfusion1D(clean, (x) => sigmoid(logClean.w * x + logClean.b), 0.5);
    expect(conf.accuracy).toBeGreaterThanOrEqual(0.9);
  });

  it('2D Logistic Regression solves Loan linearly, fails on Ring, and solves Ring with hand-crafted r^2 feature', () => {
    const loan = generateClassificationTask('loan', 0.08, 77);
    const mLoan = fitLogistic2D(loan.points, false);
    expect(mLoan.accuracy).toBeGreaterThan(0.92);

    const plant = generateClassificationTask('plant', 0.08, 77);
    const mPlantRaw = fitLogistic2D(plant.points, false);
    const mPlantFeat = fitLogistic2D(plant.points, true);
    expect(mPlantRaw.accuracy).toBeLessThan(0.65);
    expect(mPlantFeat.accuracy).toBeGreaterThan(0.92);
  });

  it('K-Means monotonically decreases inertia and converges cleanly on Customer Segments', () => {
    const ds = getClusterDataset('customers');
    let centroids = initRandomCentroids(3, 19);
    let assignments = assignClusters(ds.points, centroids);
    let prevInertia = computeInertia(ds.points, assignments, centroids);

    for (let iter = 0; iter < 15; iter++) {
      const { next } = recomputeCentroids(ds.points, assignments, centroids);
      centroids = next;
      assignments = assignClusters(ds.points, centroids);
      const nextInertia = computeInertia(ds.points, assignments, centroids);
      expect(nextInertia).toBeLessThanOrEqual(prevInertia + 1e-9);
      prevInertia = nextInertia;
    }

    // Converged inertia on 3 clean clusters is very small (< 1.6)
    expect(prevInertia).toBeLessThan(1.6);
  });
});
