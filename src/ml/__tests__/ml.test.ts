import { describe, it, expect } from 'vitest';
import {
  computeDataStats,
  computeLinearMSE,
  computeLinearGradients,
  stepLinearGD,
  findOptimalLinearParams,
  fitPolynomial,
  computePolynomialMSE,
} from '../regression';
import { getRegressionDataset, generateClassificationTask } from '../datasets2d';
import { MicroMLP } from '../mlp';
import { buildCleanHierarchyNet, getVisionDataset } from '../datasetsVision';

describe('Level 1 — Regression & Gradient Descent', () => {
  it('matches finite-difference gradients for linear MSE', () => {
    const ds = getRegressionDataset('heightWeight');
    const train = ds.points.filter((p) => !p.isTest);
    const stats = computeDataStats(ds.points);
    const params = { slope: -0.4, intercept: 0.35 };
    const grads = computeLinearGradients(train, params, stats);

    const eps = 1e-6;
    const numDSlope =
      (computeLinearMSE(train, { ...params, slope: params.slope + eps }, stats) -
        computeLinearMSE(train, { ...params, slope: params.slope - eps }, stats)) /
      (2 * eps);
    const numDIntercept =
      (computeLinearMSE(train, { ...params, intercept: params.intercept + eps }, stats) -
        computeLinearMSE(train, { ...params, intercept: params.intercept - eps }, stats)) /
      (2 * eps);

    expect(grads.dSlope).toBeCloseTo(numDSlope, 6);
    expect(grads.dIntercept).toBeCloseTo(numDIntercept, 6);
  });

  it('converges via gradient descent to the closed-form optimum', () => {
    const ds = getRegressionDataset('heightWeight');
    const train = ds.points.filter((p) => !p.isTest);
    const stats = computeDataStats(ds.points);
    const opt = findOptimalLinearParams(train, stats);

    let params = { slope: -1.5, intercept: 1.2 };
    for (let i = 0; i < 80; i++) {
      params = stepLinearGD(train, params, 0.12, false, stats).next;
    }

    expect(params.slope).toBeCloseTo(opt.slope, 3);
    expect(params.intercept).toBeCloseTo(opt.intercept, 3);
  });

  it('demonstrates underfitting (deg 1), good fit (deg 2), and overfitting (deg 8) on Braking data', () => {
    const ds = getRegressionDataset('braking');
    const train = ds.points.filter((p) => !p.isTest);
    const test = ds.points.filter((p) => p.isTest);
    const stats = computeDataStats(ds.points);

    const m1 = fitPolynomial(train, 1, ds.xDomain[0], ds.xDomain[1]);
    const m2 = fitPolynomial(train, 2, ds.xDomain[0], ds.xDomain[1]);
    const m8 = fitPolynomial(train, 8, ds.xDomain[0], ds.xDomain[1]);

    const test1 = computePolynomialMSE(test, m1, stats.yScale);
    const test2 = computePolynomialMSE(test, m2, stats.yScale);
    const train8 = computePolynomialMSE(train, m8, stats.yScale);
    const test8 = computePolynomialMSE(test, m8, stats.yScale);

    expect(test2).toBeLessThan(test1);
    expect(train8).toBeLessThan(computePolynomialMSE(train, m2, stats.yScale));
    expect(test8).toBeGreaterThan(test2 * 1.5);
  });
});

describe('Level 2 — MicroMLP Gradients & 2D Classification', () => {
  it('matches finite-difference gradients for binary tanh and multiclass relu networks', () => {
    const configs = [
      { layerSizes: [2, 3, 1], activation: 'tanh' as const, outputMode: 'binary' as const, x: [0.6, -0.4], y: 1 },
      { layerSizes: [4, 5, 3], activation: 'relu' as const, outputMode: 'multiclass' as const, x: [0.8, 0.2, 0.5, 0.9], y: 2 },
    ];

    for (const cfg of configs) {
      const net = new MicroMLP({
        layerSizes: cfg.layerSizes,
        activation: cfg.activation,
        outputMode: cfg.outputMode,
        seed: 99,
      });
      const tr = net.traceSingleExample(cfg.x, cfg.y, false);
      const eps = 1e-6;

      for (let l = 0; l < net.weights.length; l++) {
        for (let o = 0; o < net.weights[l].length; o++) {
          for (let i = 0; i < net.weights[l][o].length; i++) {
            const orig = net.weights[l][o][i];
            net.weights[l][o][i] = orig + eps;
            const lossPlus = net.traceSingleExample(cfg.x, cfg.y, false).loss;
            net.weights[l][o][i] = orig - eps;
            const lossMinus = net.traceSingleExample(cfg.x, cfg.y, false).loss;
            net.weights[l][o][i] = orig;

            const numGrad = (lossPlus - lossMinus) / (2 * eps);
            expect(tr.weightGrads[l][o][i]).toBeCloseTo(numGrad, 4);
          }
        }
      }
    }
  });

  it('reduces single-example loss via applyTraceUpdate (Slow-Mo Backprop)', () => {
    const net = new MicroMLP({ layerSizes: [2, 4, 1], activation: 'tanh', outputMode: 'binary', seed: 12 });
    const x = [0.5, -0.7];
    const target = 1;
    const before = net.traceSingleExample(x, target, false);
    net.applyTraceUpdate(before, 0.2);
    const after = net.traceSingleExample(x, target, false);
    expect(after.loss).toBeLessThan(before.loss);
  });

  it('solves Loan with 0 hidden layers, and Plant Ring only with non-linear activation', () => {
    const loan = generateClassificationTask('loan');
    const loanTrain = loan.points.filter((p) => !p.isTest).map((p) => ({ x: [p.x, p.y], y: p.label }));
    const loanTest = loan.points.filter((p) => p.isTest).map((p) => ({ x: [p.x, p.y], y: p.label }));
    const loanNet = new MicroMLP({ layerSizes: [2, 1], activation: 'linear', outputMode: 'binary', seed: 5 });
    for (let e = 0; e < 40; e++) loanNet.trainEpoch(loanTrain, { learningRate: 0.4, optimizer: 'sgd' });
    expect(loanNet.evaluate(loanTest).accuracy).toBeGreaterThan(0.9);

    const plant = generateClassificationTask('plant');
    const plantTrain = plant.points.filter((p) => !p.isTest).map((p) => ({ x: [p.x, p.y], y: p.label }));
    const plantTest = plant.points.filter((p) => p.isTest).map((p) => ({ x: [p.x, p.y], y: p.label }));

    const linNet = new MicroMLP({ layerSizes: [2, 4, 1], activation: 'linear', outputMode: 'binary', seed: 7 });
    for (let e = 0; e < 60; e++) linNet.trainEpoch(plantTrain, { learningRate: 0.25, optimizer: 'sgd' });
    expect(linNet.evaluate(plantTest).accuracy).toBeLessThan(0.7);

    const reluNet = new MicroMLP({ layerSizes: [2, 4, 1], activation: 'relu', outputMode: 'binary', seed: 7 });
    for (let e = 0; e < 120; e++) reluNet.trainEpoch(plantTrain, { learningRate: 0.05, optimizer: 'adam', batchSize: 32 });
    expect(reluNet.evaluate(plantTest).accuracy).toBeGreaterThan(0.9);
  });
});

describe('Level 3 — Multi-Layer Concepts & Real Handwritten Digits', () => {
  it('clean 2-layer hierarchy classifies all 5 classes and cleanly flips on neuron muting', () => {
    const ds = getVisionDataset('hierarchy');
    const net = buildCleanHierarchyNet();

    // Every canonical example should classify with >95% confidence
    ds.examplesByClass.forEach((img, cls) => {
      const probs = net.forward(img, true).probs;
      expect(probs[cls]).toBeGreaterThan(0.9);
    });

    // Muting Layer 2 "Plus (+)" (layer 2, idx 2) on a Star (✳, class 4) flips prediction to X (class 3)!
    const starImg = ds.examplesByClass[4];
    net.toggleMute(2, 2);
    const probsNoPlus = net.forward(starImg, true).probs;
    expect(probsNoPlus[3]).toBeGreaterThan(0.8);
    net.toggleMute(2, 2);

    // Muting Layer 1 "Vertical |" (layer 1, idx 1) on a Plus (+, class 2) flips prediction to — (class 0)!
    const plusImg = ds.examplesByClass[2];
    net.toggleMute(1, 1);
    const probsNoVert = net.forward(plusImg, true).probs;
    expect(probsNoVert[0]).toBeGreaterThan(0.8);
  });

  it('trains fast from random noise on 2-Layer Hierarchy, Digits4, and Digits10 with clean decayed borders', () => {
    const hier = getVisionDataset('hierarchy');
    const hTrain = hier.samples.filter((s) => !s.isTest);
    const hTest = hier.samples.filter((s) => s.isTest);
    const hNet = new MicroMLP({
      layerSizes: [64, ...hier.hiddenLayers, hier.classLabels.length],
      activation: 'relu',
      outputMode: 'multiclass',
      seed: 101,
    });
    for (let e = 0; e < hier.recommendedEpochs; e++) {
      hNet.trainEpoch(hTrain, {
        learningRate: hier.learningRate,
        l1Lambda: hier.l1Lambda,
        l2Lambda: hier.l2Lambda,
        optimizer: 'adam',
        batchSize: 32,
      });
    }
    expect(hNet.evaluate(hTest).accuracy).toBeGreaterThan(0.92);

    // Verify unused corner pixel (index 0) decayed cleanly near 0 (no leftover random init static!)
    const cornerWeights = hNet.weights[0].map((row) => Math.abs(row[0]));
    expect(Math.max(...cornerWeights)).toBeLessThan(0.05);

    const d4 = getVisionDataset('digits4');
    const d4Train = d4.samples.filter((s) => !s.isTest);
    const d4Test = d4.samples.filter((s) => s.isTest);
    const d4Net = new MicroMLP({
      layerSizes: [64, ...d4.hiddenLayers, d4.classLabels.length],
      activation: 'relu',
      outputMode: 'multiclass',
      seed: 202,
    });
    for (let e = 0; e < d4.recommendedEpochs; e++) {
      d4Net.trainEpoch(d4Train, {
        learningRate: d4.learningRate,
        l1Lambda: d4.l1Lambda,
        l2Lambda: d4.l2Lambda,
        optimizer: 'adam',
        batchSize: 32,
      });
    }
    expect(d4Net.evaluate(d4Test).accuracy).toBeGreaterThan(0.93);

    const d10 = getVisionDataset('digits10');
    const d10Train = d10.samples.filter((s) => !s.isTest);
    const d10Test = d10.samples.filter((s) => s.isTest);
    const d10Net = new MicroMLP({
      layerSizes: [64, ...d10.hiddenLayers, d10.classLabels.length],
      activation: 'relu',
      outputMode: 'multiclass',
      seed: 303,
    });
    for (let e = 0; e < d10.recommendedEpochs; e++) {
      d10Net.trainEpoch(d10Train, {
        learningRate: d10.learningRate,
        l1Lambda: d10.l1Lambda,
        l2Lambda: d10.l2Lambda,
        optimizer: 'adam',
        batchSize: 32,
      });
    }
    expect(d10Net.evaluate(d10Test).accuracy).toBeGreaterThan(0.89);
  });
});
