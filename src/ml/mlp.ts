import { mulberry32, gaussianRandom } from './datasets2d';

export type HiddenActivation = 'linear' | 'relu' | 'tanh';
export type OutputMode = 'binary' | 'multiclass';

export interface MLPConfig {
  layerSizes: number[]; // e.g. [2, 4, 1] or [64, 6, 5]
  activation: HiddenActivation;
  outputMode: OutputMode;
  seed?: number;
}

export interface ForwardTrace {
  /** Pre-activation z for layer l (l = 1..L-1) */
  preActivations: number[][];
  /** Post-activation a for layer l (l = 0..L-1), where a[0] is input x */
  activations: number[][];
  /** Final output probabilities: length 1 for binary, length K for multiclass */
  probs: number[];
}

export interface BackpropTrace extends ForwardTrace {
  target: number; // 0|1 for binary, class index 0..K-1 for multiclass
  loss: number;
  /** dL/dz for each layer l (l = 1..L-1), indexed by [l - 1][neuron] */
  nodeDeltas: number[][];
  /** dL/dw for each layer l (l = 1..L-1), indexed by [l - 1][outIdx][inIdx] */
  weightGrads: number[][][];
  /** dL/db for each layer l (l = 1..L-1), indexed by [l - 1][outIdx] */
  biasGrads: number[][];
}

export interface TrainOptions {
  learningRate: number;
  l1Lambda?: number;
  l2Lambda?: number;
  optimizer?: 'sgd' | 'adam';
  batchSize?: number;
}

function activate(z: number, fn: HiddenActivation): number {
  if (fn === 'relu') return z > 0 ? z : 0;
  if (fn === 'tanh') return Math.tanh(z);
  return z;
}

function activateDeriv(z: number, a: number, fn: HiddenActivation): number {
  if (fn === 'relu') return z > 0 ? 1 : 0;
  if (fn === 'tanh') return 1 - a * a;
  return 1;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function softmax(logits: number[]): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    exps[i] = e;
    sum += e;
  }
  return exps.map((e) => e / sum);
}

export function neuronKey(layerIndex: number, neuronIndex: number): string {
  return `${layerIndex}-${neuronIndex}`;
}

export class MicroMLP {
  readonly layerSizes: number[];
  activation: HiddenActivation;
  readonly outputMode: OutputMode;

  /** weights[l][outIdx][inIdx] connects layer l -> layer l+1 */
  weights: number[][][];
  /** biases[l][outIdx] for layer l+1 */
  biases: number[][];

  /** Optional muted hidden neurons keyed by "layerIdx-neuronIdx" (layerIdx >= 1 && < numLayers - 1) */
  mutedNeurons: Set<string> = new Set();

  // Adam state
  private adamT = 0;
  private mW: number[][][];
  private vW: number[][][];
  private mB: number[][];
  private vB: number[][];

  epoch = 0;

  constructor(config: MLPConfig) {
    this.layerSizes = [...config.layerSizes];
    this.activation = config.activation;
    this.outputMode = config.outputMode;
    this.weights = [];
    this.biases = [];
    this.mW = [];
    this.vW = [];
    this.mB = [];
    this.vB = [];
    this.reset(config.seed ?? 1337);
  }

  reset(seed = 1337): void {
    const rng = mulberry32(seed);
    this.weights = [];
    this.biases = [];
    this.mW = [];
    this.vW = [];
    this.mB = [];
    this.vB = [];
    this.adamT = 0;
    this.epoch = 0;

    for (let l = 0; l < this.layerSizes.length - 1; l++) {
      const fanIn = this.layerSizes[l];
      const fanOut = this.layerSizes[l + 1];
      const scale =
        this.activation === 'relu' && l < this.layerSizes.length - 2
          ? Math.sqrt(2 / fanIn)
          : Math.sqrt(1.2 / fanIn);

      const layerW: number[][] = [];
      const layerMW: number[][] = [];
      const layerVW: number[][] = [];
      for (let o = 0; o < fanOut; o++) {
        const row: number[] = [];
        for (let i = 0; i < fanIn; i++) {
          row.push(gaussianRandom(rng) * scale);
        }
        layerW.push(row);
        layerMW.push(new Array(fanIn).fill(0));
        layerVW.push(new Array(fanIn).fill(0));
      }
      this.weights.push(layerW);
      this.mW.push(layerMW);
      this.vW.push(layerVW);

      // Positive initial bias for ReLU prevents dead neurons around the origin
      const initB = this.activation === 'relu' && l < this.layerSizes.length - 2 ? 0.25 : 0;
      this.biases.push(new Array(fanOut).fill(initB));
      this.mB.push(new Array(fanOut).fill(0));
      this.vB.push(new Array(fanOut).fill(0));
    }
  }

  clone(): MicroMLP {
    const copy = new MicroMLP({
      layerSizes: this.layerSizes,
      activation: this.activation,
      outputMode: this.outputMode,
    });
    copy.weights = this.weights.map((l) => l.map((r) => [...r]));
    copy.biases = this.biases.map((b) => [...b]);
    copy.mutedNeurons = new Set(this.mutedNeurons);
    copy.epoch = this.epoch;
    return copy;
  }

  setWeight(layerIdx: number, outIdx: number, inIdx: number, value: number): void {
    this.weights[layerIdx][outIdx][inIdx] = value;
  }

  setBias(layerIdx: number, outIdx: number, value: number): void {
    this.biases[layerIdx][outIdx] = value;
  }

  toggleMute(layerIndex: number, neuronIndex: number): void {
    const key = neuronKey(layerIndex, neuronIndex);
    if (this.mutedNeurons.has(key)) {
      this.mutedNeurons.delete(key);
    } else {
      this.mutedNeurons.add(key);
    }
  }

  forward(input: number[], respectMutes = true): ForwardTrace {
    const activations: number[][] = [[...input]];
    const preActivations: number[][] = [];
    const numTransitions = this.weights.length;

    for (let l = 0; l < numTransitions; l++) {
      const prev = activations[l];
      const W = this.weights[l];
      const B = this.biases[l];
      const isOutput = l === numTransitions - 1;
      const z = new Array(W.length);
      const a = new Array(W.length);

      for (let o = 0; o < W.length; o++) {
        let sum = B[o];
        const row = W[o];
        for (let i = 0; i < prev.length; i++) {
          sum += row[i] * prev[i];
        }
        z[o] = sum;
        if (!isOutput) {
          const isMuted = respectMutes && this.mutedNeurons.has(neuronKey(l + 1, o));
          a[o] = isMuted ? 0 : activate(sum, this.activation);
        }
      }

      preActivations.push(z);
      if (isOutput) {
        const probs = this.outputMode === 'binary' ? [sigmoid(z[0])] : softmax(z);
        activations.push(probs);
      } else {
        activations.push(a);
      }
    }

    return {
      preActivations,
      activations,
      probs: activations[activations.length - 1],
    };
  }

  traceSingleExample(input: number[], target: number, respectMutes = false): BackpropTrace {
    const fwd = this.forward(input, respectMutes);
    const numTransitions = this.weights.length;
    const probs = fwd.probs;
    const eps = 1e-12;

    let loss = 0;
    const outputDelta = new Array(probs.length);

    if (this.outputMode === 'binary') {
      const p = Math.min(1 - eps, Math.max(eps, probs[0]));
      loss = -(target * Math.log(p) + (1 - target) * Math.log(1 - p));
      // dL/dz for sigmoid + BCE is simply (p - target)
      outputDelta[0] = probs[0] - target;
    } else {
      const pTarget = Math.min(1 - eps, Math.max(eps, probs[target]));
      loss = -Math.log(pTarget);
      // dL/dz for softmax + CE is (p_k - 1{k==target})
      for (let k = 0; k < probs.length; k++) {
        outputDelta[k] = probs[k] - (k === target ? 1 : 0);
      }
    }

    const nodeDeltas: number[][] = new Array(numTransitions);
    const weightGrads: number[][][] = new Array(numTransitions);
    const biasGrads: number[][] = new Array(numTransitions);

    nodeDeltas[numTransitions - 1] = outputDelta;

    for (let l = numTransitions - 1; l >= 0; l--) {
      const delta = nodeDeltas[l];
      const prevA = fwd.activations[l];
      const wG: number[][] = new Array(delta.length);
      const bG: number[] = new Array(delta.length);

      for (let o = 0; o < delta.length; o++) {
        const d = delta[o];
        bG[o] = d;
        const row = new Array(prevA.length);
        for (let i = 0; i < prevA.length; i++) {
          row[i] = d * prevA[i];
        }
        wG[o] = row;
      }

      weightGrads[l] = wG;
      biasGrads[l] = bG;

      if (l > 0) {
        const prevDelta = new Array(prevA.length).fill(0);
        const W = this.weights[l];
        for (let i = 0; i < prevA.length; i++) {
          const isMuted = respectMutes && this.mutedNeurons.has(neuronKey(l, i));
          if (isMuted) {
            prevDelta[i] = 0;
            continue;
          }
          let sum = 0;
          for (let o = 0; o < delta.length; o++) {
            sum += W[o][i] * delta[o];
          }
          const zPrev = fwd.preActivations[l - 1][i];
          const aPrev = fwd.activations[l][i];
          prevDelta[i] = sum * activateDeriv(zPrev, aPrev, this.activation);
        }
        nodeDeltas[l - 1] = prevDelta;
      }
    }

    return {
      ...fwd,
      target,
      loss,
      nodeDeltas,
      weightGrads,
      biasGrads,
    };
  }

  /** Apply the exact gradients from a single-example BackpropTrace (used in Slow-Mo Backprop) */
  applyTraceUpdate(trace: BackpropTrace, learningRate: number): void {
    for (let l = 0; l < this.weights.length; l++) {
      for (let o = 0; o < this.weights[l].length; o++) {
        this.biases[l][o] -= learningRate * trace.biasGrads[l][o];
        for (let i = 0; i < this.weights[l][o].length; i++) {
          this.weights[l][o][i] -= learningRate * trace.weightGrads[l][o][i];
        }
      }
    }
  }

  evaluate(samples: { x: number[]; y: number }[], respectMutes = true): { loss: number; accuracy: number } {
    if (samples.length === 0) return { loss: 0, accuracy: 0 };
    let totalLoss = 0;
    let correct = 0;
    const eps = 1e-12;

    for (const s of samples) {
      const { probs } = this.forward(s.x, respectMutes);
      if (this.outputMode === 'binary') {
        const p = Math.min(1 - eps, Math.max(eps, probs[0]));
        totalLoss += -(s.y * Math.log(p) + (1 - s.y) * Math.log(1 - p));
        if ((probs[0] >= 0.5 ? 1 : 0) === s.y) correct++;
      } else {
        const pT = Math.min(1 - eps, Math.max(eps, probs[s.y]));
        totalLoss += -Math.log(pT);
        let bestK = 0;
        for (let k = 1; k < probs.length; k++) {
          if (probs[k] > probs[bestK]) bestK = k;
        }
        if (bestK === s.y) correct++;
      }
    }
    return { loss: totalLoss / samples.length, accuracy: correct / samples.length };
  }

  trainEpoch(samples: { x: number[]; y: number }[], opts: TrainOptions): { loss: number; accuracy: number } {
    if (samples.length === 0) return { loss: 0, accuracy: 0 };
    const batchSize = opts.batchSize ?? samples.length;
    const l1 = opts.l1Lambda ?? 0;
    const l2 = opts.l2Lambda ?? 0;
    const optimizer = opts.optimizer ?? 'sgd';

    // Deterministic per-epoch shuffle
    const rng = mulberry32(9973 + this.epoch * 131);
    const indices = samples.map((_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    for (let start = 0; start < indices.length; start += batchSize) {
      const end = Math.min(indices.length, start + batchSize);
      const count = end - start;

      const accW = this.weights.map((l) => l.map((r) => new Array(r.length).fill(0)));
      const accB = this.biases.map((b) => new Array(b.length).fill(0));

      for (let idx = start; idx < end; idx++) {
        const s = samples[indices[idx]];
        const tr = this.traceSingleExample(s.x, s.y, false);
        for (let l = 0; l < this.weights.length; l++) {
          for (let o = 0; o < this.weights[l].length; o++) {
            accB[l][o] += tr.biasGrads[l][o];
            const wRow = accW[l][o];
            const gRow = tr.weightGrads[l][o];
            for (let i = 0; i < wRow.length; i++) {
              wRow[i] += gRow[i];
            }
          }
        }
      }

      if (optimizer === 'adam') {
        this.adamT += 1;
        const beta1 = 0.9;
        const beta2 = 0.999;
        const eps = 1e-8;
        const bc1 = 1 - Math.pow(beta1, this.adamT);
        const bc2 = 1 - Math.pow(beta2, this.adamT);

        for (let l = 0; l < this.weights.length; l++) {
          for (let o = 0; o < this.weights[l].length; o++) {
            const gb = accB[l][o] / count;
            this.mB[l][o] = beta1 * this.mB[l][o] + (1 - beta1) * gb;
            this.vB[l][o] = beta2 * this.vB[l][o] + (1 - beta2) * gb * gb;
            const mbHat = this.mB[l][o] / bc1;
            const vbHat = this.vB[l][o] / bc2;
            this.biases[l][o] -= (opts.learningRate * mbHat) / (Math.sqrt(vbHat) + eps);

            for (let i = 0; i < this.weights[l][o].length; i++) {
              const w = this.weights[l][o][i];
              const gw = accW[l][o][i] / count;
              this.mW[l][o][i] = beta1 * this.mW[l][o][i] + (1 - beta1) * gw;
              this.vW[l][o][i] = beta2 * this.vW[l][o][i] + (1 - beta2) * gw * gw;
              const mwHat = this.mW[l][o][i] / bc1;
              const vwHat = this.vW[l][o][i] / bc2;
              // Decoupled weight decay (AdamW) shrinks unused weights cleanly toward 0
              let nextW = w * (1 - opts.learningRate * l2) - (opts.learningRate * mwHat) / (Math.sqrt(vwHat) + eps);
              // Decoupled proximal L1 shrinkage on input->hidden weights for clean visual concept templates
              if (l === 0 && l1 > 0) {
                const thresh = opts.learningRate * l1;
                nextW = Math.abs(nextW) <= thresh ? 0 : Math.sign(nextW) * (Math.abs(nextW) - thresh);
              }
              this.weights[l][o][i] = nextW;
            }
          }
        }
      } else {
        for (let l = 0; l < this.weights.length; l++) {
          for (let o = 0; o < this.weights[l].length; o++) {
            this.biases[l][o] -= (opts.learningRate * accB[l][o]) / count;
            for (let i = 0; i < this.weights[l][o].length; i++) {
              const w = this.weights[l][o][i];
              const l1Term = l === 0 && l1 > 0 ? l1 * Math.sign(w) : 0;
              const gw = accW[l][o][i] / count + l2 * w + l1Term;
              this.weights[l][o][i] -= opts.learningRate * gw;
            }
          }
        }
      }
    }

    this.epoch += 1;
    return this.evaluate(samples, false);
  }
}
