import { mulberry32, gaussianRandom } from './datasets2d';
import { LLM_VOCAB } from './llmCorpus';

export interface TinyTransformerConfig {
  vocabSize?: number;
  maxSeqLen?: number;
  dModel?: number;
  dFF?: number;
  seed?: number;
}

export interface TransformerForwardTrace {
  tokenIds: number[];
  /** Post-embedding input vectors X[t][d] (token + optional position) */
  xIn: number[][];
  /** Queries Q[t][d], Keys K[t][d], Values V[t][d] (kept cleanly for future Q/K/V inspector!) */
  Q: number[][];
  K: number[][];
  V: number[][];
  /** Causal self-attention weights attn[t][s] for s <= t (0 for s > t) */
  attn: number[][];
  /** Attention context output before Wo: ctx[t][d] */
  ctx: number[][];
  /** Post-attention residual: h1[t][d] */
  h1: number[][];
  /** Feed-forward hidden pre-ReLU zFF[t][f] and post-ReLU aFF[t][f] */
  zFF: number[][];
  aFF: number[][];
  /** Final hidden state h2[t][d] */
  h2: number[][];
  /** Logits[t][v] and Softmax probabilities probs[t][v] predicting the next token after position t */
  logits: number[][];
  probs: number[][];
}

function softmaxVec(logits: number[], temperature = 1): number[] {
  const invT = 1 / Math.max(0.05, temperature);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] * invT;
    if (v > max) max = v;
  }
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] * invT - max);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < exps.length; i++) exps[i] /= sum;
  return exps;
}

function zeros2D(rows: number, cols: number): number[][] {
  return Array.from({ length: rows }, () => new Array(cols).fill(0));
}

function randMatrix(rows: number, cols: number, scale: number, rng: () => number): number[][] {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => gaussianRandom(rng) * scale)
  );
}

/**
 * Pure-TypeScript, zero-dependency, 100% real Decoder-Only Tiny Transformer:
 *   Token Embedding + Positional Embedding
 *   -> Single-Head Causal Self-Attention (Q, K, V, Wo) + Residual
 *   -> Position-wise ReLU Feed-Forward MLP (W1, b1, W2, b2) + Residual
 *   -> Unembedding Projection (Wout, bout) -> Softmax Next-Token Probabilities
 *
 * Includes exact analytical backpropagation + AdamW optimizer so it trains live
 * in the browser in ~2 seconds and passes finite-difference gradient checks!
 */
export class TinyTransformer {
  readonly vocabSize: number;
  readonly maxSeqLen: number;
  readonly dModel: number;
  readonly dFF: number;

  // Learnable parameters
  tokEmb!: number[][]; // [V, D]
  posEmb!: number[][]; // [T, D]
  Wq!: number[][]; // [D, D]
  Wk!: number[][]; // [D, D]
  Wv!: number[][]; // [D, D]
  Wo!: number[][]; // [D, D]
  W1!: number[][]; // [F, D]
  b1!: number[]; // [F]
  W2!: number[][]; // [D, F]
  b2!: number[]; // [D]
  Wout!: number[][]; // [V, D]
  bout!: number[]; // [V]

  epoch = 0;
  private adamT = 0;
  private mMap = new Map<string, number[][]>();
  private vMap = new Map<string, number[][]>();

  constructor(cfg: TinyTransformerConfig = {}) {
    this.vocabSize = cfg.vocabSize ?? LLM_VOCAB.length;
    this.maxSeqLen = cfg.maxSeqLen ?? 12;
    this.dModel = cfg.dModel ?? 14;
    this.dFF = cfg.dFF ?? 28;
    this.reset(cfg.seed ?? 42);
  }

  reset(seed = 42): void {
    const rng = mulberry32(seed);
    const D = this.dModel;
    const F = this.dFF;
    const V = this.vocabSize;
    const T = this.maxSeqLen;

    this.tokEmb = randMatrix(V, D, 0.35, rng);
    this.posEmb = randMatrix(T, D, 0.25, rng);
    const attScale = Math.sqrt(1 / D);
    this.Wq = randMatrix(D, D, attScale, rng);
    this.Wk = randMatrix(D, D, attScale, rng);
    this.Wv = randMatrix(D, D, attScale, rng);
    this.Wo = randMatrix(D, D, attScale * 0.7, rng);

    this.W1 = randMatrix(F, D, Math.sqrt(2 / D), rng);
    this.b1 = new Array(F).fill(0.05);
    this.W2 = randMatrix(D, F, Math.sqrt(1 / F) * 0.7, rng);
    this.b2 = new Array(D).fill(0);

    this.Wout = randMatrix(V, D, Math.sqrt(1 / D), rng);
    this.bout = new Array(V).fill(0);

    this.epoch = 0;
    this.adamT = 0;
    this.mMap.clear();
    this.vMap.clear();
  }

  forward(
    tokenIds: number[],
    options: { disablePosition?: boolean; temperature?: number } = {}
  ): TransformerForwardTrace {
    const seqLen = Math.min(tokenIds.length, this.maxSeqLen);
    const ids = tokenIds.slice(0, seqLen);
    const D = this.dModel;
    const F = this.dFF;
    const V = this.vocabSize;
    const invSqrtD = 1 / Math.sqrt(D);
    const disablePos = options.disablePosition ?? false;
    const temp = options.temperature ?? 1;

    // 1. Token + Positional Embeddings
    const xIn = zeros2D(seqLen, D);
    for (let t = 0; t < seqLen; t++) {
      const te = this.tokEmb[ids[t]];
      const pe = this.posEmb[t];
      for (let d = 0; d < D; d++) {
        xIn[t][d] = disablePos ? te[d] : te[d] + pe[d];
      }
    }

    // 2. Q, K, V projections
    const Q = zeros2D(seqLen, D);
    const K = zeros2D(seqLen, D);
    const Vm = zeros2D(seqLen, D);
    for (let t = 0; t < seqLen; t++) {
      const x = xIn[t];
      for (let o = 0; o < D; o++) {
        let sq = 0;
        let sk = 0;
        let sv = 0;
        const rq = this.Wq[o];
        const rk = this.Wk[o];
        const rv = this.Wv[o];
        for (let i = 0; i < D; i++) {
          sq += rq[i] * x[i];
          sk += rk[i] * x[i];
          sv += rv[i] * x[i];
        }
        Q[t][o] = sq;
        K[t][o] = sk;
        Vm[t][o] = sv;
      }
    }

    // 3. Causal Self-Attention
    const attn = zeros2D(seqLen, seqLen);
    const ctx = zeros2D(seqLen, D);
    for (let t = 0; t < seqLen; t++) {
      const scores = new Array(t + 1);
      let maxS = -Infinity;
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let d = 0; d < D; d++) dot += Q[t][d] * K[s][d];
        const sc = dot * invSqrtD;
        scores[s] = sc;
        if (sc > maxS) maxS = sc;
      }
      let sumExp = 0;
      for (let s = 0; s <= t; s++) {
        const e = Math.exp(scores[s] - maxS);
        attn[t][s] = e;
        sumExp += e;
      }
      for (let s = 0; s <= t; s++) {
        attn[t][s] /= sumExp;
        const a = attn[t][s];
        for (let d = 0; d < D; d++) {
          ctx[t][d] += a * Vm[s][d];
        }
      }
    }

    // 4. Output attention projection + Residual -> h1
    const h1 = zeros2D(seqLen, D);
    for (let t = 0; t < seqLen; t++) {
      for (let o = 0; o < D; o++) {
        let sum = 0;
        const row = this.Wo[o];
        for (let i = 0; i < D; i++) sum += row[i] * ctx[t][i];
        h1[t][o] = xIn[t][o] + sum;
      }
    }

    // 5. Feed-Forward MLP (ReLU) + Residual -> h2
    const zFF = zeros2D(seqLen, F);
    const aFF = zeros2D(seqLen, F);
    const h2 = zeros2D(seqLen, D);
    for (let t = 0; t < seqLen; t++) {
      for (let f = 0; f < F; f++) {
        let sum = this.b1[f];
        const row = this.W1[f];
        for (let d = 0; d < D; d++) sum += row[d] * h1[t][d];
        zFF[t][f] = sum;
        aFF[t][f] = sum > 0 ? sum : 0;
      }
      for (let d = 0; d < D; d++) {
        let sum = this.b2[d];
        const row = this.W2[d];
        for (let f = 0; f < F; f++) sum += row[f] * aFF[t][f];
        h2[t][d] = h1[t][d] + sum;
      }
    }

    // 6. Output logits & softmax probabilities
    const logits = zeros2D(seqLen, V);
    const probs = zeros2D(seqLen, V);
    for (let t = 0; t < seqLen; t++) {
      for (let v = 0; v < V; v++) {
        let sum = this.bout[v];
        const row = this.Wout[v];
        for (let d = 0; d < D; d++) sum += row[d] * h2[t][d];
        logits[t][v] = sum;
      }
      probs[t] = softmaxVec(logits[t], temp);
    }

    return { tokenIds: ids, xIn, Q, K, V: Vm, attn, ctx, h1, zFF, aFF, h2, logits, probs };
  }

  /** Compute exact analytical loss and parameter gradients for a batch of token sequences */
  computeBatchGradients(sequences: number[][]): {
    loss: number;
    grads: Record<string, number[][]>;
  } {
    const D = this.dModel;
    const F = this.dFF;
    const V = this.vocabSize;
    const Tmax = this.maxSeqLen;
    const invSqrtD = 1 / Math.sqrt(D);

    const gTokEmb = zeros2D(V, D);
    const gPosEmb = zeros2D(Tmax, D);
    const gWq = zeros2D(D, D);
    const gWk = zeros2D(D, D);
    const gWv = zeros2D(D, D);
    const gWo = zeros2D(D, D);
    const gW1 = zeros2D(F, D);
    const gb1 = zeros2D(1, F);
    const gW2 = zeros2D(D, F);
    const gb2 = zeros2D(1, D);
    const gWout = zeros2D(V, D);
    const gbout = zeros2D(1, V);

    let totalLoss = 0;
    let totalPredictions = 0;
    const eps = 1e-12;

    for (const seq of sequences) {
      if (seq.length < 2) continue;
      const inputs = seq.slice(0, Math.min(seq.length - 1, Tmax));
      const targets = seq.slice(1, inputs.length + 1);
      const T = inputs.length;
      const tr = this.forward(inputs);

      // Step 6 backward: Cross-entropy + Softmax -> dH2, gWout, gbout
      const dH2 = zeros2D(T, D);
      for (let t = 0; t < T; t++) {
        const y = targets[t];
        const p = tr.probs[t];
        totalLoss += -Math.log(Math.max(eps, p[y]));
        totalPredictions += 1;

        for (let v = 0; v < V; v++) {
          const dLogit = p[v] - (v === y ? 1 : 0);
          gbout[0][v] += dLogit;
          const wRow = this.Wout[v];
          const gRow = gWout[v];
          const h2t = tr.h2[t];
          for (let d = 0; d < D; d++) {
            gRow[d] += dLogit * h2t[d];
            dH2[t][d] += dLogit * wRow[d];
          }
        }
      }

      // Step 5 backward: MLP + Residual -> dH1
      const dH1 = zeros2D(T, D);
      for (let t = 0; t < T; t++) {
        // Residual branch
        for (let d = 0; d < D; d++) dH1[t][d] = dH2[t][d];

        const dAFF = new Array(F).fill(0);
        for (let d = 0; d < D; d++) {
          const dh = dH2[t][d];
          gb2[0][d] += dh;
          const w2Row = this.W2[d];
          const g2Row = gW2[d];
          for (let f = 0; f < F; f++) {
            g2Row[f] += dh * tr.aFF[t][f];
            dAFF[f] += dh * w2Row[f];
          }
        }

        for (let f = 0; f < F; f++) {
          const dz = tr.zFF[t][f] > 0 ? dAFF[f] : 0;
          if (dz === 0) continue;
          gb1[0][f] += dz;
          const w1Row = this.W1[f];
          const g1Row = gW1[f];
          for (let d = 0; d < D; d++) {
            g1Row[d] += dz * tr.h1[t][d];
            dH1[t][d] += dz * w1Row[d];
          }
        }
      }

      // Step 4 backward: Attention Wo + Residual -> dXIn, dCtx
      const dXIn = zeros2D(T, D);
      const dCtx = zeros2D(T, D);
      for (let t = 0; t < T; t++) {
        for (let d = 0; d < D; d++) dXIn[t][d] = dH1[t][d];
        for (let o = 0; o < D; o++) {
          const dh = dH1[t][o];
          const woRow = this.Wo[o];
          const goRow = gWo[o];
          for (let i = 0; i < D; i++) {
            goRow[i] += dh * tr.ctx[t][i];
            dCtx[t][i] += dh * woRow[i];
          }
        }
      }

      // Step 3 backward: Causal Self-Attention -> dQ, dK, dV
      const dQ = zeros2D(T, D);
      const dK = zeros2D(T, D);
      const dV = zeros2D(T, D);
      for (let t = 0; t < T; t++) {
        const dAttn = new Array(t + 1).fill(0);
        for (let s = 0; s <= t; s++) {
          const a = tr.attn[t][s];
          let dotDA = 0;
          for (let d = 0; d < D; d++) {
            dV[s][d] += a * dCtx[t][d];
            dotDA += dCtx[t][d] * tr.V[s][d];
          }
          dAttn[s] = dotDA;
        }
        // Softmax Jacobian: dScore[s] = attn[t][s] * (dAttn[s] - sum_j attn[t][j]*dAttn[j])
        let weightedSum = 0;
        for (let s = 0; s <= t; s++) weightedSum += tr.attn[t][s] * dAttn[s];
        for (let s = 0; s <= t; s++) {
          const dScore = tr.attn[t][s] * (dAttn[s] - weightedSum) * invSqrtD;
          for (let d = 0; d < D; d++) {
            dQ[t][d] += dScore * tr.K[s][d];
            dK[s][d] += dScore * tr.Q[t][d];
          }
        }
      }

      // Step 2 backward: Q, K, V linear layers -> dXIn, gWq, gWk, gWv
      for (let t = 0; t < T; t++) {
        const x = tr.xIn[t];
        for (let o = 0; o < D; o++) {
          const dq = dQ[t][o];
          const dk = dK[t][o];
          const dv = dV[t][o];
          for (let i = 0; i < D; i++) {
            gWq[o][i] += dq * x[i];
            gWk[o][i] += dk * x[i];
            gWv[o][i] += dv * x[i];
            dXIn[t][i] += dq * this.Wq[o][i] + dk * this.Wk[o][i] + dv * this.Wv[o][i];
          }
        }
      }

      // Step 1 backward: Token + Position Embeddings
      for (let t = 0; t < T; t++) {
        const tok = inputs[t];
        for (let d = 0; d < D; d++) {
          gTokEmb[tok][d] += dXIn[t][d];
          gPosEmb[t][d] += dXIn[t][d];
        }
      }
    }

    const invN = totalPredictions > 0 ? 1 / totalPredictions : 1;
    const scaleAll = (m: number[][]) => {
      for (let r = 0; r < m.length; r++) {
        for (let c = 0; c < m[r].length; c++) m[r][c] *= invN;
      }
      return m;
    };

    return {
      loss: totalLoss * invN,
      grads: {
        tokEmb: scaleAll(gTokEmb),
        posEmb: scaleAll(gPosEmb),
        Wq: scaleAll(gWq),
        Wk: scaleAll(gWk),
        Wv: scaleAll(gWv),
        Wo: scaleAll(gWo),
        W1: scaleAll(gW1),
        b1: scaleAll(gb1),
        W2: scaleAll(gW2),
        b2: scaleAll(gb2),
        Wout: scaleAll(gWout),
        bout: scaleAll(gbout),
      },
    };
  }

  private applyAdamW(
    key: string,
    param: number[][],
    grad: number[][],
    lr: number,
    weightDecay: number
  ): void {
    const rows = param.length;
    const cols = param[0].length;
    let m = this.mMap.get(key);
    let v = this.vMap.get(key);
    if (!m || !v) {
      m = zeros2D(rows, cols);
      v = zeros2D(rows, cols);
      this.mMap.set(key, m);
      this.vMap.set(key, v);
    }
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.adamT);
    const bc2 = 1 - Math.pow(beta2, this.adamT);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const g = grad[r][c];
        m[r][c] = beta1 * m[r][c] + (1 - beta1) * g;
        v[r][c] = beta2 * v[r][c] + (1 - beta2) * g * g;
        const mHat = m[r][c] / bc1;
        const vHat = v[r][c] / bc2;
        param[r][c] = param[r][c] * (1 - lr * weightDecay) - (lr * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }

  trainEpoch(
    sequences: number[][],
    opts: { learningRate?: number; weightDecay?: number; batchSize?: number } = {}
  ): number {
    const lr = opts.learningRate ?? 0.035;
    const wd = opts.weightDecay ?? 0.005;
    const batchSize = opts.batchSize ?? 16;

    const rng = mulberry32(5003 + this.epoch * 97);
    const order = sequences.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    let lossSum = 0;
    let batches = 0;
    for (let start = 0; start < order.length; start += batchSize) {
      const batch = order.slice(start, start + batchSize).map((idx) => sequences[idx]);
      const { loss, grads } = this.computeBatchGradients(batch);
      lossSum += loss;
      batches += 1;

      this.adamT += 1;
      this.applyAdamW('tokEmb', this.tokEmb, grads.tokEmb, lr, wd);
      this.applyAdamW('posEmb', this.posEmb, grads.posEmb, lr, wd);
      this.applyAdamW('Wq', this.Wq, grads.Wq, lr, wd);
      this.applyAdamW('Wk', this.Wk, grads.Wk, lr, wd);
      this.applyAdamW('Wv', this.Wv, grads.Wv, lr, wd);
      this.applyAdamW('Wo', this.Wo, grads.Wo, lr, wd);
      this.applyAdamW('W1', this.W1, grads.W1, lr, wd);
      this.applyAdamW('b1', [this.b1], grads.b1, lr, 0);
      this.applyAdamW('W2', this.W2, grads.W2, lr, wd);
      this.applyAdamW('b2', [this.b2], grads.b2, lr, 0);
      this.applyAdamW('Wout', this.Wout, grads.Wout, lr, wd);
      this.applyAdamW('bout', [this.bout], grads.bout, lr, 0);
    }

    this.epoch += 1;
    return batches > 0 ? lossSum / batches : 0;
  }

  /** Project learned output word embeddings (Wout, excluding <BOS>) onto 2 principal axes via power iteration */
  projectEmbeddings2D(): { word: string; id: number; x: number; y: number }[] {
    const ids = Array.from({ length: this.vocabSize - 1 }, (_, i) => i + 1);
    const D = this.dModel;
    const embSource = this.Wout;
    const mean = new Array(D).fill(0);
    for (const id of ids) {
      for (let d = 0; d < D; d++) mean[d] += embSource[id][d] / ids.length;
    }
    const centered = ids.map((id) => embSource[id].map((v, d) => v - mean[d]));

    // Covariance matrix C = X^T X
    const cov = zeros2D(D, D);
    for (const row of centered) {
      for (let i = 0; i < D; i++) {
        for (let j = 0; j < D; j++) cov[i][j] += row[i] * row[j];
      }
    }

    const powerIter = (mat: number[][], initSeed: number): number[] => {
      const rng = mulberry32(initSeed);
      let v = Array.from({ length: D }, () => rng() - 0.5);
      for (let iter = 0; iter < 40; iter++) {
        const next = new Array(D).fill(0);
        for (let i = 0; i < D; i++) {
          let s = 0;
          for (let j = 0; j < D; j++) s += mat[i][j] * v[j];
          next[i] = s;
        }
        const norm = Math.hypot(...next) || 1;
        v = next.map((x) => x / norm);
      }
      return v;
    };

    const pc1 = powerIter(cov, 11);
    // Deflate covariance for PC2
    const cov2 = cov.map((row) => [...row]);
    let lambda1 = 0;
    for (let i = 0; i < D; i++) {
      let s = 0;
      for (let j = 0; j < D; j++) s += cov[i][j] * pc1[j];
      lambda1 += pc1[i] * s;
    }
    for (let i = 0; i < D; i++) {
      for (let j = 0; j < D; j++) cov2[i][j] -= lambda1 * pc1[i] * pc1[j];
    }
    const pc2 = powerIter(cov2, 29);

    const rawCoords = centered.map((row) => ({
      x: row.reduce((s, v, d) => s + v * pc1[d], 0),
      y: row.reduce((s, v, d) => s + v * pc2[d], 0),
    }));

    const maxAbs = Math.max(
      0.1,
      ...rawCoords.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y)))
    );

    return ids.map((id, i) => ({
      word: LLM_VOCAB[id],
      id,
      x: rawCoords[i].x / maxAbs,
      y: rawCoords[i].y / maxAbs,
    }));
  }

  /** Cosine similarity between two learned output word embeddings */
  cosineSimilarity(idA: number, idB: number): number {
    const a = this.Wout[idA];
    const b = this.Wout[idB];
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let d = 0; d < this.dModel; d++) {
      dot += a[d] * b[d];
      na += a[d] * a[d];
      nb += b[d] * b[d];
    }
    const denom = Math.sqrt(na * nb);
    return denom > 1e-8 ? dot / denom : 0;
  }
}
