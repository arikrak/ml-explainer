import { describe, it, expect } from 'vitest';
import { TinyTransformer } from '../tinyTransformer';
import {
  encodeTokens,
  HELD_OUT_UNSEEN_PROMPTS,
  isUnseenPhrase,
  LLM_VOCAB,
  TRAINING_CORPUS,
  VOCAB_TO_ID,
} from '../llmCorpus';

describe('Part 2 — Tiny Transformer Engine & Unseen Generalization', () => {
  it('matches finite-difference gradients across every parameter matrix', () => {
    const model = new TinyTransformer({ vocabSize: 8, maxSeqLen: 6, dModel: 4, dFF: 6, seed: 7 });
    const batch = [[0, 1, 2, 3, 4], [0, 2, 5, 1, 6]];
    const { grads } = model.computeBatchGradients(batch);
    const eps = 1e-5;

    const checkMatrix = (name: string, mat: number[][], gMat: number[][]) => {
      for (let r = 0; r < Math.min(mat.length, 3); r++) {
        for (let c = 0; c < Math.min(mat[r].length, 3); c++) {
          const orig = mat[r][c];
          mat[r][c] = orig + eps;
          const lp = model.computeBatchGradients(batch).loss;
          mat[r][c] = orig - eps;
          const lm = model.computeBatchGradients(batch).loss;
          mat[r][c] = orig;
          const numGrad = (lp - lm) / (2 * eps);
          expect(gMat[r][c], `${name}[${r}][${c}]`).toBeCloseTo(numGrad, 4);
        }
      }
    };

    checkMatrix('tokEmb', model.tokEmb, grads.tokEmb);
    checkMatrix('posEmb', model.posEmb, grads.posEmb);
    checkMatrix('Wq', model.Wq, grads.Wq);
    checkMatrix('Wk', model.Wk, grads.Wk);
    checkMatrix('Wv', model.Wv, grads.Wv);
    checkMatrix('Wo', model.Wo, grads.Wo);
    checkMatrix('W1', model.W1, grads.W1);
    checkMatrix('W2', model.W2, grads.W2);
    checkMatrix('Wout', model.Wout, grads.Wout);
  });

  it('trains fast and generalizes accurately to held-out UNSEEN phrases while attending to the subject', () => {
    const encodedCorpus = TRAINING_CORPUS.map((s) => encodeTokens(s, true));
    const model = new TinyTransformer({ seed: 42 });

    let finalLoss = 99;
    for (let e = 0; e < 45; e++) {
      finalLoss = model.trainEpoch(encodedCorpus, {
        learningRate: 0.035,
        weightDecay: 0.005,
        batchSize: 16,
      });
    }
    expect(finalLoss).toBeLessThan(0.6);

    // Every held-out test phrase must genuinely NOT appear in the training corpus!
    for (const tc of HELD_OUT_UNSEEN_PROMPTS) {
      expect(isUnseenPhrase(tc.prompt)).toBe(true);
      const ids = encodeTokens(tc.prompt, true);
      const tr = model.forward(ids);
      const lastProbs = tr.probs[tr.probs.length - 1];
      let bestId = 0;
      for (let i = 1; i < lastProbs.length; i++) {
        if (lastProbs[i] > lastProbs[bestId]) bestId = i;
      }
      expect(
        LLM_VOCAB[bestId],
        `Unseen prompt "${tc.prompt.join(' ')}" expected "${tc.expectedWord}"`
      ).toBe(tc.expectedWord);
      expect(lastProbs[VOCAB_TO_ID[tc.expectedWord]]).toBeGreaterThan(0.6);
    }

    // Verify disabling positional encoding hurts confidence / accuracy on order-sensitive prompts!
    const p1 = encodeTokens(['the', 'bird', 'saw', 'the', 'mouse', 'and'], true);
    const withPos = model.forward(p1, { disablePosition: false }).probs.at(-1)![VOCAB_TO_ID['flew']];
    const noPos = model.forward(p1, { disablePosition: true }).probs.at(-1)![VOCAB_TO_ID['flew']];
    expect(withPos).toBeGreaterThan(noPos + 0.15);
  });
});
