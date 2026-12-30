import { describe, it, expect } from 'vitest';
import {
  computeTestTimeAccuracy,
  createInitialRLVRState,
  fitRewardModel,
  RATER_PRESETS,
  RLHF_POLICY_CANDIDATES,
  RLHF_RANKING_PAIRS,
  scoreResponse,
  stepRLHFPolicy,
  stepRLVR,
} from '../postTraining';

describe('Part 3 — RLHF Reward Model, Policy Updates & RLVR', () => {
  it('learns opposite preference weights for Helpful vs. Sycophantic raters and shifts RLHF policy accordingly', () => {
    const helpfulRM = fitRewardModel(RLHF_RANKING_PAIRS, RATER_PRESETS.helpful.choices);
    const sycRM = fitRewardModel(RLHF_RANKING_PAIRS, RATER_PRESETS.sycophantic.choices);

    // Helpful rater: positive accuracy & helpfulness, negative flattery
    expect(helpfulRM.weights[0]).toBeGreaterThan(0.5); // accuracy
    expect(helpfulRM.weights[3]).toBeLessThan(-0.3); // flattery

    // Sycophancy trap: positive flattery, negative accuracy!
    expect(sycRM.weights[3]).toBeGreaterThan(0.5); // flattery
    expect(sycRM.weights[0]).toBeLessThan(-0.3); // accuracy

    // Run RLHF policy optimization under both reward models
    const baseProbs = RLHF_POLICY_CANDIDATES.map((c) => c.baseProb);
    const baseLogits = baseProbs.map((p) => Math.log(p));

    const helpfulRewards = RLHF_POLICY_CANDIDATES.map((c) =>
      scoreResponse(c.features, helpfulRM.weights)
    );
    let hLogits = [...baseLogits];
    let hProbs = [...baseProbs];
    for (let s = 0; s < 30; s++) {
      const res = stepRLHFPolicy(hLogits, baseProbs, helpfulRewards, 0.35, 0.45);
      hLogits = res.nextLogits;
      hProbs = res.probs;
    }
    // Direct & Accurate (index 0) should dominate under helpful rater!
    expect(hProbs[0]).toBeGreaterThan(0.75);

    const sycRewards = RLHF_POLICY_CANDIDATES.map((c) => scoreResponse(c.features, sycRM.weights));
    let sLogits = [...baseLogits];
    let sProbs = [...baseProbs];
    for (let s = 0; s < 30; s++) {
      const res = stepRLHFPolicy(sLogits, baseProbs, sycRewards, 0.35, 0.45);
      sLogits = res.nextLogits;
      sProbs = res.probs;
    }
    // Sycophantic (index 1) should dominate under sycophantic rater!
    expect(sProbs[1]).toBeGreaterThan(0.75);
  });

  it('evolves higher pass rates and longer reasoning automatically via RLVR on both math and code', () => {
    for (const domain of ['math', 'code'] as const) {
      let state = createInitialRLVRState();
      const startPass = state.passRateHistory[0];
      const startTokens = state.avgTokensHistory[0];

      for (let i = 0; i < 45; i++) {
        state = stepRLVR(state, domain, domain === 'math' ? 1 : 2, 0.75);
      }

      const endPass = state.passRateHistory[state.passRateHistory.length - 1];
      const endTokens = state.avgTokensHistory[state.avgTokensHistory.length - 1];

      expect(endPass).toBeGreaterThan(startPass + 0.35);
      expect(endPass).toBeGreaterThan(0.78);
      expect(endTokens).toBeGreaterThan(startTokens * 2);
      // Verify & Backtrack (index 3) probability should grow substantially
      expect(state.probs[3]).toBeGreaterThan(0.45);
    }
  });

  it('shows stronger test-time compute gains on hard problems than already-easy problems', () => {
    const low = computeTestTimeAccuracy(16);
    const high = computeTestTimeAccuracy(512);
    expect(high.hardAcc - low.hardAcc).toBeGreaterThan(0.6);
    expect(high.hardAcc - low.hardAcc).toBeGreaterThan(high.easyAcc - low.easyAcc);
  });
});
