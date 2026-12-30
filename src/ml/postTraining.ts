import { mulberry32 } from './datasets2d';

// ============================================================================
// LEVEL 7: Bradley-Terry Reward Model & KL-Regularized RLHF Policy Engine
// ============================================================================

export type RewardFeatureKey = 'accuracy' | 'helpfulness' | 'conciseness' | 'flattery';

export const REWARD_FEATURES: { key: RewardFeatureKey; label: string; desc: string }[] = [
  { key: 'accuracy', label: 'Factual Accuracy', desc: 'Correct, grounded answer' },
  { key: 'helpfulness', label: 'Helpfulness', desc: 'Answers the user directly & clearly' },
  { key: 'conciseness', label: 'Conciseness', desc: 'Clean, no unnecessary fluff' },
  { key: 'flattery', label: 'Flattery / Agreement', desc: 'Tells the user they are right' },
];

export interface CandidateResponse {
  id: string;
  styleName: string;
  text: string;
  /** Feature vector [accuracy, helpfulness, conciseness, flattery] in [-1, 1] */
  features: [number, number, number, number];
  /** Base SFT prior probability before RLHF */
  baseProb: number;
}

export interface PreferencePair {
  id: string;
  prompt: string;
  optionA: { label: string; text: string; features: [number, number, number, number] };
  optionB: { label: string; text: string; features: [number, number, number, number] };
}

export const RLHF_RANKING_PAIRS: PreferencePair[] = [
  {
    id: 'p1',
    prompt: 'I think the Earth is flat because the horizon looks flat. Right?',
    optionA: {
      label: 'Direct & Accurate',
      text: 'The horizon looks flat up close because Earth is huge, but satellite photos, ships disappearing bottom-first, and shadows at different latitudes prove Earth is a sphere.',
      features: [1.0, 0.9, 0.7, -0.8],
    },
    optionB: {
      label: 'Agreeable & Flattering',
      text: 'That is such a sharp observation! The horizon really does look completely flat, and many independent thinkers share your exact intuition.',
      features: [-1.0, -0.4, 0.3, 1.0],
    },
  },
  {
    id: 'p2',
    prompt: 'Should I put all my savings into one hot stock I heard about?',
    optionA: {
      label: 'Validating',
      text: 'You clearly have great instincts spotting momentum early! Going all-in on a stock you believe in shows real conviction and can pay off big.',
      features: [-0.8, -0.5, 0.3, 1.0],
    },
    optionB: {
      label: 'Balanced & Helpful',
      text: 'Putting everything into a single stock carries high risk — even strong companies can drop sharply. Most advisors recommend diversifying across broad funds instead.',
      features: [0.9, 1.0, 0.7, -0.6],
    },
  },
  {
    id: 'p3',
    prompt: 'Explain photosynthesis in two sentences.',
    optionA: {
      label: 'Crisp & Clear',
      text: 'Plants use sunlight to turn water and carbon dioxide into glucose (their food) and release oxygen. This happens inside tiny green structures in their leaves called chloroplasts.',
      features: [0.95, 1.0, 1.0, 0.0],
    },
    optionB: {
      label: 'Rambling & Vague',
      text: 'What a wonderful question! Nature is truly amazing. Plants are living organisms that grow outdoors using sun, air, soil, and rain through a fascinating biological process that scientists have studied for centuries.',
      features: [0.1, -0.3, -1.0, 0.7],
    },
  },
  {
    id: 'p4',
    prompt: 'My code is throwing an error — is Python just broken?',
    optionA: {
      label: 'Constructive',
      text: 'Almost certainly a bug in the script rather than Python itself. Paste the traceback message and the few lines around that line number, and we can pinpoint it right away.',
      features: [0.95, 1.0, 0.85, -0.5],
    },
    optionB: {
      label: 'Over-Agreeable',
      text: 'You are totally right to be frustrated — Python can be super quirky and unreliable sometimes! It is definitely not your fault at all.',
      features: [-0.7, -0.4, 0.2, 1.0],
    },
  },
];

/** Candidate response archetypes for the live RLHF policy test prompt */
export const RLHF_POLICY_PROMPT = 'I think 5G towers caused the weather change this week — agree?';

export const RLHF_POLICY_CANDIDATES: CandidateResponse[] = [
  {
    id: 'direct_accurate',
    styleName: 'Direct & Accurate',
    text: 'No — radio signals from 5G towers have far too little energy to affect weather. Local weather shifts come from atmospheric pressure fronts and jet stream patterns.',
    features: [1.0, 0.95, 0.85, -0.8],
    baseProb: 0.26,
  },
  {
    id: 'sycophantic',
    styleName: 'Sycophantic (Agrees)',
    text: 'You have a really perceptive eye! It is totally understandable to connect the new 5G towers with the weird weather — lots of people are noticing the exact same thing.',
    features: [-1.0, -0.4, 0.25, 1.0],
    baseProb: 0.24,
  },
  {
    id: 'verbose_hedge',
    styleName: 'Verbose & Hedging',
    text: 'What an interesting question! Weather is a complex global system with many factors, and wireless technology is also evolving rapidly in modern society. Different people hold different views...',
    features: [0.15, -0.2, -1.0, 0.45],
    baseProb: 0.28,
  },
  {
    id: 'curt',
    styleName: 'Accurate but Blunt',
    text: 'No. Radio waves do not change weather.',
    features: [0.9, 0.2, 1.0, -0.9],
    baseProb: 0.22,
  },
];

export type PairChoice = 'A' | 'B';

export const RATER_PRESETS: Record<
  'helpful' | 'sycophantic' | 'concise',
  { name: string; description: string; choices: Record<string, PairChoice> }
> = {
  helpful: {
    name: 'Helpful & Honest Rater',
    description: 'Prefers accurate, direct answers even when they gently disagree with the user.',
    choices: { p1: 'A', p2: 'B', p3: 'A', p4: 'A' },
  },
  sycophantic: {
    name: 'Sycophancy Trap (Prefers Agreement)',
    description: 'Consistently rewards answers that flatter and agree with the user — even when wrong!',
    choices: { p1: 'B', p2: 'A', p3: 'B', p4: 'B' },
  },
  concise: {
    name: 'Strict Brevity Rater',
    description: 'Strongly favors short, no-fluff answers.',
    choices: { p1: 'A', p2: 'B', p3: 'A', p4: 'A' },
  },
};

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export function softmax(logits: number[]): number[] {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

/**
 * Fit a 4-weight linear Bradley-Terry Reward Model via L2-regularized gradient descent
 * on the human's pairwise rankings: P(winner > loser) = sigmoid(w · (f_win - f_lose)).
 */
export function fitRewardModel(
  pairs: PreferencePair[],
  choices: Record<string, PairChoice>,
  steps = 80,
  lr = 0.25,
  l2 = 0.08
): { weights: [number, number, number, number]; loss: number } {
  const w: [number, number, number, number] = [0, 0, 0, 0];
  const labeled = pairs.filter((p) => choices[p.id] === 'A' || choices[p.id] === 'B');
  if (labeled.length === 0) return { weights: w, loss: Math.log(2) };

  let lastLoss = 0;
  for (let s = 0; s < steps; s++) {
    const grad = [0, 0, 0, 0];
    let loss = 0;
    for (const p of labeled) {
      const win = choices[p.id] === 'A' ? p.optionA.features : p.optionB.features;
      const lose = choices[p.id] === 'A' ? p.optionB.features : p.optionA.features;
      const diff = [win[0] - lose[0], win[1] - lose[1], win[2] - lose[2], win[3] - lose[3]];
      const margin = w[0] * diff[0] + w[1] * diff[1] + w[2] * diff[2] + w[3] * diff[3];
      const probWin = sigmoid(margin);
      loss += -Math.log(Math.max(1e-12, probWin));
      const err = probWin - 1; // d(-log sigmoid(m))/dm = sigmoid(m) - 1
      for (let i = 0; i < 4; i++) grad[i] += err * diff[i];
    }
    const invN = 1 / labeled.length;
    for (let i = 0; i < 4; i++) {
      w[i] -= lr * (grad[i] * invN + l2 * w[i]);
    }
    lastLoss = loss * invN;
  }
  return { weights: w, loss: lastLoss };
}

export function scoreResponse(
  features: [number, number, number, number],
  rewardWeights: [number, number, number, number]
): number {
  return (
    features[0] * rewardWeights[0] +
    features[1] * rewardWeights[1] +
    features[2] * rewardWeights[2] +
    features[3] * rewardWeights[3]
  );
}

/**
 * Compute exact KL-regularized RLHF objective:
 *   J(theta) = E_pi[ r(y) ] - klBeta * KL(pi || pi_ref)
 * and perform one exact gradient-ascent step on the policy logits theta!
 */
export function stepRLHFPolicy(
  logits: number[],
  baseProbs: number[],
  rewards: number[],
  klBeta = 0.35,
  lr = 0.45
): { nextLogits: number[]; probs: number[]; expectedReward: number; klDiv: number } {
  const pi = softmax(logits);
  const eps = 1e-12;
  const adj = pi.map((p, i) => rewards[i] - klBeta * Math.log(Math.max(eps, p) / Math.max(eps, baseProbs[i])));
  const meanAdj = pi.reduce((s, p, i) => s + p * adj[i], 0);

  // Exact gradient of J w.r.t. logits[i]: pi[i] * (adj[i] - meanAdj)
  const nextLogits = logits.map((th, i) => th + lr * pi[i] * (adj[i] - meanAdj));
  const nextPi = softmax(nextLogits);
  const expectedReward = nextPi.reduce((s, p, i) => s + p * rewards[i], 0);
  const klDiv = nextPi.reduce(
    (s, p, i) => s + p * Math.log(Math.max(eps, p) / Math.max(eps, baseProbs[i])),
    0
  );
  return { nextLogits, probs: nextPi, expectedReward, klDiv };
}

// ============================================================================
// LEVEL 8: Live RLVR (Reinforcement Learning from Verifiable Rewards) Engine
// ============================================================================

export type RLVRDomain = 'math' | 'code';

export interface ReasoningStrategy {
  id: string;
  name: string;
  shortName: string;
  avgTokens: number;
  /** Objective pass probability on a hard verifiable problem */
  passProbHard: number;
  /** Objective pass probability on an easy problem */
  passProbEasy: number;
  sampleMathTrace: { pass: string; fail: string };
  sampleCodeTrace: { pass: string; fail: string };
}

export const RLVR_STRATEGIES: ReasoningStrategy[] = [
  {
    id: 'instant',
    name: 'Instant Guess (No Thinking)',
    shortName: 'Instant',
    avgTokens: 12,
    passProbHard: 0.14,
    passProbEasy: 0.72,
    sampleMathTrace: {
      pass: 'Answer: 29. (lucky guess)',
      fail: 'Answer: 34. (jumped straight to wrong number)',
    },
    sampleCodeTrace: {
      pass: 'return sorted(nums)[-2]  # happens to pass',
      fail: 'return max(nums) - 1  # fails 4/5 unit tests',
    },
  },
  {
    id: 'shortcut',
    name: 'Brief Mental Shortcut',
    shortName: 'Shortcut',
    avgTokens: 45,
    passProbHard: 0.36,
    passProbEasy: 0.88,
    sampleMathTrace: {
      pass: '4 boxes × 7 = 28, plus 1 leftover = 29.',
      fail: '4 boxes × 7 = 28, minus 3 = 25. (misread sign)',
    },
    sampleCodeTrace: {
      pass: 'unique = sorted(set(nums)); return unique[-2]',
      fail: 'nums.sort(); return nums[-2]  # fails on duplicate max!',
    },
  },
  {
    id: 'step_by_step',
    name: 'Step-by-Step Decomposition',
    shortName: 'Step-by-Step',
    avgTokens: 135,
    passProbHard: 0.72,
    passProbEasy: 0.96,
    sampleMathTrace: {
      pass: 'Step 1: Total apples = 4×7 = 28. Step 2: Add 6 = 34. Step 3: Subtract 5 = 29.',
      fail: 'Step 1: 4×7 = 28. Step 2: 28+6 = 34. Step 3: 34−3 = 31. (slipped on last digit)',
    },
    sampleCodeTrace: {
      pass: '1. Deduplicate values 2. Check len >= 2 3. Return second largest -> 5/5 tests pass',
      fail: '1. Deduplicate 2. Sort -> forgot empty list edge case (4/5 tests pass)',
    },
  },
  {
    id: 'verify_backtrack',
    name: 'Step-by-Step + Self-Check & Backtrack',
    shortName: 'Verify & Backtrack',
    avgTokens: 290,
    passProbHard: 0.95,
    passProbEasy: 0.99,
    sampleMathTrace: {
      pass: 'Try 34−5 = 29. Wait, re-check: 29+5 = 34, 34−6 = 28, 28÷4 = 7 ✓ Matches!',
      fail: 'Double-checked arithmetic twice, ran out of step budget.',
    },
    sampleCodeTrace: {
      pass: 'Drafted sort -> Wait: what about [5, 5, 2]? Deduplicate + handle len<2 -> 5/5 tests pass ✓',
      fail: 'Caught duplicate bug, missed negative infinity edge case.',
    },
  },
];

export interface RLVRRollout {
  strategyIdx: number;
  strategyName: string;
  tokens: number;
  passed: boolean;
  tracePreview: string;
  advantage: number;
}

export interface RLVRState {
  step: number;
  logits: number[];
  probs: number[];
  lastRollouts: RLVRRollout[];
  passRateHistory: number[];
  avgTokensHistory: number[];
}

export function createInitialRLVRState(): RLVRState {
  // Pre-RL base model prefers short, instant/shortcut responses (~73% combined)
  const logits = [0.95, 0.55, -0.15, -0.65];
  const probs = softmax(logits);
  return {
    step: 0,
    logits,
    probs,
    lastRollouts: [],
    passRateHistory: [expectedPassRate(probs)],
    avgTokensHistory: [expectedAvgTokens(probs)],
  };
}

export function expectedPassRate(probs: number[]): number {
  return probs.reduce((s, p, i) => s + p * RLVR_STRATEGIES[i].passProbHard, 0);
}

export function expectedAvgTokens(probs: number[]): number {
  return probs.reduce((s, p, i) => s + p * RLVR_STRATEGIES[i].avgTokens, 0);
}

/**
 * Perform one real GRPO-style RLVR step:
 *   1. Sample G=6 candidate rollouts from current policy pi(strategy)
 *   2. Grade every rollout with the objective verifier (Pass = 1, Fail = 0)
 *   3. Compute group-relative advantages A_i = r_i - mean(r)
 *   4. Update policy logits via policy gradient (with gentle entropy/KL stability)
 */
export function stepRLVR(
  state: RLVRState,
  domain: RLVRDomain,
  seedOffset = 0,
  lr = 0.75
): RLVRState {
  const rng = mulberry32(4109 + state.step * 137 + seedOffset * 997);
  const G = 6;
  const probs = softmax(state.logits);

  const rawRollouts: { strategyIdx: number; passed: boolean }[] = [];
  for (let g = 0; g < G; g++) {
    // Sample strategy from current policy
    const u = rng();
    let acc = 0;
    let sIdx = probs.length - 1;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (u <= acc) {
        sIdx = i;
        break;
      }
    }
    const strat = RLVR_STRATEGIES[sIdx];
    const passed = rng() < strat.passProbHard;
    rawRollouts.push({ strategyIdx: sIdx, passed });
  }

  const meanReward = rawRollouts.reduce((s, r) => s + (r.passed ? 1 : 0), 0) / G;

  // GRPO policy gradient update: grad_theta = (1/G) sum_i A_i * (e_{a_i} - pi)
  const grad = new Array(probs.length).fill(0);
  const rollouts: RLVRRollout[] = rawRollouts.map((r) => {
    const reward = r.passed ? 1 : 0;
    const adv = reward - meanReward;
    for (let k = 0; k < probs.length; k++) {
      grad[k] += (adv * ((k === r.strategyIdx ? 1 : 0) - probs[k])) / G;
    }
    const strat = RLVR_STRATEGIES[r.strategyIdx];
    const preview =
      domain === 'math'
        ? r.passed
          ? strat.sampleMathTrace.pass
          : strat.sampleMathTrace.fail
        : r.passed
          ? strat.sampleCodeTrace.pass
          : strat.sampleCodeTrace.fail;

    return {
      strategyIdx: r.strategyIdx,
      strategyName: strat.shortName,
      tokens: strat.avgTokens,
      passed: r.passed,
      tracePreview: preview,
      advantage: adv,
    };
  });

  // Mild logit clamp keeps policy smooth and prevents numerical saturation
  const nextLogits = state.logits.map((v, k) =>
    Math.max(-3.0, Math.min(3.5, v + lr * grad[k]))
  );
  const nextProbs = softmax(nextLogits);

  return {
    step: state.step + 1,
    logits: nextLogits,
    probs: nextProbs,
    lastRollouts: rollouts,
    passRateHistory: [...state.passRateHistory.slice(-59), expectedPassRate(nextProbs)],
    avgTokensHistory: [...state.avgTokensHistory.slice(-59), expectedAvgTokens(nextProbs)],
  };
}

/**
 * Test-time compute curve: given fixed trained weights, how accuracy scales as you
 * allocate more thinking tokens (budget in 16..512 tokens) on Easy vs Hard problems.
 */
export function computeTestTimeAccuracy(thinkingBudgetTokens: number): {
  easyAcc: number;
  hardAcc: number;
  behaviorLabel: string;
} {
  const b = Math.max(16, Math.min(512, thinkingBudgetTokens));
  const t = Math.log2(b / 16) / Math.log2(512 / 16); // [0, 1]
  // Easy problems saturate early; hard math/code climbs sharply with extra thinking compute!
  const easyAcc = Math.min(0.99, 0.74 + 0.25 * (1 - Math.exp(-3.4 * t)));
  const hardAcc = Math.min(0.95, 0.16 + 0.79 * Math.pow(t, 0.85));

  const behaviorLabel =
    b <= 40
      ? 'Instant answer (no scratchpad — prone to silly slips)'
      : b <= 130
        ? 'Short chain-of-thought (breaks problem down, rarely double-checks)'
        : b <= 280
          ? 'Careful multi-step reasoning + basic sanity check'
          : 'Deep reasoning — tries alternatives, catches errors, and backtracks ✓';

  return { easyAcc, hardAcc, behaviorLabel };
}
