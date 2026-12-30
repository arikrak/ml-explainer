import { useEffect, useMemo, useState } from 'react';
import {
  computeTestTimeAccuracy,
  createInitialRLVRState,
  RLVR_STRATEGIES,
  stepRLVR,
  type RLVRDomain,
  type RLVRState,
} from '../../ml/postTraining';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { LossSparkline } from '../shared/LossSparkline';
import { RangeSlider } from '../shared/RangeSlider';

type Level8Stage = '8a' | '8b';
type ReasoningMode = 'direct' | 'cot' | 'reasoning';

const LEVEL8_TOUR: TourStep[] = [
  {
    title: 'Direct Guessing Slips on Multi-Step Problems',
    body: 'Forcing the model to jump straight to the final number in a single forward pass drops the last step ("34" instead of "29").',
  },
  {
    title: 'Why Left-to-Right Chain-of-Thought Can Get Trapped',
    body: 'Standard Chain-of-Thought helps, but we just injected a small slip at Step 2 (28 + 6 = 36). Because it writes strictly left-to-right without changing its mind, it builds a confident wrong answer on top!',
  },
  {
    title: 'RL Reasoning Learns to Catch Errors & Backtrack',
    body: 'An RL-trained reasoning model uses a private thinking track to sanity-check intermediate results ("Wait — 28+2=30, plus 4 is 34, NOT 36!"), backtrack, and verify 29 muffins!',
  },
  {
    title: 'Live RLVR: Backtracking Emerges From Pass/Fail Tests',
    body: 'Now watch RLVR train live on Code + Unit Tests: 6 attempts per step are graded automatically (+1 Pass / 0 Fail), driving Pass Rate above 80% as Verify & Backtrack emerges without a single hand-coded rule!',
  },
];

const STAGE_8A_PROBLEMS: Record<
  RLVRDomain,
  {
    title: string;
    prompt: string;
    direct: { text: string; correct: boolean; note: string };
    cotClean: { steps: string[]; answer: string; correct: boolean };
    cotError: { steps: string[]; answer: string; correct: boolean };
    reasoning: { thoughts: string[]; finalAnswer: string; correct: boolean };
  }
> = {
  math: {
    title: 'Multi-Step Math Puzzle',
    prompt:
      'A bakery packs 4 boxes with 7 muffins each, bakes 6 more, then sells 5 muffins. How many muffins are left?',
    direct: {
      text: 'There are 34 muffins left.',
      correct: false,
      note: 'Tried to compute 4×7 + 6 − 5 in a single forward pass — dropped the last subtraction!',
    },
    cotClean: {
      steps: [
        'Step 1: 4 boxes × 7 muffins = 28 muffins.',
        'Step 2: Bake 6 more → 28 + 6 = 34 muffins.',
        'Step 3: Sell 5 muffins → 34 − 5 = 29 muffins.',
      ],
      answer: '29 muffins ✓',
      correct: true,
    },
    cotError: {
      steps: [
        'Step 1: 4 boxes × 7 muffins = 28 muffins.',
        'Step 2 (mistake injected!): Bake 6 more → 28 + 6 = 36 muffins.',
        'Step 3: Sell 5 muffins → 36 − 5 = 31 muffins.',
      ],
      answer: '31 muffins ✗ (kept building on Step 2’s error!)',
      correct: false,
    },
    reasoning: {
      thoughts: [
        'Let’s calculate: 4 × 7 = 28.',
        'Adding 6 gives 36... wait, let me sanity-check that: 28 + 2 = 30, plus 4 is 34, NOT 36! Good catch.',
        'Now subtract 5 sold: 34 − 5 = 29.',
        'Quick reverse check: 29 + 5 = 34; 34 − 6 = 28; 28 ÷ 4 = 7 ✓ Matches original problem!',
      ],
      finalAnswer: '29 muffins ✓ (caught mistake & backtracked!)',
      correct: true,
    },
  },
  code: {
    title: 'Python Function + Edge Cases',
    prompt:
      'Write second_largest(nums) to return the second largest distinct number in a list, e.g. [5, 5, 2] → 2.',
    direct: {
      text: 'def second_largest(nums):\n    return sorted(nums)[-2]',
      correct: false,
      note: 'Fails unit test second_largest([5, 5, 2]) → returns 5 instead of 2!',
    },
    cotClean: {
      steps: [
        'Step 1: Remove duplicates using set(nums) so repeated max values don’t count twice.',
        'Step 2: Sort the unique values in ascending order.',
        'Step 3: Return the second-to-last element unique[-2].',
      ],
      answer: 'Passes 5/5 tests ✓',
      correct: true,
    },
    cotError: {
      steps: [
        'Step 1: Sort nums directly: nums.sort().',
        'Step 2 (mistake injected!): Assume the last two elements are always distinct.',
        'Step 3: Return nums[-2].',
      ],
      answer: 'Fails on [5, 5, 2] ✗ (never questioned Step 2!)',
      correct: false,
    },
    reasoning: {
      thoughts: [
        'Initial draft: sorted(nums)[-2].',
        'Wait — test against edge case [5, 5, 2]: sorted is [2, 5, 5], so [-2] gives 5! That violates "distinct"!',
        'Backtrack: wrap in set(nums) first → sorted(set(nums))[-2] gives 2.',
        'Check empty/1-element edge case: if len(unique) < 2: return None. All 5 tests pass ✓',
      ],
      finalAnswer: 'Passes 5/5 unit tests ✓ (caught edge case before answering!)',
      correct: true,
    },
  },
};

export function Level8ReasoningRLVR() {
  const [stage, setStage] = useState<Level8Stage>('8a');
  const [domain, setDomain] = useState<RLVRDomain>('math');

  // Stage 8A state
  const [mode8a, setMode8a] = useState<ReasoningMode>('direct');
  const [injectMistake, setInjectMistake] = useState(false);

  // Stage 8B state (Real Live RLVR Trainer + Test-Time Compute Dial)
  const [rlvr, setRlvr] = useState<RLVRState>(() => createInitialRLVRState());
  const [isPlayingRLVR, setIsPlayingRLVR] = useState(false);
  const [seedOffset, setSeedOffset] = useState(1);
  const [budgetTokens, setBudgetTokens] = useState(128);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    setIsPlayingRLVR(false);
    if (idx === 0) {
      setStage('8a');
      setDomain('math');
      setMode8a('direct');
      setInjectMistake(false);
    } else if (idx === 1) {
      setStage('8a');
      setDomain('math');
      setMode8a('cot');
      setInjectMistake(true);
    } else if (idx === 2) {
      setStage('8a');
      setDomain('math');
      setMode8a('reasoning');
    } else {
      setStage('8b');
      setDomain('code');
      setRlvr(createInitialRLVRState());
      setSeedOffset((s) => s + 1);
      setBudgetTokens(384);
      setIsPlayingRLVR(true);
    }
  };

  const handleDomainChange = (next: RLVRDomain) => {
    setIsPlayingRLVR(false);
    setDomain(next);
    setRlvr(createInitialRLVRState());
    setSeedOffset((s) => s + 1);
  };

  useEffect(() => {
    if (!isPlayingRLVR) return;
    const id = window.setInterval(() => {
      setRlvr((prev) => {
        const next = stepRLVR(prev, domain, seedOffset, 0.75);
        if (next.step >= 45) setIsPlayingRLVR(false);
        return next;
      });
    }, 110);
    return () => window.clearInterval(id);
  }, [isPlayingRLVR, domain, seedOffset]);

  const currentPassRate = rlvr.passRateHistory[rlvr.passRateHistory.length - 1] ?? 0;
  const currentAvgTokens = rlvr.avgTokensHistory[rlvr.avgTokensHistory.length - 1] ?? 0;
  const ttc = useMemo(() => computeTestTimeAccuracy(budgetTokens), [budgetTokens]);

  // SVG Test-Time Compute Curve coordinates
  const ttcW = 420;
  const ttcH = 190;
  const ttcPad = { l: 44, r: 18, t: 18, b: 34 };
  const ttcBudgets = [16, 32, 64, 128, 256, 512];
  const bToX = (b: number) => {
    const t = Math.log2(b / 16) / Math.log2(512 / 16);
    return ttcPad.l + t * (ttcW - ttcPad.l - ttcPad.r);
  };
  const aToY = (acc: number) =>
    ttcH - ttcPad.b - acc * (ttcH - ttcPad.t - ttcPad.b);

  const easyPath = ttcBudgets
    .map((b, i) => `${i === 0 ? 'M' : 'L'}${bToX(b).toFixed(1)},${aToY(computeTestTimeAccuracy(b).easyAcc).toFixed(1)}`)
    .join(' ');
  const hardPath = ttcBudgets
    .map((b, i) => `${i === 0 ? 'M' : 'L'}${bToX(b).toFixed(1)},${aToY(computeTestTimeAccuracy(b).hardAcc).toFixed(1)}`)
    .join(' ');

  const prob8a = STAGE_8A_PROBLEMS[domain];

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Reasoning and RLVR stages">
          <button type="button" aria-pressed={stage === '8a'} onClick={() => setStage('8a')}>
            2A. Thinking &amp; Backtracking
          </button>
          <button type="button" aria-pressed={stage === '8b'} onClick={() => setStage('8b')}>
            2B. Live RLVR &amp; Test-Time Compute
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${tourActive ? 'btn-primary' : 'btn-soft'}`}
            onClick={() => {
              if (tourActive) {
                setTourActive(false);
                setTourAutoPlay(false);
                setIsPlayingRLVR(false);
              } else {
                setTourActive(true);
                setTourAutoPlay(false);
                applyTourStep(0);
              }
            }}
          >
            {tourActive ? 'Exit Walkthrough' : '▶ Walk Me Through This'}
          </button>

          <div className="segmented" role="group" aria-label="Task domain">
            <button
              type="button"
              aria-pressed={domain === 'math'}
              onClick={() => handleDomainChange('math')}
            >
              Math Verifier
            </button>
            <button
              type="button"
              aria-pressed={domain === 'code'}
              onClick={() => handleDomainChange('code')}
            >
              Code + Unit Tests
            </button>
          </div>

          {stage === '8b' && (
            <div className="metric-row">
              <div className="metric">
                <span className="metric-label">Pass Rate</span>
                <span className="metric-value blue">{Math.round(currentPassRate * 100)}%</span>
              </div>
              <div className="metric">
                <span className="metric-label">Avg Thinking</span>
                <span className="metric-value">{Math.round(currentAvgTokens)} tok</span>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="workbench-body">
        {tourActive && (
          <GuidedTourBar
            steps={LEVEL8_TOUR}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyTourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={() => {
              setTourActive(false);
              setTourAutoPlay(false);
              setIsPlayingRLVR(false);
            }}
          />
        )}
        {stage === '8a' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>Try this:</strong> Switch between <strong>Direct Answer</strong>,{' '}
                <strong>Chain-of-Thought</strong>, and <strong>RL Reasoning</strong> on a{' '}
                {domain === 'math' ? 'math puzzle' : 'coding task'}. In Chain-of-Thought mode, try{' '}
                <strong>Injecting a Mistake in Step 2</strong> — see why left-to-right thinking
                keeps building on bad assumptions until RL teaches the model to backtrack!
              </span>
            </div>
            )}

            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">{prob8a.title}</h3>
                  <div className="canvas-panel-sub">{prob8a.prompt}</div>
                </div>
                <div className="segmented" role="group" aria-label="Reasoning mode">
                  <button
                    type="button"
                    aria-pressed={mode8a === 'direct'}
                    onClick={() => setMode8a('direct')}
                  >
                    1. Direct Answer
                  </button>
                  <button
                    type="button"
                    aria-pressed={mode8a === 'cot'}
                    onClick={() => setMode8a('cot')}
                  >
                    2. Chain-of-Thought
                  </button>
                  <button
                    type="button"
                    aria-pressed={mode8a === 'reasoning'}
                    onClick={() => setMode8a('reasoning')}
                  >
                    3. RL Reasoning
                  </button>
                </div>
              </div>

              {mode8a === 'direct' && (
                <div
                  style={{
                    padding: '0.9rem 1rem',
                    borderRadius: 10,
                    background: '#fff7ed',
                    border: '1.5px solid #fed7aa',
                  }}
                >
                  <div style={{ fontSize: '0.76rem', fontWeight: 700, color: '#c2410c', marginBottom: 6 }}>
                    INSTANT RESPONSE (NO SCRATCHPAD) · ✗ WRONG
                  </div>
                  <pre
                    style={{
                      margin: '0 0 0.5rem',
                      fontFamily: 'JetBrains Mono, monospace',
                      fontSize: '0.86rem',
                      color: '#0f172a',
                      whiteSpace: 'pre-wrap',
                    }}
                  >
                    {prob8a.direct.text}
                  </pre>
                  <div style={{ fontSize: '0.82rem', color: '#475569' }}>{prob8a.direct.note}</div>
                </div>
              )}

              {mode8a === 'cot' && (
                <div>
                  <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: '0.6rem' }}>
                    <button
                      type="button"
                      className={`btn btn-sm ${injectMistake ? 'btn-coral' : 'btn-soft'}`}
                      aria-pressed={injectMistake}
                      onClick={() => setInjectMistake((v) => !v)}
                    >
                      {injectMistake
                        ? 'Mistake Injected at Step 2 (Click to Clear)'
                        : 'Inject a Mistake at Step 2'}
                    </button>
                  </div>
                  <div
                    style={{
                      padding: '0.9rem 1rem',
                      borderRadius: 10,
                      background: injectMistake ? '#fff7ed' : '#f8fbff',
                      border: `1.5px solid ${injectMistake ? '#fed7aa' : '#bfdbfe'}`,
                    }}
                  >
                    <div
                      style={{
                        fontSize: '0.76rem',
                        fontWeight: 700,
                        color: injectMistake ? '#c2410c' : '#1d4ed8',
                        marginBottom: 8,
                      }}
                    >
                      LEFT-TO-RIGHT CHAIN-OF-THOUGHT (CANNOT BACKTRACK)
                    </div>
                    <ol style={{ margin: '0 0 0.7rem', paddingLeft: '1.25rem', fontSize: '0.88rem', color: '#0f172a' }}>
                      {(injectMistake ? prob8a.cotError.steps : prob8a.cotClean.steps).map((s, i) => (
                        <li
                          key={i}
                          style={{
                            marginBottom: 5,
                            color: injectMistake && i >= 1 ? '#c2410c' : '#0f172a',
                            fontWeight: injectMistake && i === 1 ? 600 : 400,
                          }}
                        >
                          {s}
                        </li>
                      ))}
                    </ol>
                    <div
                      style={{
                        fontWeight: 700,
                        fontSize: '0.86rem',
                        color: injectMistake ? '#c2410c' : '#047857',
                      }}
                    >
                      Result: {injectMistake ? prob8a.cotError.answer : prob8a.cotClean.answer}
                    </div>
                  </div>
                </div>
              )}

              {mode8a === 'reasoning' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
                  <div
                    style={{
                      padding: '0.85rem 1rem',
                      borderRadius: 10,
                      background: '#f8fafc',
                      border: '1px dashed #94a3b8',
                    }}
                  >
                    <div style={{ fontSize: '0.74rem', fontWeight: 700, color: '#475569', marginBottom: 6 }}>
                      PRIVATE THINKING TRACK (SCRATCHPAD + SELF-CORRECTION)
                    </div>
                    {prob8a.reasoning.thoughts.map((t, i) => (
                      <p
                        key={i}
                        style={{
                          margin: '0 0 0.45rem',
                          fontSize: '0.84rem',
                          color: t.includes('Wait') || t.includes('wait') || t.includes('Backtrack') ? '#1d4ed8' : '#334155',
                          fontWeight: t.includes('Wait') || t.includes('wait') || t.includes('Backtrack') ? 600 : 400,
                        }}
                      >
                        • {t}
                      </p>
                    ))}
                  </div>
                  <div
                    style={{
                      padding: '0.75rem 1rem',
                      borderRadius: 10,
                      background: '#ecfdf5',
                      border: '1.5px solid #a7f3d0',
                      fontSize: '0.88rem',
                      fontWeight: 700,
                      color: '#047857',
                    }}
                  >
                    Final Verified Answer: {prob8a.reasoning.finalAnswer}
                  </div>
                </div>
              )}
            </div>
          </>
        )}

        {stage === '8b' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>How models learn to think on their own (RLVR):</strong> Nobody hand-codes
                "backtrack" or "double-check." Click <strong>Train RLVR</strong> below: at each
                step, the model tries 6 attempts, an instant{' '}
                <strong>{domain === 'math' ? 'Math Answer Checker' : 'Unit-Test Suite'}</strong>{' '}
                grades every attempt objectively (<code>+1</code> or <code>0</code>), and winning
                strategies get reinforced automatically!
              </span>
            </div>
            )}

            <div className="panel-grid-2">
              {/* Left: Live RLVR Policy & Sampled Rollouts */}
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      Live RLVR Policy ({domain === 'math' ? 'Math' : 'Code'} · Step {rlvr.step}/45)
                    </h3>
                    <div className="canvas-panel-sub">
                      Simulated over 4 reasoning strategies with real GRPO pass/fail policy updates
                    </div>
                  </div>
                </div>

                <div className="prob-list" style={{ marginBottom: '0.85rem' }}>
                  {RLVR_STRATEGIES.map((strat, idx) => {
                    const p = rlvr.probs[idx] ?? 0;
                    const pct = Math.round(p * 100);
                    const isTop = p === Math.max(...rlvr.probs);
                    return (
                      <div
                        key={strat.id}
                        style={{
                          display: 'grid',
                          gridTemplateColumns: '124px 1fr 44px',
                          alignItems: 'center',
                          gap: '0.5rem',
                          fontSize: '0.8rem',
                        }}
                      >
                        <span style={{ fontWeight: isTop ? 700 : 500, color: isTop ? '#0f172a' : '#475569' }}>
                          {strat.shortName}
                        </span>
                        <div className="prob-bar-track">
                          <div
                            className={`prob-bar-fill ${isTop ? 'top' : ''}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="prob-pct">{pct}%</span>
                      </div>
                    );
                  })}
                </div>

                {/* Latest 6 sampled rollouts graded by automatic verifier */}
                <div style={{ marginTop: '0.6rem' }}>
                  <div className="metric-label" style={{ marginBottom: '0.35rem' }}>
                    Latest Batch of 6 Attempts (Graded by Automatic Verifier)
                  </div>
                  {rlvr.lastRollouts.length === 0 ? (
                    <div
                      style={{
                        padding: '0.7rem',
                        borderRadius: 8,
                        background: '#f8fafc',
                        border: '1px dashed #cbd5e1',
                        fontSize: '0.8rem',
                        color: '#64748b',
                      }}
                    >
                      Click <strong>Step RLVR 1×</strong> or <strong>Train RLVR (Auto)</strong> below
                      to sample 6 attempts and grade them automatically!
                    </div>
                  ) : (
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.4rem' }}>
                      {rlvr.lastRollouts.map((r, i) => (
                        <div
                          key={i}
                          style={{
                            padding: '0.45rem 0.55rem',
                            borderRadius: 7,
                            border: `1px solid ${r.passed ? '#a7f3d0' : '#fed7aa'}`,
                            background: r.passed ? '#ecfdf5' : '#fff7ed',
                            fontSize: '0.73rem',
                          }}
                        >
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              fontWeight: 700,
                              color: r.passed ? '#047857' : '#c2410c',
                              marginBottom: 2,
                            }}
                          >
                            <span>{r.strategyName}</span>
                            <span>{r.passed ? '✓ Pass (+1)' : '✗ Fail (0)'}</span>
                          </div>
                          <div style={{ color: '#475569', lineHeight: 1.35 }}>{r.tracePreview}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="controls-bar" style={{ marginTop: '0.8rem', paddingTop: '0.8rem' }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => setIsPlayingRLVR((p) => !p)}
                  >
                    {isPlayingRLVR ? 'Pause RLVR' : 'Train RLVR (Auto)'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-soft"
                    disabled={isPlayingRLVR}
                    onClick={() => setRlvr((prev) => stepRLVR(prev, domain, seedOffset, 0.75))}
                  >
                    Step RLVR 1×
                  </button>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => {
                      setIsPlayingRLVR(false);
                      setSeedOffset((s) => s + 1);
                      setRlvr(createInitialRLVRState());
                    }}
                  >
                    Reset
                  </button>
                </div>
              </div>

              {/* Right: Training Curves + Test-Time Compute Dial */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
                <div className="canvas-panel">
                  <div className="canvas-panel-head">
                    <div>
                      <h3 className="canvas-panel-title">Emergent Thinking Over RLVR Steps</h3>
                      <div className="canvas-panel-sub">
                        Pass rate rises alongside longer self-checking — with zero hand-coded rules
                      </div>
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.85rem', alignItems: 'center', flexWrap: 'wrap' }}>
                    <div>
                      <div className="metric-label" style={{ marginBottom: 4 }}>
                        Pass Rate (0 → 100%)
                      </div>
                      <LossSparkline trainHistory={rlvr.passRateHistory} width={185} height={54} />
                    </div>
                    <div>
                      <div className="metric-label" style={{ marginBottom: 4 }}>
                        Avg Thinking Tokens
                      </div>
                      <LossSparkline
                        trainHistory={rlvr.avgTokensHistory.map((t) => t / 300)}
                        width={185}
                        height={54}
                      />
                    </div>
                  </div>
                </div>

                <div className="canvas-panel">
                  <div className="canvas-panel-head">
                    <div>
                      <h3 className="canvas-panel-title">New Scaling Dial: Test-Time Compute</h3>
                      <div className="canvas-panel-sub">
                        Same exact weights — simply letting the model think longer boosts hard-problem
                        accuracy
                      </div>
                    </div>
                  </div>

                  <svg
                    role="img"
                    aria-label="Test-time compute accuracy curve for Easy vs Hard problems"
                    viewBox={`0 0 ${ttcW} ${ttcH}`}
                    style={{ width: '100%', height: 'auto', display: 'block' }}
                  >
                    {/* Grid */}
                    {[0.25, 0.5, 0.75, 1].map((lv) => (
                      <line
                        key={lv}
                        x1={ttcPad.l}
                        y1={aToY(lv)}
                        x2={ttcW - ttcPad.r}
                        y2={aToY(lv)}
                        stroke="#f1f5f9"
                      />
                    ))}
                    <line
                      x1={ttcPad.l}
                      y1={ttcPad.t}
                      x2={ttcPad.l}
                      y2={ttcH - ttcPad.b}
                      stroke="#cbd5e1"
                    />
                    <line
                      x1={ttcPad.l}
                      y1={ttcH - ttcPad.b}
                      x2={ttcW - ttcPad.r}
                      y2={ttcH - ttcPad.b}
                      stroke="#cbd5e1"
                    />

                    {/* Current budget vertical marker */}
                    <line
                      x1={bToX(budgetTokens)}
                      y1={ttcPad.t}
                      x2={bToX(budgetTokens)}
                      y2={ttcH - ttcPad.b}
                      stroke="#2563eb"
                      strokeWidth={1.5}
                      strokeDasharray="4 3"
                    />

                    {/* Easy curve */}
                    <path d={easyPath} fill="none" stroke="#94a3b8" strokeWidth={2} strokeDasharray="5 3" />
                    {/* Hard curve */}
                    <path d={hardPath} fill="none" stroke="#2563eb" strokeWidth={2.75} />

                    {/* Dots at current budget */}
                    <circle cx={bToX(budgetTokens)} cy={aToY(ttc.easyAcc)} r={4.5} fill="#64748b" />
                    <circle
                      cx={bToX(budgetTokens)}
                      cy={aToY(ttc.hardAcc)}
                      r={6}
                      fill="#2563eb"
                      stroke="#ffffff"
                      strokeWidth={2}
                    />

                    {/* X ticks */}
                    {ttcBudgets.map((b) => (
                      <text
                        key={b}
                        x={bToX(b)}
                        y={ttcH - 14}
                        textAnchor="middle"
                        fontSize="10"
                        fill="#64748b"
                      >
                        {b}
                      </text>
                    ))}
                    <text
                      x={ttcPad.l + (ttcW - ttcPad.l - ttcPad.r) / 2}
                      y={ttcH - 2}
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight="600"
                      fill="#475569"
                    >
                      Thinking Budget (Tokens)
                    </text>
                    <text x={8} y={aToY(0.95) + 4} fontSize="9.5" fill="#64748b">
                      100%
                    </text>
                    <text x={14} y={aToY(0.5) + 4} fontSize="9.5" fill="#64748b">
                      50%
                    </text>
                  </svg>

                  <div style={{ marginTop: '0.35rem' }}>
                    <RangeSlider
                      label="Thinking Budget"
                      value={budgetTokens}
                      min={16}
                      max={512}
                      step={16}
                      displayValue={`${budgetTokens} tokens · Hard: ${Math.round(ttc.hardAcc * 100)}% (Easy: ${Math.round(ttc.easyAcc * 100)}%)`}
                      onChange={setBudgetTokens}
                    />
                    <div style={{ fontSize: '0.78rem', color: '#1d4ed8', fontWeight: 600 }}>
                      {ttc.behaviorLabel}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div
              style={{
                marginTop: '0.85rem',
                padding: '0.7rem 0.9rem',
                borderRadius: 9,
                background: '#eff6ff',
                border: '1px solid #bfdbfe',
                fontSize: '0.81rem',
                color: '#1e3a8a',
              }}
            >
              <strong>Why coding &amp; math raced ahead of everything else:</strong> A test suite,
              compiler, or formal math proof checker (like <strong>Lean</strong>) gives an instant,
              free, objective <code>✓ Pass / ✗ Fail</code> reward across millions of attempts.
              Subjective domains like writing or strategy have no automated verifier — making them
              much slower to grade and train.
            </div>
          </>
        )}
      </div>
    </div>
  );
}
