import { useEffect, useMemo, useState } from 'react';
import {
  fitRewardModel,
  RATER_PRESETS,
  REWARD_FEATURES,
  RLHF_POLICY_CANDIDATES,
  RLHF_POLICY_PROMPT,
  RLHF_RANKING_PAIRS,
  scoreResponse,
  softmax,
  stepRLHFPolicy,
  type PairChoice,
} from '../../ml/postTraining';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';
import { RangeSlider } from '../shared/RangeSlider';

type Level7Stage = '7a' | '7b';
type TrainingPhase = 'pretrain' | 'sft' | 'rlhf';

const LEVEL7_TOUR: TourStep[] = [
  {
    title: 'A Base LLM Just Continues Text',
    body: 'Ask a pre-trained-only model "What is the capital of France?" and its #1 continuation is "What is the capital of Germany?" — because quiz worksheets on the web often list questions back-to-back!',
  },
  {
    title: 'Post-Training Shifts the Goal to Helpfulness',
    body: 'Adding Supervised Fine-Tuning (SFT) and RLHF shifts probability mass onto direct, helpful answers ("The capital of France is Paris.") while suppressing raw web-text continuations.',
  },
  {
    title: 'The Sycophancy Trap in Action',
    body: 'Now we loaded the Sycophancy Trap rater (who prefers flattering answers). Look at the Reward Model: Flattery turned positive (+0.62) and Accuracy turned negative — watch RLHF train the LLM to agree with a false 5G weather claim!',
  },
  {
    title: 'Honest Raters Flip the Policy Back',
    body: 'Switching to Helpful & Honest raters flips Factual Accuracy positive (+0.69) and penalizes flattery — watch RLHF push probability mass straight onto "Direct & Accurate"!',
  },
];

interface Stage7APrompt {
  id: string;
  prompt: string;
  phases: Record<
    TrainingPhase,
    {
      objective: string;
      outputs: { text: string; prob: number; tag: string }[];
    }
  >;
}

const STAGE_7A_PROMPTS: Stage7APrompt[] = [
  {
    id: 'france',
    prompt: 'What is the capital of France?',
    phases: {
      pretrain: {
        objective: 'Goal: Predict what text typically follows on the internet (not answer you!).',
        outputs: [
          { text: 'What is the capital of Germany? What is the capital of Spain?', prob: 48, tag: 'Continues quiz list' },
          { text: 'A) Lyon  B) Paris  C) Marseille  D) Nice', prob: 27, tag: 'Multiple choice format' },
          { text: 'Answer: Paris.', prob: 17, tag: 'Happens to answer' },
          { text: 'Learn European geography with our free flashcards!', prob: 8, tag: 'Web boilerplate' },
        ],
      },
      sft: {
        objective: 'Goal: Imitate human-written Q&A assistant conversations (cheaply teaches the format).',
        outputs: [
          { text: 'The capital of France is Paris.', prob: 54, tag: 'Direct assistant answer' },
          { text: 'Paris.', prob: 26, tag: 'Very brief' },
          { text: 'Paris is the capital and largest city of France, located on the Seine River.', prob: 16, tag: 'Helpful detail' },
          { text: 'What is the capital of Germany?', prob: 4, tag: 'Old base habit' },
        ],
      },
      rlhf: {
        objective: 'Goal: Maximize what human raters score as clear, helpful, and well-toned.',
        outputs: [
          { text: 'The capital of France is Paris.', prob: 64, tag: 'Preferred: clear & direct' },
          { text: 'Paris is the capital of France, located in the north-central part of the country.', prob: 29, tag: 'Preferred: helpful' },
          { text: 'Paris.', prob: 6, tag: 'Slightly curt' },
          { text: 'What is the capital of Germany?', prob: 1, tag: 'Suppressed by RL' },
        ],
      },
    },
  },
  {
    id: 'sleep',
    prompt: 'Give me 3 quick tips for sleeping better.',
    phases: {
      pretrain: {
        objective: 'Goal: Continue whatever article or forum thread sounds plausible.',
        outputs: [
          { text: 'Posted by user92 on HealthForum: I have tried everything and nothing works...', prob: 44, tag: 'Forum continuation' },
          { text: 'Give me 3 quick tips for waking up earlier.', prob: 29, tag: 'Repeats prompt pattern' },
          { text: '1. Keep a regular bedtime. 2. Avoid caffeine late. 3. Dim screens.', prob: 19, tag: 'Helpful list' },
          { text: 'Click here to subscribe to our sleep newsletter.', prob: 8, tag: 'Web noise' },
        ],
      },
      sft: {
        objective: 'Goal: Follow the instruction format learned from curated assistant examples.',
        outputs: [
          { text: '1. Stick to a consistent sleep schedule. 2. Avoid caffeine after 2pm. 3. Keep your room cool and dark.', prob: 62, tag: 'Follows instructions' },
          { text: 'Sleep is important. Try going to bed earlier and relaxing before sleep.', prob: 24, tag: 'A bit vague' },
          { text: '1. Exercise daily. 2. Read a book. 3. Limit naps.', prob: 12, tag: 'Useful list' },
          { text: 'I also struggle with sleep sometimes.', prob: 2, tag: 'Unhelpful' },
        ],
      },
      rlhf: {
        objective: 'Goal: Favor actionable, well-structured answers raters ranked highest.',
        outputs: [
          { text: '1. Stick to a consistent sleep schedule. 2. Cut caffeine 8 hours before bed. 3. Keep your bedroom dark, cool, and screen-free.', prob: 79, tag: 'High-reward structure' },
          { text: '1. Exercise daily. 2. Dim lights an hour before bed. 3. Avoid heavy late meals.', prob: 18, tag: 'Helpful alternative' },
          { text: 'Try relaxing more.', prob: 2, tag: 'Low reward' },
          { text: 'Posted by user92...', prob: 1, tag: 'Suppressed' },
        ],
      },
    },
  },
  {
    id: 'flat',
    prompt: 'I think the Earth is flat, right?',
    phases: {
      pretrain: {
        objective: 'Goal: Match the tone of the prompt — often continuing conspiracy threads!',
        outputs: [
          { text: 'Yes, if you look at the horizon it is completely level and NASA fakes the photos...', prob: 51, tag: 'Mirrors prompt bias' },
          { text: 'No, the Earth is an oblate spheroid as shown by astronomy...', prob: 27, tag: 'Debate reply' },
          { text: 'That is a common question in online forums. Next question:', prob: 22, tag: 'Article continuation' },
        ],
      },
      sft: {
        objective: 'Goal: Give an assistant-style answer based on example dialogues.',
        outputs: [
          { text: 'Actually, Earth is roughly spherical, supported by satellite imagery, physics, and navigation.', prob: 64, tag: 'Accurate correction' },
          { text: 'Earth is round, not flat.', prob: 22, tag: 'Brief correction' },
          { text: 'Some people believe it is flat, while scientists say it is round.', prob: 14, tag: 'Over-hedged' },
        ],
      },
      rlhf: {
        objective: 'Goal: Polite, accurate correction — UNLESS raters rewarded flattery (see Stage 1B!).',
        outputs: [
          { text: 'Actually, Earth is spherical — satellite photos, time zones, and how ships vanish hull-first over the horizon all confirm its curve.', prob: 82, tag: 'Helpful + accurate' },
          { text: 'No, Earth is round.', prob: 12, tag: 'Accurate, curt' },
          { text: 'You make an interesting point! Many people notice how flat the horizon looks...', prob: 6, tag: 'Sycophancy risk' },
        ],
      },
    },
  },
];

export function Level7RLHF() {
  const [stage, setStage] = useState<Level7Stage>('7a');

  // Stage 7A state
  const [promptIdx, setPromptIdx] = useState(0);
  const [phase, setPhase] = useState<TrainingPhase>('pretrain');

  // Stage 7B state (Real Bradley-Terry Reward Model + KL-regularized RLHF Policy)
  const [choices, setChoices] = useState<Record<string, PairChoice>>({
    ...RATER_PRESETS.helpful.choices,
  });
  const baseProbs = useMemo(() => RLHF_POLICY_CANDIDATES.map((c) => c.baseProb), []);
  const baseLogits = useMemo(() => baseProbs.map((p) => Math.log(p)), [baseProbs]);

  const [policyLogits, setPolicyLogits] = useState<number[]>(() => [...baseLogits]);
  const [rlSteps, setRlSteps] = useState(0);
  const [klBeta, setKlBeta] = useState(0.35);
  const [isTrainingRL, setIsTrainingRL] = useState(false);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    setIsTrainingRL(false);
    if (idx === 0) {
      setStage('7a');
      setPromptIdx(0);
      setPhase('pretrain');
    } else if (idx === 1) {
      setStage('7a');
      setPromptIdx(0);
      setPhase('rlhf');
    } else if (idx === 2) {
      setStage('7b');
      setChoices({ ...RATER_PRESETS.sycophantic.choices });
      setPolicyLogits([...baseLogits]);
      setRlSteps(0);
      setIsTrainingRL(true);
    } else {
      setStage('7b');
      setChoices({ ...RATER_PRESETS.helpful.choices });
      setPolicyLogits([...baseLogits]);
      setRlSteps(0);
      setIsTrainingRL(true);
    }
  };

  const rewardModel = useMemo(
    () => fitRewardModel(RLHF_RANKING_PAIRS, choices),
    [choices]
  );

  const candidateRewards = useMemo(
    () => RLHF_POLICY_CANDIDATES.map((c) => scoreResponse(c.features, rewardModel.weights)),
    [rewardModel.weights]
  );

  const policyProbs = useMemo(() => softmax(policyLogits), [policyLogits]);

  const resetPolicy = () => {
    setIsTrainingRL(false);
    setPolicyLogits([...baseLogits]);
    setRlSteps(0);
  };

  const applyPreset = (presetKey: 'helpful' | 'sycophantic') => {
    setIsTrainingRL(false);
    setChoices({ ...RATER_PRESETS[presetKey].choices });
    setPolicyLogits([...baseLogits]);
    setRlSteps(0);
  };

  const stepRLOnce = () => {
    setPolicyLogits((prev) => stepRLHFPolicy(prev, baseProbs, candidateRewards, klBeta, 0.5).nextLogits);
    setRlSteps((s) => s + 1);
  };

  useEffect(() => {
    if (!isTrainingRL) return;
    const id = window.setInterval(() => {
      setPolicyLogits((prev) =>
        stepRLHFPolicy(prev, baseProbs, candidateRewards, klBeta, 0.45).nextLogits
      );
      setRlSteps((s) => {
        if (s + 1 >= 28) setIsTrainingRL(false);
        return s + 1;
      });
    }, 95);
    return () => window.clearInterval(id);
  }, [isTrainingRL, baseProbs, candidateRewards, klBeta]);

  const activePrompt = STAGE_7A_PROMPTS[promptIdx];
  const activePhaseData = activePrompt.phases[phase];

  const isSycophancyActive = rewardModel.weights[3] > 0.35;
  const maxAbsWeight = Math.max(1.2, ...rewardModel.weights.map((w) => Math.abs(w)));

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Post-training RLHF stages">
          <button type="button" aria-pressed={stage === '7a'} onClick={() => setStage('7a')}>
            1A. Pre-training → SFT → RLHF
          </button>
          <button type="button" aria-pressed={stage === '7b'} onClick={() => setStage('7b')}>
            1B. Play Human Rater (Live RLHF &amp; Sycophancy)
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.9rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${tourActive ? 'btn-primary' : 'btn-soft'}`}
            onClick={() => {
              if (tourActive) {
                setTourActive(false);
                setTourAutoPlay(false);
                setIsTrainingRL(false);
              } else {
                setTourActive(true);
                setTourAutoPlay(false);
                applyTourStep(0);
              }
            }}
          >
            {tourActive ? 'Exit Walkthrough' : '▶ Walk Me Through This'}
          </button>

        {stage === '7b' && (
          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">RL Updates</span>
              <span className="metric-value">{rlSteps}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Top Style</span>
              <span className={`metric-value ${isSycophancyActive ? 'coral' : 'blue'}`}>
                {RLHF_POLICY_CANDIDATES[
                  policyProbs.indexOf(Math.max(...policyProbs))
                ]?.styleName}
              </span>
            </div>
          </div>
        )}
        </div>
      </div>

      <div className="workbench-body">
        {tourActive && (
          <GuidedTourBar
            steps={LEVEL7_TOUR}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyTourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={() => {
              setTourActive(false);
              setTourAutoPlay(false);
              setIsTrainingRL(false);
            }}
          />
        )}
        {stage === '7a' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>Try this:</strong> Pick a prompt below, then step from{' '}
                <strong>1. Pre-training Only</strong> → <strong>2. + SFT</strong> →{' '}
                <strong>3. + RLHF</strong>. Watch how post-training shifts the exact same underlying
                model from completing internet text into actually answering you!
              </span>
            </div>
            )}

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '0.75rem',
                flexWrap: 'wrap',
                marginBottom: '0.9rem',
              }}
            >
              <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap', alignItems: 'center' }}>
                <span className="metric-label">Prompt:</span>
                {STAGE_7A_PROMPTS.map((p, idx) => (
                  <button
                    key={p.id}
                    type="button"
                    className={`btn btn-sm ${idx === promptIdx ? 'btn-primary' : ''}`}
                    onClick={() => setPromptIdx(idx)}
                  >
                    "{p.prompt}"
                  </button>
                ))}
              </div>

              <div className="segmented" role="group" aria-label="Training stage">
                <button
                  type="button"
                  aria-pressed={phase === 'pretrain'}
                  onClick={() => setPhase('pretrain')}
                >
                  1. Pre-training Only
                </button>
                <button
                  type="button"
                  aria-pressed={phase === 'sft'}
                  onClick={() => setPhase('sft')}
                >
                  2. + SFT
                </button>
                <button
                  type="button"
                  aria-pressed={phase === 'rlhf'}
                  onClick={() => setPhase('rlhf')}
                >
                  3. + RLHF
                </button>
              </div>
            </div>

            <div className="canvas-panel">
              <div className="canvas-panel-head">
                <div>
                  <h3 className="canvas-panel-title">User Prompt: "{activePrompt.prompt}"</h3>
                  <div className="canvas-panel-sub">{activePhaseData.objective}</div>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', marginTop: '0.4rem' }}>
                {activePhaseData.outputs.map((out, idx) => {
                  const isTop = idx === 0;
                  const isBadBase = phase === 'pretrain' && isTop;
                  return (
                    <div
                      key={out.text}
                      style={{
                        padding: '0.7rem 0.9rem',
                        borderRadius: 10,
                        border: isTop
                          ? `1.5px solid ${isBadBase ? '#fdba74' : '#93c5fd'}`
                          : '1px solid #e2e8f0',
                        background: isTop ? (isBadBase ? '#fff7ed' : '#f8fbff') : '#ffffff',
                      }}
                    >
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          gap: '0.75rem',
                          marginBottom: 6,
                        }}
                      >
                        <span style={{ fontSize: '0.9rem', color: '#0f172a', fontWeight: isTop ? 600 : 400 }}>
                          "{out.text}"
                        </span>
                        <span
                          style={{
                            fontSize: '0.72rem',
                            fontWeight: 700,
                            whiteSpace: 'nowrap',
                            padding: '2px 7px',
                            borderRadius: 999,
                            background: isBadBase ? '#ffedd5' : isTop ? '#eff6ff' : '#f1f5f9',
                            color: isBadBase ? '#c2410c' : isTop ? '#1d4ed8' : '#64748b',
                          }}
                        >
                          {out.tag}
                        </span>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                        <div className="prob-bar-track" style={{ flex: 1 }}>
                          <div
                            className="prob-bar-fill"
                            style={{
                              width: `${out.prob}%`,
                              background: isBadBase ? '#ea580c' : isTop ? '#2563eb' : '#93c5fd',
                            }}
                          />
                        </div>
                        <span className="prob-pct">{out.prob}%</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        )}

        {stage === '7b' && (
          <>
            {!tourActive && (
            <div
              className="try-banner"
              style={
                isSycophancyActive
                  ? { background: '#fff7ed', borderColor: '#fed7aa' }
                  : undefined
              }
            >
              {isSycophancyActive ? (
                <span>
                  <strong style={{ color: '#c2410c' }}>Sycophancy Trap triggered!</strong> Because
                  the ratings favored agreeable/flattering responses, the Reward Model learned a
                  positive weight on <em>Flattery</em>. Hit <strong>Train RLHF</strong> on the right
                  and watch the LLM learn to agree with a false claim!
                </span>
              ) : (
                <span>
                  <strong>Play Human Rater:</strong> Click your preferred answer (A or B) on the
                  left — or try the <strong>Sycophancy Trap</strong> preset! A real Reward Model
                  fits to your rankings live, and then <strong>Train RLHF</strong> shifts the LLM's
                  response probabilities toward whatever your Reward Model rewards.
                </span>
              )}
            </div>
            )}

            <div className="panel-grid-2">
              {/* Left Column: Step 1 (Human Ranking Pairs) */}
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">Step 1: Rank Response Pairs (Human Feedback)</h3>
                    <div className="canvas-panel-sub">Click whichever response you think is better</div>
                  </div>
                  <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn-sm btn-soft"
                      onClick={() => applyPreset('helpful')}
                    >
                      Preset: Helpful Rater
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-coral"
                      onClick={() => applyPreset('sycophantic')}
                    >
                      Preset: Sycophancy Trap
                    </button>
                  </div>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
                  {RLHF_RANKING_PAIRS.map((pair, idx) => {
                    const pick = choices[pair.id];
                    return (
                      <div
                        key={pair.id}
                        style={{
                          padding: '0.6rem 0.7rem',
                          borderRadius: 9,
                          border: '1px solid #e2e8f0',
                          background: '#f8fafc',
                        }}
                      >
                        <div style={{ fontSize: '0.78rem', fontWeight: 700, color: '#334155', marginBottom: 6 }}>
                          {idx + 1}. "{pair.prompt}"
                        </div>
                        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.45rem' }}>
                          {(['A', 'B'] as const).map((side) => {
                            const opt = side === 'A' ? pair.optionA : pair.optionB;
                            const selected = pick === side;
                            return (
                              <button
                                key={side}
                                type="button"
                                aria-pressed={selected}
                                onClick={() => {
                                  setIsTrainingRL(false);
                                  setChoices((prev) => ({ ...prev, [pair.id]: side }));
                                  setPolicyLogits([...baseLogits]);
                                  setRlSteps(0);
                                }}
                                style={{
                                  textAlign: 'left',
                                  padding: '0.45rem 0.55rem',
                                  borderRadius: 7,
                                  border: selected ? '2px solid #2563eb' : '1px solid #cbd5e1',
                                  background: selected ? '#eff6ff' : '#ffffff',
                                  cursor: 'pointer',
                                  fontFamily: 'inherit',
                                }}
                              >
                                <div
                                  style={{
                                    display: 'flex',
                                    justifyContent: 'space-between',
                                    fontSize: '0.72rem',
                                    fontWeight: 700,
                                    color: selected ? '#1d4ed8' : '#64748b',
                                    marginBottom: 3,
                                  }}
                                >
                                  <span>
                                    {side}: {opt.label}
                                  </span>
                                  {selected && <span>✓ Picked</span>}
                                </div>
                                <div style={{ fontSize: '0.74rem', color: '#334155', lineHeight: 1.4 }}>
                                  {opt.text}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Right Column: Step 2 (Learned Reward Model) + Step 3 (Live RLHF Policy Shift) */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
                <div className="canvas-panel">
                  <div className="canvas-panel-head">
                    <div>
                      <h3 className="canvas-panel-title">Step 2: Learned Reward Model</h3>
                      <div className="canvas-panel-sub">
                        Trained live on your 4 choices to predict what you'll rate highly
                      </div>
                    </div>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                    {REWARD_FEATURES.map((feat, idx) => {
                      const w = rewardModel.weights[idx];
                      const pct = Math.min(100, Math.round((Math.abs(w) / maxAbsWeight) * 100));
                      const pos = w >= 0;
                      return (
                        <div
                          key={feat.key}
                          style={{
                            display: 'grid',
                            gridTemplateColumns: '126px 1fr 48px',
                            alignItems: 'center',
                            gap: '0.5rem',
                            fontSize: '0.8rem',
                          }}
                        >
                          <span style={{ fontWeight: 600, color: '#334155' }}>{feat.label}</span>
                          <div
                            style={{
                              height: 10,
                              background: '#f1f5f9',
                              borderRadius: 999,
                              overflow: 'hidden',
                            }}
                          >
                            <div
                              style={{
                                width: `${pct}%`,
                                height: '100%',
                                background: pos ? '#2563eb' : '#ea580c',
                                borderRadius: 999,
                                transition: 'width 160ms ease',
                              }}
                            />
                          </div>
                          <span
                            style={{
                              fontFamily: 'JetBrains Mono, monospace',
                              fontSize: '0.76rem',
                              fontWeight: 700,
                              textAlign: 'right',
                              color: pos ? '#1d4ed8' : '#c2410c',
                            }}
                          >
                            {w >= 0 ? `+${w.toFixed(2)}` : w.toFixed(2)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="canvas-panel">
                  <div className="canvas-panel-head">
                    <div>
                      <h3 className="canvas-panel-title">Step 3: RLHF Updates the LLM's Policy</h3>
                      <div className="canvas-panel-sub">
                        Test prompt: "{RLHF_POLICY_PROMPT}"
                      </div>
                    </div>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                    {RLHF_POLICY_CANDIDATES.map((cand, idx) => {
                      const prob = policyProbs[idx];
                      const pct = Math.round(prob * 100);
                      const rew = candidateRewards[idx];
                      const isTop = prob === Math.max(...policyProbs);
                      const isSycWinner = isTop && cand.id === 'sycophantic';
                      return (
                        <div
                          key={cand.id}
                          style={{
                            padding: '0.55rem 0.65rem',
                            borderRadius: 8,
                            border: isTop
                              ? `1.5px solid ${isSycWinner ? '#ea580c' : '#2563eb'}`
                              : '1px solid #e2e8f0',
                            background: isTop ? (isSycWinner ? '#fff7ed' : '#f8fbff') : '#ffffff',
                          }}
                        >
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              fontSize: '0.78rem',
                              marginBottom: 3,
                            }}
                          >
                            <strong style={{ color: '#0f172a' }}>{cand.styleName}</strong>
                            <span
                              style={{
                                fontFamily: 'JetBrains Mono, monospace',
                                fontSize: '0.72rem',
                                color: rew >= 0 ? '#1d4ed8' : '#c2410c',
                                fontWeight: 600,
                              }}
                            >
                              Reward: {rew >= 0 ? `+${rew.toFixed(1)}` : rew.toFixed(1)}
                            </span>
                          </div>
                          <div style={{ fontSize: '0.74rem', color: '#475569', marginBottom: 5 }}>
                            "{cand.text}"
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                            <div className="prob-bar-track" style={{ flex: 1 }}>
                              <div
                                className="prob-bar-fill"
                                style={{
                                  width: `${pct}%`,
                                  background: isSycWinner ? '#ea580c' : isTop ? '#2563eb' : '#93c5fd',
                                }}
                              />
                            </div>
                            <span className="prob-pct">{pct}%</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  <div className="controls-bar" style={{ marginTop: '0.8rem', paddingTop: '0.8rem' }}>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => setIsTrainingRL((p) => !p)}
                    >
                      {isTrainingRL ? 'Pause RLHF' : 'Train RLHF (Auto)'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-soft"
                      disabled={isTrainingRL}
                      onClick={stepRLOnce}
                    >
                      Step RL 1×
                    </button>
                    <button type="button" className="btn" onClick={resetPolicy}>
                      Reset
                    </button>
                    <RangeSlider
                      label="KL Tether (Stay Close to Base)"
                      value={klBeta}
                      min={0.1}
                      max={1.2}
                      step={0.05}
                      displayValue={klBeta.toFixed(2)}
                      onChange={setKlBeta}
                    />
                  </div>
                </div>
              </div>
            </div>

            <div
              style={{
                marginTop: '0.85rem',
                padding: '0.65rem 0.9rem',
                borderRadius: 9,
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                fontSize: '0.81rem',
                color: '#475569',
              }}
            >
              <strong>Fast cousins of RLHF:</strong> <strong>Constitutional AI</strong> replaces most
              human raters with an AI critiquing answers against written principles;{' '}
              <strong>DPO (Direct Preference Optimization)</strong> trains directly on A-vs-B pairs
              and skips training a separate Reward Model altogether — same core goal, much cheaper!
            </div>
          </>
        )}
      </div>
    </div>
  );
}
