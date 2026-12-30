import { useState } from 'react';
import { GuidedTourBar, type TourStep } from '../shared/GuidedTourBar';

type Level9Stage = '9a' | '9b';
type ToolMode9A = 'memory' | 'rag' | 'code';
type FeedbackMode9B = 'verifiable' | 'silent';

const LEVEL9_TOUR: TourStep[] = [
  {
    title: 'Why Memory Alone Hallucinates',
    body: 'Without tools, an LLM reconstructs answers statistically from weights — producing confident fake sports scores and wrong middle digits on 5-digit multiplication!',
  },
  {
    title: 'Search (RAG) Turns Recall Into Reading',
    body: 'With Search (RAG), the model emits a search request, the Harness fetches live text and pastes it right into the prompt, and the model reads and cites the real score in front of it.',
  },
  {
    title: 'Inside a Coding Agent (Model vs. Harness)',
    body: 'An agent wraps the exact same text-in/text-out LLM inside a Harness loop: Read file → Edit code → Run tests (catches real bug pct=120!) → Read traceback, fix, and pass 6/6 tests!',
  },
  {
    title: 'Why Feedback Signals Determine Agent Reliability',
    body: 'Now compare against a web UI with no clear error message: when clicking a button fails silently off-screen, the agentic loop gets starved of feedback and easily stalls in retry loops!',
  },
];

interface AgentStep {
  title: string;
  modelAction: string;
  modelText: string;
  harnessAction: string;
  harnessOutput: string;
  status: 'info' | 'error' | 'success';
}

const VERIFIABLE_AGENT_STEPS: AgentStep[] = [
  {
    title: 'Step 1 · Explore',
    modelAction: 'Emits structured tool request',
    modelText: 'CALL read_file("pricing.py")',
    harnessAction: 'Harness reads file from disk & appends text to prompt',
    harnessOutput:
      'def apply_discount(price, pct):\n    return price - pct  # bug: subtracts flat amount instead of %',
    status: 'info',
  },
  {
    title: 'Step 2 · Act (Edit)',
    modelAction: 'Proposes code fix via tool call',
    modelText: 'CALL edit_file("pricing.py", "return price * (1 - pct / 100)")',
    harnessAction: 'Harness applies edit & confirms write',
    harnessOutput: 'File updated successfully. Ready for verification.',
    status: 'info',
  },
  {
    title: 'Step 3 · Verify (Catches Real Bug!)',
    modelAction: 'Requests test suite execution',
    modelText: 'CALL run_command("pytest tests/test_pricing.py")',
    harnessAction: 'Harness runs real tests — returns exact failure!',
    harnessOutput:
      'FAILED test_zero_price: apply_discount(100, 120) returned -20.0 (expected ValueError for pct > 100)',
    status: 'error',
  },
  {
    title: 'Step 4 · Self-Correct & Finish',
    modelAction: 'Reads exact error, adds guard & re-runs tests',
    modelText: 'CALL edit_file(...) + CALL run_command("pytest")',
    harnessAction: 'Harness runs tests again — objective green signal!',
    harnessOutput: '✓ 6 passed in 0.14s — Task verified complete!',
    status: 'success',
  },
];

const SILENT_UI_STEPS: AgentStep[] = [
  {
    title: 'Step 1 · Observe Screen',
    modelAction: 'Inspects screenshot & picks click target',
    modelText: 'CALL click(x=612, y=420)  # "Submit Expense" button',
    harnessAction: 'Harness moves mouse & clicks coordinate',
    harnessOutput: 'Screenshot returned (page looks almost identical).',
    status: 'info',
  },
  {
    title: 'Step 2 · Uncertain State',
    modelAction: 'Not sure if click registered — clicks again',
    modelText: 'CALL click(x=612, y=420)',
    harnessAction: 'Harness clicks again — silent validation failed off-screen!',
    harnessOutput: 'No error dialog returned. Hidden required field scrolled out of view.',
    status: 'error',
  },
  {
    title: 'Step 3 · Retry Loop',
    modelAction: 'Guesses a different button without clear signal',
    modelText: 'CALL scroll_down() → CALL click(x=590, y=380)',
    harnessAction: 'Harness executes click — still no explicit pass/fail check',
    harnessOutput: '⚠ Without a clear feedback signal (like a compiler or test suite), the loop easily stalls or asks a human to step in.',
    status: 'error',
  },
];

export function Level9ToolsAgents() {
  const [stage, setStage] = useState<Level9Stage>('9a');

  // 9A state: Memory vs Search (RAG) vs Code Execution
  const [toolMode, setToolMode] = useState<ToolMode9A>('memory');

  // 9B state: Agentic Loop stepper + Feedback Signal comparison
  const [feedbackMode, setFeedbackMode] = useState<FeedbackMode9B>('verifiable');
  const [agentStepIdx, setAgentStepIdx] = useState(0);

  // Guided Walkthrough state
  const [tourActive, setTourActive] = useState(false);
  const [tourIdx, setTourIdx] = useState(0);
  const [tourAutoPlay, setTourAutoPlay] = useState(false);

  const applyTourStep = (idx: number) => {
    setTourIdx(idx);
    if (idx === 0) {
      setStage('9a');
      setToolMode('memory');
    } else if (idx === 1) {
      setStage('9a');
      setToolMode('rag');
    } else if (idx === 2) {
      setStage('9b');
      setFeedbackMode('verifiable');
      setAgentStepIdx(VERIFIABLE_AGENT_STEPS.length - 1);
    } else {
      setStage('9b');
      setFeedbackMode('silent');
      setAgentStepIdx(SILENT_UI_STEPS.length - 1);
    }
  };

  const steps = feedbackMode === 'verifiable' ? VERIFIABLE_AGENT_STEPS : SILENT_UI_STEPS;
  const clampedStep = Math.min(agentStepIdx, steps.length - 1);
  const visibleSteps = steps.slice(0, clampedStep + 1);
  const currentStep = steps[clampedStep];

  return (
    <div className="workbench">
      <div className="workbench-header">
        <div className="segmented" role="group" aria-label="Tools and agentic stages">
          <button type="button" aria-pressed={stage === '9a'} onClick={() => setStage('9a')}>
            9A. Memory vs. Search (RAG) &amp; Code Tool
          </button>
          <button type="button" aria-pressed={stage === '9b'} onClick={() => setStage('9b')}>
            9B. Inside the Agentic Loop (Model vs. Harness)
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
              } else {
                setTourActive(true);
                setTourAutoPlay(false);
                applyTourStep(0);
              }
            }}
          >
            {tourActive ? 'Exit Walkthrough' : '▶ Walk Me Through This'}
          </button>
          <span style={{ fontSize: '0.8rem', color: '#64748b', fontWeight: 500 }}>
            Model = text-in/text-out · Harness = real-world tools
          </span>
        </div>
      </div>

      <div className="workbench-body">
        {tourActive && (
          <GuidedTourBar
            steps={LEVEL9_TOUR}
            currentIdx={tourIdx}
            autoPlay={tourAutoPlay}
            onSelectStep={applyTourStep}
            onToggleAutoPlay={() => setTourAutoPlay((a) => !a)}
            onExit={() => {
              setTourActive(false);
              setTourAutoPlay(false);
            }}
          />
        )}
        {stage === '9a' && (
          <>
            {!tourActive && (
            <div className="try-banner">
              <span>
                <strong>Why tools changed everything:</strong> An LLM doesn't look up facts in a
                database — it <em>reconstructs</em> plausible text from weights (causing
                hallucinations and math slips). Switch modes below to see how <strong>Search (RAG)</strong>{' '}
                and <strong>Code Execution</strong> turn guessing into verified results!
              </span>
            </div>
            )}

            <div style={{ marginBottom: '0.9rem' }}>
              <div className="segmented" role="group" aria-label="Tool use comparison">
                <button
                  type="button"
                  aria-pressed={toolMode === 'memory'}
                  onClick={() => setToolMode('memory')}
                >
                  1. Memory Only (Hallucination Risk)
                </button>
                <button
                  type="button"
                  aria-pressed={toolMode === 'rag'}
                  onClick={() => setToolMode('rag')}
                >
                  2. + Web Search (RAG)
                </button>
                <button
                  type="button"
                  aria-pressed={toolMode === 'code'}
                  onClick={() => setToolMode('code')}
                >
                  3. + Code Interpreter (Exact Math)
                </button>
              </div>
            </div>

            {toolMode === 'memory' && (
              <div className="panel-grid-2">
                <div className="canvas-panel">
                  <h3 className="canvas-panel-title" style={{ marginBottom: 6 }}>
                    Example A: Recent Fact (No Search)
                  </h3>
                  <div style={{ fontSize: '0.82rem', color: '#475569', marginBottom: 8 }}>
                    <strong>User:</strong> "What was the exact final score of last night's championship game?"
                  </div>
                  <div
                    style={{
                      padding: '0.75rem',
                      borderRadius: 9,
                      background: '#fff7ed',
                      border: '1.5px solid #fed7aa',
                      fontSize: '0.84rem',
                      color: '#0f172a',
                    }}
                  >
                    <div style={{ fontWeight: 700, color: '#c2410c', fontSize: '0.74rem', marginBottom: 4 }}>
                      RECONSTRUCTED FROM WEIGHTS · ✗ HALLUCINATION
                    </div>
                    "Last night's championship ended in a dramatic 24–21 victory in the final minute."
                    <div style={{ fontSize: '0.78rem', color: '#64748b', marginTop: 6 }}>
                      Sounds completely confident — yet the model has zero access to last night's
                      score and simply predicted plausible-sounding sports prose!
                    </div>
                  </div>
                </div>

                <div className="canvas-panel">
                  <h3 className="canvas-panel-title" style={{ marginBottom: 6 }}>
                    Example B: Large Multiplication (No Calculator)
                  </h3>
                  <div style={{ fontSize: '0.82rem', color: '#475569', marginBottom: 8 }}>
                    <strong>User:</strong> "What is 47,382 × 19,417?"
                  </div>
                  <div
                    style={{
                      padding: '0.75rem',
                      borderRadius: 9,
                      background: '#fff7ed',
                      border: '1.5px solid #fed7aa',
                      fontSize: '0.84rem',
                      color: '#0f172a',
                    }}
                  >
                    <div style={{ fontWeight: 700, color: '#c2410c', fontSize: '0.74rem', marginBottom: 4 }}>
                      PREDICTING DIGITS ONE BY ONE · ✗ WRONG MIDDLE DIGITS
                    </div>
                    <code style={{ fontFamily: 'JetBrains Mono, monospace' }}>919,842,194</code>
                    <div style={{ fontSize: '0.78rem', color: '#64748b', marginTop: 6 }}>
                      Right ballpark and right last digit (2×7 ends in 4), but wrong in the middle!
                      True answer: <strong>920,016,294</strong>.
                    </div>
                  </div>
                </div>
              </div>
            )}

            {toolMode === 'rag' && (
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      RAG (Retrieval-Augmented Generation): Turning Recall Into Reading
                    </h3>
                    <div className="canvas-panel-sub">
                      Before writing an answer, the harness fetches real sources and pastes them
                      right into the prompt
                    </div>
                  </div>
                </div>

                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                    gap: '0.75rem',
                  }}
                >
                  <div style={{ padding: '0.75rem', borderRadius: 9, background: '#f8fafc', border: '1px solid #e2e8f0' }}>
                    <div className="metric-label" style={{ color: '#1d4ed8', marginBottom: 4 }}>
                      1. Model Emits Search Request
                    </div>
                    <code style={{ fontSize: '0.78rem', fontFamily: 'JetBrains Mono, monospace', color: '#0f172a' }}>
                      CALL search("2026 championship final score")
                    </code>
                    <p style={{ fontSize: '0.77rem', color: '#64748b', margin: '0.45rem 0 0' }}>
                      Instead of guessing from memory, the model asks the harness to look it up.
                    </p>
                  </div>

                  <div style={{ padding: '0.75rem', borderRadius: 9, background: '#eff6ff', border: '1px solid #bfdbfe' }}>
                    <div className="metric-label" style={{ color: '#1d4ed8', marginBottom: 4 }}>
                      2. Harness Pastes Live Source Into Prompt
                    </div>
                    <div style={{ fontSize: '0.78rem', color: '#1e3a8a', fontStyle: 'italic' }}>
                      "[Source: BoxScore] Final Score: Bluehawks 31, Wildcats 27. Winning touchdown
                      with 0:42 left."
                    </div>
                    <p style={{ fontSize: '0.77rem', color: '#475569', margin: '0.45rem 0 0' }}>
                      Now the facts sit directly in the model's context window!
                    </p>
                  </div>

                  <div style={{ padding: '0.75rem', borderRadius: 9, background: '#ecfdf5', border: '1.5px solid #a7f3d0' }}>
                    <div className="metric-label" style={{ color: '#047857', marginBottom: 4 }}>
                      3. Model Reads &amp; Cites ✓
                    </div>
                    <div style={{ fontSize: '0.82rem', color: '#0f172a' }}>
                      "The Bluehawks defeated the Wildcats <strong>31–27</strong> with a touchdown
                      at 0:42 remaining <em>[BoxScore]</em>."
                    </div>
                    <p style={{ fontSize: '0.77rem', color: '#047857', margin: '0.45rem 0 0' }}>
                      LLMs are far better at reading comprehension than memorized recall!
                    </p>
                  </div>
                </div>
              </div>
            )}

            {toolMode === 'code' && (
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      Code Execution Tool: Stop Trying to Be a Calculator — Use One!
                    </h3>
                    <div className="canvas-panel-sub">
                      The model writes a tiny program, a real Python sandbox runs it, and the exact
                      number comes back
                    </div>
                  </div>
                </div>

                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                    gap: '0.75rem',
                  }}
                >
                  <div style={{ padding: '0.75rem', borderRadius: 9, background: '#f8fafc', border: '1px solid #e2e8f0' }}>
                    <div className="metric-label" style={{ color: '#1d4ed8', marginBottom: 4 }}>
                      1. Model Writes 1 Line of Python
                    </div>
                    <pre style={{ margin: 0, fontSize: '0.78rem', fontFamily: 'JetBrains Mono, monospace', color: '#0f172a' }}>
                      {'CALL run_python(\n  "print(47382 * 19417)"\n)'}
                    </pre>
                  </div>

                  <div style={{ padding: '0.75rem', borderRadius: 9, background: '#eff6ff', border: '1px solid #bfdbfe' }}>
                    <div className="metric-label" style={{ color: '#1d4ed8', marginBottom: 4 }}>
                      2. Sandbox Runs Exact Math
                    </div>
                    <pre style={{ margin: 0, fontSize: '0.86rem', fontWeight: 700, fontFamily: 'JetBrains Mono, monospace', color: '#1d4ed8' }}>
                      stdout: 920016294
                    </pre>
                    <p style={{ fontSize: '0.77rem', color: '#475569', margin: '0.45rem 0 0' }}>
                      Zero statistical guessing — computed directly by the CPU.
                    </p>
                  </div>

                  <div style={{ padding: '0.75rem', borderRadius: 9, background: '#ecfdf5', border: '1.5px solid #a7f3d0' }}>
                    <div className="metric-label" style={{ color: '#047857', marginBottom: 4 }}>
                      3. Verified Answer ✓
                    </div>
                    <div style={{ fontSize: '0.84rem', color: '#0f172a' }}>
                      "47,382 × 19,417 = <strong>920,016,294</strong>."
                    </div>
                    <p style={{ fontSize: '0.77rem', color: '#047857', margin: '0.45rem 0 0' }}>
                      The same pattern works for spreadsheets, charts, APIs, and databases!
                    </p>
                  </div>
                </div>
              </div>
            )}
          </>
        )}

        {stage === '9b' && (
          <>
            {!tourActive && (
            <div
              className="try-banner"
              style={
                feedbackMode === 'silent'
                  ? { background: '#fff7ed', borderColor: '#fed7aa' }
                  : undefined
              }
            >
              <span>
                <strong>Model vs. Harness:</strong> An "agent" isn't a totally different kind of
                neural network — it is the same text-in/text-out LLM wrapped inside a{' '}
                <strong>Harness</strong> loop that executes tools and feeds real-world results back
                in. Step through the loop below, then switch to{' '}
                <strong>Silent UI Failure</strong> to see why clear feedback signals matter so much!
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
              <div className="segmented" role="group" aria-label="Agent feedback environment">
                <button
                  type="button"
                  aria-pressed={feedbackMode === 'verifiable'}
                  onClick={() => {
                    setFeedbackMode('verifiable');
                    setAgentStepIdx(0);
                  }}
                >
                  Coding Agent (Clear Test Feedback ✓)
                </button>
                <button
                  type="button"
                  aria-pressed={feedbackMode === 'silent'}
                  onClick={() => {
                    setFeedbackMode('silent');
                    setAgentStepIdx(0);
                  }}
                >
                  Computer-Use Agent (Silent UI Failure ⚠)
                </button>
              </div>

              <div style={{ display: 'flex', gap: '0.4rem' }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={clampedStep === 0}
                  onClick={() => setAgentStepIdx((s) => Math.max(0, s - 1))}
                >
                  ← Prev
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={clampedStep >= steps.length - 1}
                  onClick={() => setAgentStepIdx((s) => Math.min(steps.length - 1, s + 1))}
                >
                  Next Loop Turn →
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-soft"
                  onClick={() => setAgentStepIdx(steps.length - 1)}
                >
                  Show Full Loop
                </button>
              </div>
            </div>

            {/* Two-column Model vs Harness Architecture */}
            <div className="panel-grid-2">
              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title" style={{ color: '#1d4ed8' }}>
                      The LLM ("Brain": Text-In → Text-Out)
                    </h3>
                    <div className="canvas-panel-sub">
                      Picks the next tool action based on the goal + previous tool outputs
                    </div>
                  </div>
                  <span
                    style={{
                      fontSize: '0.72rem',
                      fontWeight: 700,
                      padding: '2px 7px',
                      borderRadius: 999,
                      background: '#eff6ff',
                      color: '#1d4ed8',
                    }}
                  >
                    Turn {clampedStep + 1} / {steps.length}
                  </span>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                  {visibleSteps.map((st, idx) => (
                    <div
                      key={st.title}
                      style={{
                        padding: '0.6rem 0.75rem',
                        borderRadius: 8,
                        border: idx === clampedStep ? '1.5px solid #2563eb' : '1px solid #e2e8f0',
                        background: idx === clampedStep ? '#f8fbff' : '#ffffff',
                        opacity: idx === clampedStep ? 1 : 0.78,
                      }}
                    >
                      <div style={{ fontSize: '0.74rem', fontWeight: 700, color: '#1d4ed8', marginBottom: 3 }}>
                        {st.title} · {st.modelAction}
                      </div>
                      <code
                        style={{
                          display: 'block',
                          fontSize: '0.76rem',
                          fontFamily: 'JetBrains Mono, monospace',
                          color: '#0f172a',
                          whiteSpace: 'pre-wrap',
                        }}
                      >
                        {st.modelText}
                      </code>
                    </div>
                  ))}
                </div>
              </div>

              <div className="canvas-panel">
                <div className="canvas-panel-head">
                  <div>
                    <h3 className="canvas-panel-title">
                      The Harness ("Hands": Executes Tools &amp; Returns Reality)
                    </h3>
                    <div className="canvas-panel-sub">
                      Runs files, commands, or clicks — then feeds the real result back to the LLM
                    </div>
                  </div>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                  {visibleSteps.map((st, idx) => {
                    const bg =
                      st.status === 'success'
                        ? '#ecfdf5'
                        : st.status === 'error'
                          ? '#fff7ed'
                          : '#f8fafc';
                    const border =
                      st.status === 'success'
                        ? '#a7f3d0'
                        : st.status === 'error'
                          ? '#fed7aa'
                          : '#e2e8f0';
                    const titleColor =
                      st.status === 'success'
                        ? '#047857'
                        : st.status === 'error'
                          ? '#c2410c'
                          : '#475569';

                    return (
                      <div
                        key={st.title}
                        style={{
                          padding: '0.6rem 0.75rem',
                          borderRadius: 8,
                          border: `1.5px solid ${border}`,
                          background: bg,
                          opacity: idx === clampedStep ? 1 : 0.82,
                        }}
                      >
                        <div style={{ fontSize: '0.74rem', fontWeight: 700, color: titleColor, marginBottom: 3 }}>
                          {st.harnessAction}
                        </div>
                        <pre
                          style={{
                            margin: 0,
                            fontSize: '0.75rem',
                            fontFamily: 'JetBrains Mono, monospace',
                            color: '#0f172a',
                            whiteSpace: 'pre-wrap',
                          }}
                        >
                          {st.harnessOutput}
                        </pre>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            <div
              style={{
                marginTop: '0.85rem',
                padding: '0.7rem 0.9rem',
                borderRadius: 9,
                background: currentStep.status === 'success' ? '#ecfdf5' : '#f8fafc',
                border: `1px solid ${currentStep.status === 'success' ? '#a7f3d0' : '#e2e8f0'}`,
                fontSize: '0.82rem',
                color: '#334155',
              }}
            >
              {feedbackMode === 'verifiable' ? (
                <>
                  <strong>Why this loop works so reliably:</strong> In Step 3, the real test suite
                  didn't just say "something failed" — it returned the exact failing input (
                  <code>pct=120</code>). That tight feedback signal lets the LLM self-correct in one
                  turn!
                </>
              ) : (
                <>
                  <strong>Why computer use is still harder than coding:</strong> A compiler tells
                  you the exact line that broke; a web page that silently refuses to submit tells
                  the agent nothing. Better feedback signals are what unlock reliable long-horizon
                  agents.
                </>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
