import { Level7RLHF } from '../components/post/Level7RLHF';
import { Level8ReasoningRLVR } from '../components/post/Level8ReasoningRLVR';
import { Level9ToolsAgents } from '../components/post/Level9ToolsAgents';
import { GoDeeper } from '../components/shared/GoDeeper';

interface Part3PostTrainingProps {
  onGoToPart2: () => void;
}

export function Part3PostTraining({ onGoToPart2 }: Part3PostTrainingProps) {
  return (
    <article id="top">
      {/* Hero */}
      <section className="hero">
        <span className="hero-eyebrow">Part 4 · Beyond Next-Token Prediction</span>
        <h1>How LLMs Become Assistants, Thinkers &amp; Agents</h1>
        <p className="hero-lead">
          Many people still picture modern AI as pure next-word prediction. In reality, pre-training
          is only the foundation. Here are the post-training breakthroughs — <strong>RLHF</strong>,{' '}
          <strong>Reasoning &amp; RLVR</strong>, and <strong>Tools + Agentic Harnesses</strong> —
          that turned text completers into systems that chat, double-check math and code, and take
          action in the real world.
        </p>
        <div className="hero-goals">
          <div className="goal-pill">
            <strong>1. Training beyond next-token prediction</strong>
            Play human rater to train a live Reward Model (RLHF) — then watch objective verifiers
            (RLVR) teach self-checking and backtracking automatically.
          </div>
          <div className="goal-pill">
            <strong>2. Connecting models to the real world</strong>
            See how Search (RAG), Code Tools, and an iterative Harness turn a text-in/text-out model
            into a self-correcting agent.
          </div>
        </div>
      </section>

      {/* LEVEL 1 */}
      <section id="post-1" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 1 · SFT &amp; RLHF (Human Preferences)</p>
          <h2>Turning a text completer into a helpful assistant</h2>
          <p>
            A base LLM trained only on next-token prediction is great at continuing documents, but
            awkward to talk to: ask <em>"What is the capital of France?"</em> and it might simply
            continue with <em>"What is the capital of Germany?"</em> Post-training fixes this in two
            steps: <strong>Supervised Fine-Tuning (SFT)</strong> teaches the shape of an assistant
            using curated Q&amp;A conversations, and{' '}
            <strong>Reinforcement Learning from Human Feedback (RLHF)</strong> teaches the model to
            produce answers humans actually prefer.
          </p>
          <p>
            Because humans can't grade millions of outputs by hand, labs train a separate{' '}
            <strong>Reward Model</strong> from human A-vs-B rankings, then use Reinforcement
            Learning to nudge the LLM toward higher-scoring answers. Crucially, this is also where
            an AI's personality — including flaws like <strong>sycophancy</strong> (agreeing with
            you even when you're wrong) — comes from. Try playing the human rater yourself below!
          </p>
        </div>

        <Level7RLHF />

        <GoDeeper title="Why RLHF Uses a KL Tether, Reward Hacking &amp; DPO">
          <h4>What happens if you set the KL Tether to zero?</h4>
          <p>
            If RL optimizes a Reward Model with zero leash, the LLM learns to exploit quirks in the
            Reward Model ("reward hacking") — repeating flattering buzzwords or formatting tricks
            that score high while degrading into nonsense. The <strong>KL penalty</strong> acts like
            an elastic tether keeping the policy close to coherent language from the base model.
          </p>
          <h4>What is DPO (Direct Preference Optimization)?</h4>
          <p>
            DPO achieves the same KL-regularized preference goal mathematically without training a
            separate Reward Model at all: it updates the LLM directly on chosen-vs-rejected response
            pairs, making preference tuning simpler and cheaper to run.
          </p>
          <h4>Why does "AI voice" (bullet lists, throat-clearing, em dashes) happen?</h4>
          <p>
            It isn't an inherent property of Transformers — it's the fingerprint of what generic
            human raters tended to click "prefer" on during RLHF (neat, thorough, polite summaries).
            Fine-tuning on different preferences or your own writing style changes that voice
            immediately.
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>The limit of human feedback:</strong> Human raters are slow, expensive, and mostly
          judge what <em>sounds</em> convincing. What happens when we replace human opinions with an
          instant, objective checker — like a math verifier or a software test suite?
        </div>
      </section>

      {/* LEVEL 2 */}
      <section id="post-2" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 2 · Thinking, Reasoning &amp; RLVR</p>
          <h2>Learning to think, check work, and backtrack — via verifiable rewards</h2>
          <p>
            When people face a tricky puzzle, blurting out the first answer that comes to mind often
            fails — taking time to work through steps helps. Early LLMs got a boost from{' '}
            <strong>Chain-of-Thought</strong> prompting (thinking out loud left-to-right), but if
            they made a mistake in Step 2, they couldn't change their mind and confidently built on
            top of the error.
          </p>
          <p>
            The breakthrough behind modern reasoning models is{' '}
            <strong>RLVR (Reinforcement Learning from Verifiable Rewards)</strong>. On domains with
            objective graders — competition math, formal proofs (like Lean), and coding unit tests —
            the model generates many attempts, an automated checker grades them instantly (
            <code>✓ Pass</code> or <code>✗ Fail</code>), and RL reinforces whatever actually works.
            Strategies like <em>double-checking</em> and <em>backtracking</em> emerge on their own,
            opening a brand-new dial: <strong>test-time compute</strong> (letting the same model
            think longer to solve harder problems).
          </p>
        </div>

        <Level8ReasoningRLVR />

        <GoDeeper title="GRPO, Lean Proof Checkers &amp; Why Test-Time Compute Matters">
          <h4>How does GRPO (used in models like DeepSeek-R1) work?</h4>
          <p>
            Notice how Stage 2B sampled 6 attempts for the same problem and compared each attempt's
            pass/fail score against the group's average — reinforcing the winners and penalizing the
            losers. That exact "compare attempts within a group" trick (<em>Group Relative Policy
            Optimization</em>) eliminates needing a separate value-estimator network, making RLVR
            dramatically simpler and cheaper to scale!
          </p>
          <h4>Why is Test-Time Compute a totally new scaling axis?</h4>
          <p>
            For years, getting smarter answers meant training a bigger model on more data before
            release. Reasoning models let you spend extra compute <em>after</em> training — letting
            the same weights think for 5 seconds on easy questions or 5 minutes on hard math proofs
            (even verified step-by-step in formal proof languages like <strong>Lean</strong>).
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>One final leap — from thinking to acting:</strong> A model that can notice when
          it's on the wrong track and course-correct is ready to interact with real files, search
          engines, and code runners. That brings us to tools and the agentic loop.
        </div>
      </section>

      {/* LEVEL 3 */}
      <section id="post-3" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 3 · Search, Tools &amp; the Agentic Loop</p>
          <h2>Closing the loop with reality</h2>
          <p>
            An LLM doesn't look up facts in a database — its knowledge is compressed statistically
            across billions of weights. When asked for an exact recent fact or a 5-digit
            multiplication, it <em>reconstructs</em> something plausible-sounding instead of
            retrieving an exact record, which is why hallucinations happen. Giving the model{' '}
            <strong>Search (RAG)</strong> and a <strong>Code Interpreter</strong> turns fragile
            memory recall into reading comprehension and exact execution.
          </p>
          <p>
            To become an <strong>agent</strong>, the LLM itself still only does one thing: text in,
            text out. What changes is the <strong>Harness</strong> wrapped around it — a program
            that executes the model's tool calls (reading files, editing code, running tests, or
            clicking a UI), feeds real-world results back into the prompt, and repeats until the
            task passes verification.
          </p>
        </div>

        <Level9ToolsAgents />

        <GoDeeper title="Sub-Agents, Skills &amp; How Scaffolding Gets Absorbed Into Models">
          <h4>Why do modern coding agents spawn "sub-agents"?</h4>
          <p>
            Even with huge context windows, dumping 40 files into one conversation floods the
            model's attention with noise. A harness can spin up a focused sub-agent to search those
            40 files and return a single crisp summary — giving both parallelism and clean context
            hygiene.
          </p>
          <h4>What are agent "Skills" and progressive disclosure?</h4>
          <p>
            A skill is just a short folder of instructions and scripts teaching an agent how to
            handle a recurring workflow. Instead of stuffing every rule into every prompt, the
            harness only shows a one-line summary of each skill and loads the full instructions only
            when a task actually needs them.
          </p>
        </GoDeeper>
      </section>

      {/* Final Synthesis */}
      <section id="post-takeaway" className="takeaway-section">
        <p className="chapter-kicker">The Full Picture (Parts 1 → 4)</p>
        <h2
          style={{
            fontFamily: 'var(--font-serif)',
            fontSize: 'clamp(1.5rem, 1.2rem + 1vw, 2rem)',
            margin: '0 0 0.75rem',
            color: 'var(--ink)',
          }}
        >
          From a single straight line to modern agentic AI
        </h2>

        <div className="takeaway-grid">
          <div className="takeaway-card">
            <h3>The same learning engine, smarter targets</h3>
            <p>
              From Part 1's U-shaped loss valley to Part 4's RLVR reasoning models, the underlying
              mechanism is still nudging weights downhill from feedback — what evolved is{' '}
              <em>what</em> we grade (next word → human preference → objective verifiable checks).
            </p>
          </div>
          <div className="takeaway-card">
            <h3>Feedback quality sets the ceiling</h3>
            <p>
              Wherever real-world feedback is fast and exact (math, code tests, proofs), both RL
              training and agentic loops race ahead. Expanding reliable feedback into fuzzier
              real-world tasks is where the next wave of AI progress lives.
            </p>
          </div>
        </div>

        <div style={{ marginTop: '1.5rem' }}>
          <button type="button" className="btn btn-soft" onClick={onGoToPart2}>
            ← Back to Part 3: How LLMs Work
          </button>
        </div>
      </section>
    </article>
  );
}
