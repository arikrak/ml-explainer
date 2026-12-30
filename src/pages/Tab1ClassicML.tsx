import { Level1CurveFitting } from '../components/level1/Level1CurveFitting';
import { Level2Classification } from '../components/classic/Level2Classification';
import { Level3Clustering } from '../components/classic/Level3Clustering';
import { GoDeeper } from '../components/shared/GoDeeper';

interface Tab1ClassicMLProps {
  onNavigatePage: (page: 'classic' | 'neural' | 'llms' | 'post') => void;
}

const GUIDE_ROADMAP: {
  page: 'classic' | 'neural' | 'llms' | 'post';
  part: string;
  title: string;
  summary: string;
}[] = [
  {
    page: 'classic',
    part: 'Part 1',
    title: 'Classic ML',
    summary: 'Fitting lines & curves, Yes/No probabilities (Logistic Regression), and unlabeled clustering.',
  },
  {
    page: 'neural',
    part: 'Part 2',
    title: 'Neural Nets',
    summary: 'Bending boundaries with activations, slow-motion backpropagation, and multi-layer visual concepts.',
  },
  {
    page: 'llms',
    part: 'Part 3',
    title: 'LLMs',
    summary: 'Word & position embeddings, self-attention, and a live Tiny LLM generalizing to unseen phrases.',
  },
  {
    page: 'post',
    part: 'Part 4',
    title: 'Beyond Next-Token',
    summary: 'RLHF & sycophancy, verifiable reasoning (RLVR) & test-time compute, and agentic tool loops.',
  },
];

export function Tab1ClassicML({ onNavigatePage }: Tab1ClassicMLProps) {
  return (
    <article id="top">
      {/* Overall Guide Intro Banner across all 4 tabs */}
      <section
        aria-label="Guide overview"
        style={{
          maxWidth: 920,
          margin: '2rem auto 0',
          padding: '1.5rem 1.65rem',
          borderRadius: 16,
          background: 'linear-gradient(135deg, #f8fbff 0%, #ffffff 65%)',
          border: '1px solid #dbeafe',
          boxShadow: '0 6px 24px -14px rgba(37, 99, 235, 0.14)',
        }}
      >
        <div
          style={{
            display: 'flex',
            alignItems: 'baseline',
            justifyContent: 'space-between',
            gap: '0.75rem',
            flexWrap: 'wrap',
            marginBottom: '0.45rem',
          }}
        >
          <span className="hero-eyebrow" style={{ marginBottom: 0 }}>
            How AI Works · 4-Part Interactive Guide
          </span>
          <span style={{ fontSize: '0.78rem', color: '#64748b', fontWeight: 500 }}>
            12 live browser labs · No math background required
          </span>
        </div>
        <p style={{ margin: '0.35rem 0 1rem', fontSize: '0.97rem', color: '#334155', lineHeight: 1.6 }}>
          This interactive guide builds intuition for modern AI from the ground up — starting with
          fitting a single straight line and building step by step to neural networks, Large Language
          Models, reasoning models, and tool-using agents. Start below with Part 1, or jump straight
          to any tab:
        </p>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))',
            gap: '0.65rem',
          }}
        >
          {GUIDE_ROADMAP.map((item) => {
            const isCurrent = item.page === 'classic';
            return (
              <button
                key={item.page}
                type="button"
                onClick={() => {
                  if (isCurrent) {
                    document.getElementById('part-1-intro')?.scrollIntoView({ behavior: 'smooth' });
                  } else {
                    onNavigatePage(item.page);
                  }
                }}
                style={{
                  textAlign: 'left',
                  padding: '0.7rem 0.8rem',
                  borderRadius: 10,
                  border: isCurrent ? '1.5px solid #2563eb' : '1px solid #e2e8f0',
                  background: isCurrent ? '#eff6ff' : '#ffffff',
                  cursor: 'pointer',
                  fontFamily: 'inherit',
                  transition: 'border-color 140ms ease, box-shadow 140ms ease',
                }}
              >
                <div
                  style={{
                    fontSize: '0.7rem',
                    fontWeight: 700,
                    textTransform: 'uppercase',
                    letterSpacing: '0.06em',
                    color: isCurrent ? '#1d4ed8' : '#64748b',
                    marginBottom: 2,
                  }}
                >
                  {item.part} {isCurrent ? '· You are here' : '→'}
                </div>
                <div style={{ fontSize: '0.9rem', fontWeight: 700, color: '#0f172a', marginBottom: 3 }}>
                  {item.title}
                </div>
                <div style={{ fontSize: '0.77rem', color: '#475569', lineHeight: 1.45 }}>
                  {item.summary}
                </div>
              </button>
            );
          })}
        </div>
      </section>

      <section id="part-1-intro" className="hero" style={{ paddingTop: '2.5rem' }}>
        <span className="hero-eyebrow">Part 1 · Classic Machine Learning</span>
        <h1>How Machines Learn Patterns From Data</h1>
        <p className="hero-lead">
          Before deep neural networks and ChatGPT, classic machine learning solved thousands of
          real-world problems using clean, interpretable math on structured data. In three hands-on
          levels, explore the three foundational pillars of classic ML: predicting a{' '}
          <strong>number</strong>, predicting a <strong>category</strong>, and discovering{' '}
          <strong>hidden groups</strong> without labels.
        </p>
        <div className="hero-goals">
          <div className="goal-pill">
            <strong>1. Learning = minimizing error</strong>
            Feel how Loss Valleys and Gradient Descent automatically tune parameters from examples
            rather than hand-coded rules.
          </div>
          <div className="goal-pill">
            <strong>2. Supervised vs. Unsupervised</strong>
            See the difference between learning from labeled answers (Regression &amp;
            Classification) and finding groups with zero labels (Clustering).
          </div>
        </div>
      </section>

      {/* LEVEL 1: Regression */}
      <section id="classic-1" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 1 · Regression &amp; Gradient Descent</p>
          <h2>Fitting a line — and rolling downhill to the best answer</h2>
          <p>
            Suppose you have a chart of people's heights and weights and want to predict weight from
            height. A single straight line already captures the pattern surprisingly well. To judge
            how good any line is, we measure the vertical gap between each dot and the line, square
            those gaps so big misses hurt more, and average them into one number: the{' '}
            <strong>Loss</strong> (error).
          </p>
          <p>
            Finding the best line now becomes a simple game: adjust the line's knob (its{' '}
            <em>slope</em>) until the Loss hits the bottom of the U-shaped valley. That automatic
            downhill walk — checking which direction slopes downward and taking a step — is{' '}
            <strong>Gradient Descent</strong>, the core optimization engine behind neural networks
            and modern AI.
          </p>
        </div>

        <Level1CurveFitting />

        <GoDeeper title="Loss Functions, Gradients &amp; Why Curves Overfit">
          <h4>Why do we square the errors?</h4>
          <p>
            If you just averaged raw gaps (some positive, some negative), mistakes above and below
            the line would cancel each other out. Squaring every gap turns all errors positive,
            penalizes big misses much harder than tiny ones, and creates a smooth U-shaped valley
            with a single clean bottom.
          </p>
          <h4>What is the "gradient" you see in Stage 1A?</h4>
          <p>
            The short orange tangent line touching the dot shows the local slope of the error
            valley. When the valley wall is steep, the gradient is large — so Gradient Descent takes a
            confident step downhill. As the dot nears the flat bottom, the gradient shrinks toward
            zero, naturally slowing the steps to a gentle stop.
          </p>
          <h4>Why does the Train vs. Test split matter so much?</h4>
          <p>
            A flexible model (like a Degree-8 polynomial) has enough knobs to bend through every
            single training dot — including random measurement noise. Holding back unseen test dots
            acts like a final exam the model never studied for, revealing the moment extra
            flexibility stops learning the true pattern and starts memorizing noise.
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>What if you aren't predicting a number?</strong> Many real-world ML tasks aren't
          about estimating weight or price — they're Yes/No decisions like <em>"Is this email spam?"</em>{' '}
          or <em>"Will this loan be repaid?"</em> That requires our next classic model.
        </div>
      </section>

      {/* LEVEL 2: Classification & Logistic Regression */}
      <section id="classic-2" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 2 · Classification &amp; Logistic Regression</p>
          <h2>Predicting Yes/No probabilities with an S-curve</h2>
          <p>
            If you try to fit a regular straight line to Yes/No data (<code>1 = Spam</code>,{' '}
            <code>0 = Not Spam</code>), two things go wrong immediately: the line shoots past 100%
            and below 0%, and a couple of extreme spam outliers tilt the whole line off-target.
          </p>
          <p>
            <strong>Logistic Regression</strong> fixes this by wrapping the straight line inside a
            smooth <strong>S-shaped logistic curve</strong> that squeezes every score cleanly
            between 0% and 100%. Once you have a probability, you simply pick a cutoff threshold
            (like 50% or 80%) to balance false alarms against missed spam.
          </p>
        </div>

        <Level2Classification />

        <GoDeeper title="How the S-Curve Works &amp; The Feature-Engineering Bottleneck">
          <h4>Why doesn't an extreme outlier break Logistic Regression?</h4>
          <p>
            Once an obvious spam email sits far to the right on the S-curve, the model already
            predicts <code>99.99%</code> spam — so its error is essentially zero! Unlike a straight
            line (which gets heavily penalized for shooting above 1.0), the S-curve gently flattens
            out at 100% and focuses its gradient right on the tricky borderline cases.
          </p>
          <h4>Why do real systems tune the cutoff threshold away from 50%?</h4>
          <p>
            Not all mistakes cost the same. Blocking an important job offer as spam (a{' '}
            <em>False Alarm</em>) hurts far more than letting one extra ad into your inbox (
            <em>Missed Spam</em>), so spam filters use a higher cutoff (like 80%+). Medical cancer
            screenings do the opposite — lowering the cutoff so they never miss a real case.
          </p>
          <h4>Why was "feature engineering" the biggest bottleneck in classic ML?</h4>
          <p>
            As Stage 2B shows, a classic linear classifier can solve a ring <em>only</em> if a human
            cleverly invents the right input formula (<code>x² + y²</code>). For decades, winning at
            ML meant engineers manually dreaming up clever features — until deep neural networks
            learned how to invent their own features directly from raw pixels and words.
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>What if nobody gives you any labels at all?</strong> Both Regression and
          Classification are <em>supervised learning</em> — they need examples with known answers.
          Classic ML's third great pillar learns patterns from completely unlabeled data.
        </div>
      </section>

      {/* LEVEL 3: Unsupervised Clustering */}
      <section id="classic-3" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 3 · Unsupervised Learning (K-Means Clustering)</p>
          <h2>Discovering hidden groups without any labels</h2>
          <p>
            Suppose an online store has thousands of shoppers' visit frequency and average spend,
            with no pre-assigned labels. <strong>Unsupervised learning</strong> asks the machine to
            discover natural structure on its own.
          </p>
          <p>
            <strong>K-Means Clustering</strong> is the classic workhorse for this. You choose how
            many groups (<code>K</code>) to look for, drop <code>K</code> starting centers onto the
            map, and repeat a simple two-beat dance: assign every dot to its closest center, then
            slide each center to the middle of its dots. Watch how cleanly groups emerge — and try{' '}
            <strong>Concentric Rings</strong> to see where simple distance clustering breaks down.
          </p>
        </div>

        <Level3Clustering />

        <GoDeeper title="Why Unsupervised Learning Paved the Way for Modern AI">
          <h4>Why do starting centers sometimes land in a worse grouping?</h4>
          <p>
            Try dragging two numbered centers into the same blob and stepping forward: K-Means can
            get stuck in a <em>local minimum</em> — a decent-but-not-best solution where moving any
            single center doesn't immediately improve spread. In practice, systems run K-Means from
            several smart starting guesses (called <em>k-means++</em>) and keep the tightest fit.
          </p>
          <h4>How does classic clustering connect to modern LLMs?</h4>
          <p>
            Labeling millions of examples by hand is expensive. Unsupervised learning introduced the
            radical idea that machines can discover rich structure directly from raw, unlabeled
            data. Modern LLMs supercharge that same idea ("self-supervised learning") — learning
            grammar, facts, and concepts from trillions of unlabeled internet words.
          </p>
        </GoDeeper>
      </section>

      {/* Takeaways + Bridge to Tab 2 */}
      <section id="classic-takeaway" className="takeaway-section">
        <p className="chapter-kicker">Putting Part 1 Together</p>
        <h2
          style={{
            fontFamily: 'var(--font-serif)',
            fontSize: 'clamp(1.5rem, 1.2rem + 1vw, 2rem)',
            margin: '0 0 0.75rem',
            color: 'var(--ink)',
          }}
        >
          Classic ML's strength — and its ceiling
        </h2>
        <div className="takeaway-grid">
          <div className="takeaway-card">
            <h3>Simple, fast, and interpretable</h3>
            <p>
              On clean tables and spreadsheets (prices, spam scores, customer segments), classic ML
              methods are fast, transparent, and still widely used every day.
            </p>
          </div>
          <div className="takeaway-card">
            <h3>The ceiling: raw pixels, audio, and text</h3>
            <p>
              Classic ML needs humans to engineer the right numeric features. Nobody can hand-write
              a clean formula like <code>x² + y²</code> to recognize a handwritten digit or a cat
              photo — which is where Neural Networks take over.
            </p>
          </div>
        </div>

        <div
          style={{
            marginTop: '1.75rem',
            padding: '1.25rem 1.35rem',
            borderRadius: 14,
            background: '#eff6ff',
            border: '1.5px solid #bfdbfe',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '1rem',
            flexWrap: 'wrap',
          }}
        >
          <div style={{ maxWidth: 480 }}>
            <div className="chapter-kicker" style={{ marginBottom: 4 }}>
              Ready for Part 2?
            </div>
            <strong style={{ fontSize: '1.05rem', color: '#0f172a', display: 'block', marginBottom: 4 }}>
              Neural Networks: Learned Features, Backpropagation &amp; Visual Concepts
            </strong>
            <span style={{ fontSize: '0.88rem', color: '#334155' }}>
              See how layering simple neurons + activation functions bends space automatically, step
              through backpropagation in slow motion, and peek inside a multi-layer vision network.
            </span>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => onNavigatePage('neural')}>
            Continue to Part 2: Neural Nets →
          </button>
        </div>
      </section>
    </article>
  );
}
