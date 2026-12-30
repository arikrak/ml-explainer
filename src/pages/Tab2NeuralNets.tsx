import { Level2NeuralNet } from '../components/level2/Level2NeuralNet';
import { Level2BackpropLab } from '../components/neural/Level2BackpropLab';
import { Level3ConceptVision } from '../components/level3/Level3ConceptVision';
import { GoDeeper } from '../components/shared/GoDeeper';

interface Tab2NeuralNetsProps {
  onGoToClassic: () => void;
  onGoToLLMs: () => void;
}

export function Tab2NeuralNets({ onGoToClassic, onGoToLLMs }: Tab2NeuralNetsProps) {
  return (
    <article id="top">
      <section className="hero">
        <span className="hero-eyebrow">Part 2 · Neural Networks &amp; Deep Learning</span>
        <h1>How Neural Networks Learn Concepts Automatically</h1>
        <p className="hero-lead">
          Instead of asking humans to invent clever formulas like <code>x² + y²</code>, neural
          networks wire simple units together in layers so the machine discovers its own internal
          features. In three focused levels, see how neurons <strong>bend boundaries</strong>, how{' '}
          <strong>backpropagation</strong> trains every weight from mistakes, and how{' '}
          <strong>visual concepts</strong> emerge across layers.
        </p>
        <div className="hero-goals">
          <div className="goal-pill">
            <strong>1. Representation in layers</strong>
            Watch simple linear cuts + non-linear bends combine into rings, spirals, strokes, and
            handwritten digits.
          </div>
          <div className="goal-pill">
            <strong>2. Learning via backpropagation</strong>
            Step through a single mistake in slow motion to see how feedback flows backward through
            every connection.
          </div>
        </div>
      </section>

      {/* LEVEL 1: Neurons, Layers & Activations */}
      <section id="neural-1" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 1 · Neurons, Layers &amp; Activation Functions</p>
          <h2>Bending straight lines into complex shapes</h2>
          <p>
            A single neuron is just the linear model from Part 1: multiply inputs by tunable
            weights, add them up (plus a bias offset). Stacking multiple linear neurons still only
            draws a straight line — the secret ingredient is an <strong>activation function</strong>{' '}
            (like <em>ReLU</em>, which turns negative values into zero).
          </p>
          <p>
            That tiny non-linear bend lets each hidden neuron draw one folded cut, and lets later
            layers combine those cuts into rings, corners, and spirals. Every little square inside
            the network below is a miniature map of the same 2D grid on the right:{' '}
            <strong>blue</strong> shows where that neuron fires positively,{' '}
            <strong>orange/coral</strong> shows negative output, and <strong>white</strong> is the
            dividing boundary. You can even compare solving hard shapes with{' '}
            <strong>hand-crafted features</strong> (<code>X₁²</code>, <code>X₂²</code>,{' '}
            <code>X₁·X₂</code>) vs. <strong>adding hidden layers</strong>!
          </p>
        </div>

        <Level2NeuralNet />

        <GoDeeper title="Why Non-Linearity Beats Hand-Crafted Features at Scale">
          <h4>Why can't linear layers solve the Plant Survival ring?</h4>
          <p>
            Combining linear equations always collapses algebraically back into a single straight
            cut. Adding a tiny non-linear hinge like <strong>ReLU</strong> (<code>max(0, x)</code>)
            breaks that collapse: each neuron bends space along one edge, so 3 or 4 neurons can
            enclose a circle or carve out opposite corners (XOR).
          </p>
          <h4>Feature Engineering vs. Deep Learning</h4>
          <p>
            Try clicking <code>+ X₁²</code> and <code>+ X₂²</code> on the Plant Survival ring with
            zero hidden layers: the network solves it instantly! That mirrors Classic ML — great
            when a human knows the geometry in advance. Deep Learning replaces manual feature
            engineering with stacked hidden layers that automatically discover whatever features the
            data requires.
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>Okay — a network CAN represent complex shapes.</strong> But when there are dozens
          (or billions) of weights across multiple layers, how does the network actually figure out
          which weights to turn up and which to turn down?
        </div>
      </section>

      {/* LEVEL 2: Backpropagation Up Close */}
      <section id="neural-2" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 2 · Backpropagation Up Close</p>
          <h2>How one mistake teaches every layer in the network</h2>
          <p>
            Think of a multi-layer neural network like a company that builds 3D-printed toys across
            multiple teams: raw data goes to the <strong>Designers</strong> (hidden layer), who pass
            their work to the <strong>Executive</strong> (output layer) to make the final call.
          </p>
          <p>
            When a toy flops — or a training dot gets misclassified — <strong>backpropagation</strong>{' '}
            sends feedback <em>backward</em> through the chain. Connections that fired strongly
            toward the wrong answer receive the biggest blame; silent neurons (<code>0.00</code>)
            receive zero blame. Each hidden neuron then passes that exact feedback back to its own
            input weights, nudging every connection slightly downhill in one clean sweep.
          </p>
        </div>

        <Level2BackpropLab />

        <GoDeeper title="Why Backpropagation Scales to Billions of Weights">
          <h4>Why don't we just wiggle one weight at a time?</h4>
          <p>
            If a network has 10 billion weights, testing each weight individually to see if loss
            goes up or down would require 10 billion forward passes for a single training step.
            Backpropagation uses the calculus <em>chain rule</em> to reuse intermediate blame
            signals backward from output to input — computing the exact downhill nudge for{' '}
            <em>every single weight</em> in just one backward pass!
          </p>
          <h4>Why do silent ReLU neurons get zero blame?</h4>
          <p>
            When a ReLU neuron outputs <code>0.00</code> for a given dot, slightly changing its
            outgoing weight has zero effect on the prediction for that dot — so its local gradient
            is zero. It only learns on the dots where it actually fires!
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>From 2 coordinates to real images:</strong> Now let's wire up the exact same
          neurons to an 8×8 grid of 64 pixels — and watch real visual concepts build across multiple
          layers!
        </div>
      </section>

      {/* LEVEL 3: Layered Concepts vs. Machine Shortcuts */}
      <section id="neural-3" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 3 · Layered Concepts vs. Machine Shortcuts</p>
          <h2>How concepts build across layers — and why networks don't always think like humans</h2>
          <p>
            In a deeper network, early layers can detect simple building blocks (like a horizontal
            bar or diagonal slash), middle layers combine those blocks into higher-level concepts
            (like a <strong>Plus +</strong> or <strong>Cross X</strong>), and the final layer
            combines <em>those</em> into complex symbols (like a <strong>Star ✳</strong>). Each 8×8
            square below shows what visual pattern makes that neuron fire: <strong>blue</strong>{' '}
            pixels mean it looks for ink there, and <strong>orange/coral</strong> pixels mean it
            expects blank space.
          </p>
          <p>
            <strong>Here is the twist:</strong> there is <em>no guarantee</em> that a neural network
            trained from random noise will organize itself into neat human concepts. Backpropagation
            only cares about lowering error — so it often blends multiple clues into "alien"
            shortcuts that work just as accurately mathematically, even when they look puzzling to
            our eyes. Start with the clean 2-layer concept hierarchy below, then click{' '}
            <strong>Re-train From Random Noise</strong> to see the difference firsthand — and
            explore real handwritten digits in 3B and 3C.
          </p>
        </div>

        <Level3ConceptVision />

        <GoDeeper title="Superposition, Interpretability &amp; Real Vision Networks">
          <h4>Why do freely trained neurons look messy instead of neat human strokes?</h4>
          <p>
            Backpropagation only optimizes one number: prediction error. It has zero incentive to
            dedicate one neuron per human word. When a network has limited hidden neurons, it often
            packs <em>multiple</em> overlapping patterns into the same neurons — a phenomenon
            researchers call <strong>superposition</strong>.
          </p>
          <h4>How do AI researchers actually inspect real neural networks?</h4>
          <p>
            The three tools you just tried above are simplified versions of real mechanistic
            interpretability techniques: (1) visualizing what input pattern maximizes a neuron, (2)
            finding the real dataset examples that excite it most, and (3) <strong>ablation</strong>{' '}
            (muting a neuron to see which specific capability breaks).
          </p>
          <h4>How do real image models scale beyond 8×8 grids?</h4>
          <p>
            Modern vision models (like Convolutional Neural Networks and Vision Transformers) reuse
            small pattern detectors across every patch of a high-resolution image — so an edge, eye,
            or wheel detector works no matter where the object appears in the photo.
          </p>
        </GoDeeper>
      </section>

      {/* Takeaways + Next Part Card */}
      <section id="neural-takeaway" className="takeaway-section">
        <p className="chapter-kicker">Putting Part 2 Together</p>
        <h2
          style={{
            fontFamily: 'var(--font-serif)',
            fontSize: 'clamp(1.5rem, 1.2rem + 1vw, 2rem)',
            margin: '0 0 0.75rem',
            color: 'var(--ink)',
          }}
        >
          The two big ideas behind deep learning
        </h2>
        <div className="takeaway-grid">
          <div className="takeaway-card">
            <h3>Concepts live in layered combinations</h3>
            <p>
              With non-linear activations and stacked layers, neural networks invent their own
              building blocks — sometimes neat human-like strokes, sometimes clever mathematical
              shortcuts.
            </p>
          </div>
          <div className="takeaway-card">
            <h3>Backprop turns one mistake into global learning</h3>
            <p>
              Sending blame backward through every connection lets the exact same downhill rule from
              Level 1 train millions — or trillions — of weights simultaneously.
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
              Ready for Part 3?
            </div>
            <strong style={{ fontSize: '1.05rem', color: '#0f172a', display: 'block', marginBottom: 4 }}>
              From Neural Networks to Large Language Models (LLMs)
            </strong>
            <span style={{ fontSize: '0.88rem', color: '#334155' }}>
              See why fixed grids break on language, how words &amp; word order become numbers, how
              Self-Attention works, and test a live Tiny LLM on phrases it has never seen before.
            </span>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-soft" onClick={onGoToClassic}>
              ← Part 1: Classic ML
            </button>
            <button type="button" className="btn btn-primary" onClick={onGoToLLMs}>
              Continue to Part 3: LLMs →
            </button>
          </div>
        </div>
      </section>
    </article>
  );
}
