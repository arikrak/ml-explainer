import { Level4WordEncoding } from '../components/llm/Level4WordEncoding';
import { Level5SelfAttention } from '../components/llm/Level5SelfAttention';
import { Level6TinyLLM } from '../components/llm/Level6TinyLLM';
import { GoDeeper } from '../components/shared/GoDeeper';

interface Part2LLMsProps {
  onGoToPart1: () => void;
  onGoToPart3: () => void;
}

export function Part2LLMs({ onGoToPart1, onGoToPart3 }: Part2LLMsProps) {
  return (
    <article id="top">
      {/* Hero */}
      <section className="hero">
        <span className="hero-eyebrow">Part 3 · Large Language Models</span>
        <h1>How Large Language Models Understand Order &amp; Context</h1>
        <p className="hero-lead">
          In Part 2, neural networks learned patterns inside a fixed 8×8 grid. Language is much
          trickier: sentences vary in length, swapping two words flips the meaning, and key clues
          can sit far earlier in a sentence. Here are the three ideas that turned regular neural
          networks into modern LLMs — ending with a real tiny LLM you can run and train right here.
        </p>
        <div className="hero-goals">
          <div className="goal-pill">
            <strong>1. Encoding meaning &amp; word order</strong>
            Turn words into coordinates in meaning space, then stamp each word with its position so
            order is visible to the math.
          </div>
          <div className="goal-pill">
            <strong>2. Context &amp; unseen phrases</strong>
            Watch Self-Attention look back across a sentence — and test a live Tiny LLM on phrases
            it has literally never seen before.
          </div>
        </div>
      </section>

      {/* LEVEL 1 */}
      <section id="llm-1" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 1 · The Language Problem, Embeddings &amp; Position</p>
          <h2>Why regular neural nets break on language — and how words become numbers</h2>
          <p>
            A regular neural network expects a fixed-size input grid (like 64 pixels). Text doesn't
            fit neatly in a grid: a sentence might be 3 words or 300 words, and the exact same words
            in a different order (<em>"the dog chased the cat"</em> vs.{' '}
            <em>"the cat chased the dog"</em>) mean opposite things.
          </p>
          <p>
            To solve this, language models encode every word in two steps. First, each word gets a
            learned list of numbers called an <strong>embedding</strong> — coordinates in a "meaning
            space" where words that play similar roles naturally cluster together. Second, the model
            adds a <strong>position stamp</strong> (Slot #1, Slot #2, Slot #3…) so the network can
            tell where each word sits in the sentence.
          </p>
        </div>

        <Level4WordEncoding />

        <GoDeeper title="Subword Tokens, High-Dimensional Meaning &amp; Why Order Matters">
          <h4>Do real LLMs embed whole words or pieces of words?</h4>
          <p>
            Our tiny demo uses 16 whole words, while production LLMs split text into ~50,000–200,000{' '}
            <strong>subword tokens</strong> (common words stay intact; rare words split into chunks
            like <code>un</code> + <code>believ</code> + <code>able</code>). That keeps the
            vocabulary manageable while handling any word, typo, or code identifier.
          </p>
          <h4>Why does meaning space use thousands of dimensions instead of 2?</h4>
          <p>
            In 2D, a word only has room for two directions (like left/right and up/down). In
            4,096+ dimensions, the same word vector can simultaneously encode part of speech, tense,
            topic, sentiment, formality, and dozens of subtle relationships — which is how
            generalization across related words becomes so rich.
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>One piece is still missing:</strong> Even with embeddings and position stamps,
          each word is still sitting in its own separate slot. How does a word near the end of a
          sentence actually <em>look back</em> and grab context from an important word 5 slots
          earlier?
        </div>
      </section>

      {/* LEVEL 2 */}
      <section id="llm-2" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 2 · Self-Attention</p>
          <h2>Words looking back at each other for context</h2>
          <p>
            <strong>Self-Attention</strong> is the core invention behind the Transformer
            architecture (the "T" in GPT). Before predicting the next word, the current word scores
            every earlier word in the sentence to ask: <em>"Which earlier words matter most right now?"</em>{' '}
            It then blends those relevant words' information into its own representation.
          </p>
          <p>
            Because every word can connect directly to any earlier word in one hop, self-attention
            solves two massive language problems at once: it can jump right over distractors to
            track distant subjects, and it shifts ambiguous words (like <em>river bank</em> vs.{' '}
            <em>money bank</em>) into the right meaning based on context.
          </p>
        </div>

        <Level5SelfAttention />

        <GoDeeper title="Queries, Keys &amp; Values — How Self-Attention Computes Relevance">
          <h4>How does a word decide which earlier words to attend to?</h4>
          <p>
            Under the hood, each word generates three small vectors: a <strong>Query</strong>{' '}
            (<em>"what am I looking for?"</em>), a <strong>Key</strong> (<em>"what do I contain?"</em>),
            and a <strong>Value</strong> (<em>"what information should I send if picked?"</em>).
            Comparing the current word's Query against every earlier word's Key produces the
            attention percentages you saw on the blue arcs above!
          </p>
          <h4>Why do real Transformers use "Multi-Head" Attention?</h4>
          <p>
            Our Tiny LLM uses 1 attention head. Real LLMs run 16–128 attention heads in parallel
            inside every layer — so one head can track who the grammatical subject is, another can
            track pronouns, another can match closing brackets in code, and another can resolve word
            meanings all at the exact same time.
          </p>
        </GoDeeper>

        <div className="bridge-callout">
          <strong>Now wire all the pieces together:</strong> Take Word Embeddings + Position Stamps
          (Level 1) → Self-Attention (Level 2) → a tiny Feed-Forward Neural Net (just like Part 2!)
          → Next-Word Prediction. That complete loop is a real <strong>Transformer LLM</strong>.
        </div>
      </section>

      {/* LEVEL 3 */}
      <section id="llm-3" className="chapter">
        <div className="prose-col">
          <p className="chapter-kicker">Level 3 · A Live Tiny LLM</p>
          <h2>Generate sentences — and test phrases it has never seen before</h2>
          <p>
            Below is a genuine, miniature Transformer trained purely on next-word prediction across
            a small storybook corpus of 16 words. Like real LLMs, it generates text one token at a
            time: at each step it predicts a probability for every word in its vocabulary, picks
            one, appends it to the sentence, and repeats.
          </p>
          <p>
            <strong>How can an LLM answer phrases it never saw during training?</strong> We
            deliberately held out several valid word combinations (like{' '}
            <em>"the bird saw the mouse and"</em>) from the training sentences below. Because
            embeddings place similar words (<code>cat</code>, <code>dog</code>, <code>mouse</code>)
            in the same neighborhood — and self-attention learns the reusable rule{' '}
            <em>"look back at the subject in Slot #2"</em> instead of memorizing whole sentences —
            the model generalizes smoothly to brand-new combinations. Try the{' '}
            <strong>Unseen Phrases</strong> below, toggle <strong>Word Order (Position) OFF</strong>{' '}
            to see it break, or reset the model and watch it learn from scratch!
          </p>
        </div>

        <Level6TinyLLM />

        <GoDeeper title="Generalization, Sampling Temperature &amp; Scaling to Frontier LLMs">
          <h4>Why didn't the Tiny LLM need to see "the bird saw the mouse and" in training?</h4>
          <p>
            Because it learned two reusable patterns separately: (1) <code>mouse</code> lives in the
            same animal embedding neighborhood as <code>cat</code> and <code>dog</code>, and (2)
            Self-Attention learned to attend from <code>and</code> back to Slot #2 regardless of
            which animal sits in Slot #5. Composing learned building blocks beats lookup tables!
          </p>
          <h4>What does the Creativity (Temperature) slider actually do?</h4>
          <p>
            Before picking the next word, the model divides its raw scores by the{' '}
            <strong>Temperature</strong>. Low temperature (<code>0.15</code>) sharpens the tallest
            bar toward 100% (predictable, focused); high temperature (<code>1.5</code>) flattens the
            bars so lower-probability words get sampled more often (creative — or chaotic!).
          </p>
        </GoDeeper>
      </section>

      {/* Takeaways + Bridge to Part 4 */}
      <section id="llm-takeaway" className="takeaway-section">
        <p className="chapter-kicker">Putting Part 3 Together</p>
        <h2
          style={{
            fontFamily: 'var(--font-serif)',
            fontSize: 'clamp(1.5rem, 1.2rem + 1vw, 2rem)',
            margin: '0 0 0.75rem',
            color: 'var(--ink)',
          }}
        >
          From next-word prediction to real AI assistants
        </h2>

        <div className="takeaway-grid">
          <div className="takeaway-card">
            <h3>Order + Attention = Generalization</h3>
            <p>
              Embeddings group related words, position stamps encode word order, and self-attention
              routes information across long distances. Together, they let a Transformer handle
              unseen combinations rather than just reciting memorized text.
            </p>
          </div>
          <div className="takeaway-card">
            <h3>Coming next: Beyond next-word prediction</h3>
            <p>
              Notice that this pre-trained Tiny LLM only knows how to <em>continue a story</em> — it
              doesn't yet know how to follow instructions, answer questions helpfully, or refuse bad
              requests. That takes post-training methods (like instruction tuning &amp; RLHF).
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
              Ready for Part 4?
            </div>
            <strong style={{ fontSize: '1.05rem', color: '#0f172a', display: 'block', marginBottom: 4 }}>
              Beyond Next-Token Prediction: RLHF, Reasoning &amp; Agents
            </strong>
            <span style={{ fontSize: '0.88rem', color: '#334155' }}>
              Play human rater to train a live Reward Model, watch RLVR teach backtracking on math
              and code, and step inside an agentic tool loop.
            </span>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-soft" onClick={onGoToPart1}>
              ← Part 2: Neural Nets
            </button>
            <button type="button" className="btn btn-primary" onClick={onGoToPart3}>
              Continue to Part 4: Beyond Next-Token →
            </button>
          </div>
        </div>
      </section>
    </article>
  );
}
