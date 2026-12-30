import { useEffect, useState } from 'react';
import { Tab1ClassicML } from './pages/Tab1ClassicML';
import { Tab2NeuralNets } from './pages/Tab2NeuralNets';
import { Part2LLMs } from './pages/Part2LLMs';
import { Part3PostTraining } from './pages/Part3PostTraining';

type GuidePage = 'classic' | 'neural' | 'llms' | 'post';

const CHAPTERS_BY_PAGE: Record<GuidePage, { id: string; label: string }[]> = {
  classic: [
    { id: 'classic-1', label: '1. Regression' },
    { id: 'classic-2', label: '2. Classification' },
    { id: 'classic-3', label: '3. Clustering' },
    { id: 'classic-takeaway', label: 'Takeaways' },
  ],
  neural: [
    { id: 'neural-1', label: '1. Neurons & Bends' },
    { id: 'neural-2', label: '2. Backprop Lab' },
    { id: 'neural-3', label: '3. Layered Concepts' },
    { id: 'neural-takeaway', label: 'Takeaways' },
  ],
  llms: [
    { id: 'llm-1', label: '1. Words & Order' },
    { id: 'llm-2', label: '2. Self-Attention' },
    { id: 'llm-3', label: '3. Tiny LLM' },
    { id: 'llm-takeaway', label: 'Takeaways' },
  ],
  post: [
    { id: 'post-1', label: '1. SFT & RLHF' },
    { id: 'post-2', label: '2. Reasoning & RLVR' },
    { id: 'post-3', label: '3. Tools & Agents' },
    { id: 'post-takeaway', label: 'Takeaways' },
  ],
};

function readPageFromHash(): GuidePage {
  const h = window.location.hash.toLowerCase();
  if (h.startsWith('#post')) return 'post';
  if (h.startsWith('#llm')) return 'llms';
  if (h.startsWith('#neural')) return 'neural';
  return 'classic';
}

const PAGE_HASH: Record<GuidePage, string> = {
  classic: '#classic-ml',
  neural: '#neural-nets',
  llms: '#llms',
  post: '#post-training',
};

const PAGE_TITLE: Record<GuidePage, string> = {
  classic: 'How Machine Learning Works — Part 1: Classic ML',
  neural: 'How Neural Networks Work — Part 2: Deep Learning',
  llms: 'How LLMs Work — Part 3: Large Language Models',
  post: 'Beyond Next-Token Prediction — Part 4: RLHF, Reasoning & Agents',
};

export function App() {
  const [page, setPage] = useState<GuidePage>(() => readPageFromHash());
  const [activeId, setActiveId] = useState(CHAPTERS_BY_PAGE[readPageFromHash()][0].id);

  const chapters = CHAPTERS_BY_PAGE[page];

  useEffect(() => {
    const onHashChange = () => {
      setPage(readPageFromHash());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    document.title = PAGE_TITLE[page];
    setActiveId(CHAPTERS_BY_PAGE[page][0].id);
  }, [page]);

  useEffect(() => {
    const sections = chapters
      .map((c) => document.getElementById(c.id))
      .filter((el): el is HTMLElement => el !== null);
    if (sections.length === 0) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setActiveId(entry.target.id);
          }
        }
      },
      { rootMargin: '-25% 0px -60% 0px' }
    );
    sections.forEach((s) => observer.observe(s));
    return () => observer.disconnect();
  }, [chapters]);

  const navigateToPage = (nextPage: GuidePage) => {
    if (nextPage === page) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
      return;
    }
    setPage(nextPage);
    window.history.pushState(null, '', PAGE_HASH[nextPage]);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  return (
    <>
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="site-header">
        <div className="header-inner">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.7rem', flexWrap: 'wrap' }}>
            <a
              href={PAGE_HASH[page]}
              className="brand-mark"
              onClick={(e) => {
                e.preventDefault();
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
            >
              <span className="brand-dot" aria-hidden="true" />
              How ML Works
            </a>

            <div className="segmented" role="group" aria-label="Guide parts">
              <button
                type="button"
                aria-pressed={page === 'classic'}
                onClick={() => navigateToPage('classic')}
              >
                1. Classic ML
              </button>
              <button
                type="button"
                aria-pressed={page === 'neural'}
                onClick={() => navigateToPage('neural')}
              >
                2. Neural Nets
              </button>
              <button
                type="button"
                aria-pressed={page === 'llms'}
                onClick={() => navigateToPage('llms')}
              >
                3. LLMs
              </button>
              <button
                type="button"
                aria-pressed={page === 'post'}
                onClick={() => navigateToPage('post')}
              >
                4. Beyond Next-Token
              </button>
            </div>
          </div>

          <nav aria-label="Chapters">
            <ul className="chapter-nav">
              {chapters.map((ch) => (
                <li key={ch.id}>
                  <a
                    href={`#${ch.id}`}
                    className={activeId === ch.id ? 'active' : undefined}
                    aria-current={activeId === ch.id ? 'location' : undefined}
                  >
                    {ch.label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>

      <main id="main-content" className="essay-main">
        {page === 'classic' && <Tab1ClassicML onGoToNeuralNets={() => navigateToPage('neural')} />}
        {page === 'neural' && (
          <Tab2NeuralNets
            onGoToClassic={() => navigateToPage('classic')}
            onGoToLLMs={() => navigateToPage('llms')}
          />
        )}
        {page === 'llms' && (
          <Part2LLMs
            onGoToPart1={() => navigateToPage('neural')}
            onGoToPart3={() => navigateToPage('post')}
          />
        )}
        {page === 'post' && <Part3PostTraining onGoToPart2={() => navigateToPage('llms')} />}
      </main>

      <footer className="site-footer">
        <span>Built as a 100% browser-based interactive guide (zero server required).</span>
        <span>All models train and run live in real time on your device.</span>
      </footer>
    </>
  );
}
