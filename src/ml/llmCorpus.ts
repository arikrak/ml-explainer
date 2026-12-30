export const LLM_VOCAB = [
  '<BOS>',
  'the',
  'dog',
  'cat',
  'bird',
  'mouse',
  'saw',
  'chased',
  'and',
  'barked',
  'flew',
  'hid',
  'ran',
  'near',
  'tree',
  'river',
  '.',
] as const;

export type VocabWord = (typeof LLM_VOCAB)[number];

export const VOCAB_TO_ID: Record<string, number> = Object.fromEntries(
  LLM_VOCAB.map((w, i) => [w, i])
);

export type WordCategory = 'animal' | 'verb' | 'action' | 'place' | 'glue';

export const WORD_CATEGORY: Record<string, WordCategory> = {
  dog: 'animal',
  cat: 'animal',
  bird: 'animal',
  mouse: 'animal',
  saw: 'verb',
  chased: 'verb',
  barked: 'action',
  flew: 'action',
  hid: 'action',
  ran: 'action',
  tree: 'place',
  river: 'place',
  the: 'glue',
  and: 'glue',
  near: 'glue',
  '.': 'glue',
};

export interface HeldOutTestCase {
  prompt: string[];
  expectedWord: string;
  explanation: string;
}

/**
 * Phrases that are DELIBERATELY EXCLUDED from the training corpus so we can
 * genuinely prove the Tiny Transformer generalizes to combinations it never saw!
 */
export const HELD_OUT_UNSEEN_PROMPTS: HeldOutTestCase[] = [
  {
    prompt: ['the', 'bird', 'saw', 'the', 'mouse', 'and'],
    expectedWord: 'flew',
    explanation:
      'The model saw "bird saw the cat/dog and flew" and "dog saw the mouse and barked", but never "bird saw the mouse and". It generalizes by locking attention onto "bird".',
  },
  {
    prompt: ['the', 'mouse', 'saw', 'the', 'dog', 'and'],
    expectedWord: 'hid',
    explanation:
      'Never appeared in training! Because "dog" and "cat" live in the same region of meaning space and attention looks back at "mouse", it still predicts "hid".',
  },
  {
    prompt: ['the', 'dog', 'chased', 'the', 'mouse', 'and'],
    expectedWord: 'barked',
    explanation:
      'Never appeared in training! Combines the "chased" verb structure with "mouse" as object, yet attention still jumps back to "dog" to pick "barked".',
  },
  {
    prompt: ['the', 'cat', 'saw', 'the', 'bird', 'and'],
    expectedWord: 'ran',
    explanation:
      'Never appeared in training! Even with "bird" sitting right before "and", attention ignores the distractor and follows the subject "cat".',
  },
];

const HELD_OUT_KEYS = new Set(HELD_OUT_UNSEEN_PROMPTS.map((h) => h.prompt.join(' ')));

const SUBJECT_ACTION: Record<string, string> = {
  dog: 'barked',
  bird: 'flew',
  mouse: 'hid',
  cat: 'ran',
};

const ANIMALS = ['dog', 'cat', 'bird', 'mouse'] as const;
const VERBS = ['saw', 'chased'] as const;
const PLACES = ['tree', 'river'] as const;

/**
 * Clean, grammatical storybook micro-corpus (~70 sentences) with deliberate gaps
 * (HELD_OUT_UNSEEN_PROMPTS) so generalization to novel combinations is 100% genuine.
 */
export function buildTrainingCorpus(): string[][] {
  const sentences: string[][] = [];

  // 1. Long-range subject -> action sentences: "the <subj> <verb> the <obj> and <action> ."
  //    (Excludes every prompt in HELD_OUT_UNSEEN_PROMPTS!)
  for (const subj of ANIMALS) {
    for (const verb of VERBS) {
      for (const obj of ANIMALS) {
        if (subj === obj) continue;
        const prefix = `the ${subj} ${verb} the ${obj} and`;
        if (HELD_OUT_KEYS.has(prefix)) continue;
        sentences.push(['the', subj, verb, 'the', obj, 'and', SUBJECT_ACTION[subj], '.']);
      }
    }
  }

  // 2. Simple action + place sentences so the model also generates varied short sentences
  for (const subj of ANIMALS) {
    for (const place of PLACES) {
      sentences.push(['the', subj, SUBJECT_ACTION[subj], 'near', 'the', place, '.']);
    }
  }

  // 3. Direct transitive sentences with places (excluding one combo "bird chased the mouse" for novelty)
  const chasePairs: [string, string, string][] = [
    ['dog', 'cat', 'tree'],
    ['dog', 'cat', 'river'],
    ['cat', 'mouse', 'tree'],
    ['cat', 'mouse', 'river'],
    ['bird', 'cat', 'tree'],
    ['dog', 'bird', 'river'],
    ['mouse', 'cat', 'tree'],
    ['cat', 'dog', 'river'],
  ];
  for (const [subj, obj, place] of chasePairs) {
    sentences.push(['the', subj, 'chased', 'the', obj, 'near', 'the', place, '.']);
  }

  // 4. Short clean endings
  for (const subj of ANIMALS) {
    sentences.push(['the', subj, SUBJECT_ACTION[subj], '.']);
  }

  return sentences;
}

export const TRAINING_CORPUS: string[][] = buildTrainingCorpus();

const TRAINING_STRINGS: string[] = TRAINING_CORPUS.map((s) => s.join(' '));

/** Returns true if this exact sequence of 3+ words NEVER appeared contiguously in the training corpus */
export function isUnseenPhrase(words: string[]): boolean {
  const cleaned = words.filter((w) => w !== '<BOS>');
  if (cleaned.length < 3) return false;
  const needle = cleaned.join(' ');
  return !TRAINING_STRINGS.some((s) => s.includes(needle));
}

export function encodeTokens(words: string[], prependBos = true): number[] {
  const ids: number[] = prependBos ? [0] : [];
  for (const w of words) {
    const id = VOCAB_TO_ID[w];
    if (id !== undefined) ids.push(id);
  }
  return ids;
}
