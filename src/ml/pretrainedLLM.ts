import { encodeTokens, TRAINING_CORPUS } from './llmCorpus';
import { TinyTransformer } from './tinyTransformer';

let cachedModel: TinyTransformer | null = null;
let cachedEncodedCorpus: number[][] | null = null;

export function getEncodedTrainingCorpus(): number[][] {
  if (!cachedEncodedCorpus) {
    cachedEncodedCorpus = TRAINING_CORPUS.map((s) => encodeTokens(s, true));
  }
  return cachedEncodedCorpus;
}

export function createTrainedTinyLLM(seed = 42, epochs = 45): TinyTransformer {
  const model = new TinyTransformer({ seed });
  const corpus = getEncodedTrainingCorpus();
  for (let e = 0; e < epochs; e++) {
    model.trainEpoch(corpus, {
      learningRate: 0.035,
      weightDecay: 0.005,
      batchSize: 16,
    });
  }
  return model;
}

/** Shared pre-trained Tiny LLM instance for Level 4 (Embeddings) and Level 5 (Live Attention) */
export function getSharedTinyLLM(): TinyTransformer {
  if (!cachedModel) {
    cachedModel = createTrainedTinyLLM(42, 45);
  }
  return cachedModel;
}
