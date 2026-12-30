# How Machine Learning Works — Interactive Visual Guide

A 100% browser-based interactive visual explainer walking through modern AI in four progressive parts (12 interactive labs, zero backend required):

1. **Classic ML (`#classic-ml`)** — Regression & Gradient Descent, Classification & Logistic Regression, Unsupervised Clustering (K-Means)
2. **Neural Nets (`#neural-nets`)** — Neurons, Layers & Activations (with Feature Engineering vs. Depth), Backpropagation Up Close, Layered Concepts vs. Machine Shortcuts (8×8 Shapes & Real Handwritten Digits)
3. **LLMs (`#llms`)** — Words & Position Embeddings, Self-Attention, Live 16-Word Tiny Transformer (with Unseen-Phrase Generalization)
4. **Beyond Next-Token (`#post-training`)** — SFT & RLHF (Live Reward Model & Sycophancy Trap), Reasoning & RLVR (Math & Code Verifiers + Test-Time Compute), Search, Tools & the Agentic Loop

## Local Development

```bash
npm install
npm run dev      # Start local dev server
npm test         # Run unit tests (16 tests across all engines)
npm run build    # Build static production bundle into dist/
```

## Deploying Free from GitHub

- **GitHub Pages (automatic via included workflow):** Push to `main`, then open **Settings → Pages → Source** and choose **GitHub Actions**. Every push to `main` builds and publishes automatically. Add a custom domain (e.g. `ml.zappable.com`) right in **Settings → Pages → Custom domain**.
- **Cloudflare Pages / Netlify / Vercel:** Connect this repo with Build Command `npm run build` and Output Directory `dist`.
