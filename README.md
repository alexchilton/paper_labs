# paper_labs

Eight landmark LLM papers, each rebuilt as one runnable notebook on a laptop.
Every notebook reproduces the paper's core mechanism at small scale, measures it, and ends with comprehension questions.
They do **not** reproduce the papers' headline numbers.
Each section 0 says what was scaled down.

Hardware used: Apple M4 Pro (MPS) and local models served by Ollama.
Nothing calls a cloud API.

## The notebooks

| # | Paper | What the notebook builds | Runs on |
|---|---|---|---|
| 01 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) | attention by hand, multi-head attention from scratch (checked against PyTorch), a tiny transformer that reverses digits | CPU |
| 02 | [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) (2020) | BM25 vs dense retrieval, closed-book vs RAG, RAG-Sequence marginalisation, index hot-swap | Ollama `qwen2.5:3b` + bge-small |
| 03 | [LoRA](https://arxiv.org/abs/2106.09685) (2021) | LoRA layer from scratch (checked against `peft`), rank sweep vs full fine-tuning on Qwen2.5-0.5B, ΔW spectrum | MPS |
| 04 | [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) (2022) | standard vs CoT vs the paper's two ablations, on GSM8K, across 0.5B–7B | Ollama `qwen2.5:*` |
| 05 | [InstructGPT / RLHF](https://arxiv.org/abs/2203.02155) (2022) | SFT → reward model → PPO on GPT-2, with a measurable "human", and reward hacking | MPS |
| 06 | [ReAct](https://arxiv.org/abs/2210.03629) (2022) | Thought/Action/Observation agent over an invented encyclopedia; standard, CoT, Act, ReAct | Ollama `qwen2.5:3b/7b` |
| 07 | [Lost in the Middle](https://arxiv.org/abs/2307.03172) (2023) | gold-document position sweep over 10/30/60 documents | Ollama `qwen2.5:3b/7b` |
| 08 | [DPO](https://arxiv.org/abs/2305.18290) (2023) | the derivation step by step, DPO loss from scratch, reward-vs-KL frontier against the PPO policies of 05 | MPS |

05 and 08 share their setup (`prefkit.py`); run 05 first so 08 can put the PPO points on its frontier plot.

## What the runs measured

All numbers are printed by the executed notebooks; one seed per arm unless stated.

* **01 Attention.** With positional encoding the model reverses 100.0% of 5,000 held-out sequences; without it, 31.8% per token — the bag-only floor is 30.1%.
  PyTorch's default embedding init times √d buries the positional signal: paper init passes 95% train accuracy by step 100, default init never does in 3,000 steps.
* **03 LoRA.** Untouched base 14.7% exact match. Rank 1 (67,584 trainable parameters, 0.014% of the model) 97.7%; rank 4 and above, and full fine-tuning, 100.0%.
  The task saturates, so ranks ≥ 4 cannot be told apart. The full fine-tune's ΔW keeps 45.9% of its energy in 4 directions (random matrix: 1.8%).
* **04 Chain-of-Thought** (150 GSM8K problems). CoT − standard: +34.7 (0.5B), +46.7 (1.5B), +12.7 (3B), +32.7 (7B) points — no sign of the paper's "emerges only at scale" on these instruction-tuned models.
  For 7B, writing the reasoning *after* the answer scores 40.0% vs 84.7% for CoT: the steps must come before the answer.
  The 3B model ignores the answer-only exemplars (1% format compliance), so its standard arm is not a clean baseline.
* **05 RLHF.** PPO with KL leash β = 0.1: true reward 0.628 → 0.954 at KL 8.4 nats. Without the leash (β = 0): 0.990 at KL 94.6,
  and 92.0% of samples repeat one word 5+ times ("inspiring inspiring inspiring …"); the reward model's ranking no longer tracks the true reward on those samples (Spearman −0.01 vs 0.64 on SFT samples).
* **06 ReAct** (69 questions). 7B: ReAct 91.3% vs Act 78.3%; the gain is on 6-search "deep compare" questions (67% vs 17%).
  3B: ReAct 68.1% vs Act 73.9% — the written thoughts hurt the smaller model. Closed-book scores 0% on every 2-hop and 3-hop question.
* **07 Lost in the Middle** (40 questions per point). 3B at 60 documents: gold first 88%, worst middle position 55%, last 62%. 7B at 60 documents: 98% / 92% / 85%.
  The effect is strong in the 3B model and grows with context length; the 7B model is nearly flat.
* **08 DPO.** DPO β = 0.1 reaches the same true reward as PPO β = 0.1 (0.954) at lower KL (6.0 vs 8.4 nats).
  Both the chosen and the rejected log-probs fall during training (β = 0.1: −9.1 and −16.3 nats).
* **02 RAG** (180 questions about invented towns, `qwen2.5:3b`). Closed-book 0.0%, BM25 top-3 73.9%, dense top-3 89.4%, oracle passage 98.9%.
  BM25 finds 98.9% of gold passages at rank 1 when the question reuses the passage's words, and 0.0% when it is paraphrased — it then ranks by filler words ("of", "the", "in").
  RAG-Sequence's weighted vote over 5 passages scored 80.0%, below plain concatenation of the top 3 (89.4%).
  Swapping the index flips answers from the old facts (96.7%) to the new ones (98.3%) with no training.

## Layout

```
src/            notebook sources (jupytext percent format) — edit these
notebooks/      generated, executed notebooks with outputs baked in
paperkit.py     Ollama call + resumable JSONL cache
prefkit.py      shared GPT-2 / IMDb preference setup for 05 and 08
scripts/build.sh          convert src/<name>.py and execute it; log to data/logs/<name>.log
scripts/show_outputs.py   print an executed notebook's text outputs
data/           caches, checkpoints, logs (gitignored; rebuilt on demand)
```

## Running

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m ipykernel install --user --name paper_labs
for m in 0.5b 1.5b 3b 7b; do ollama pull qwen2.5:$m; done   # for 02, 04, 06, 07
scripts/build.sh 07_lost_in_the_middle
```

Every slow step caches or checkpoints under `data/`, so rerunning a notebook resumes instead of recomputing.
LLM calls run at temperature 0 with a fixed seed; MPS training is not bit-for-bit deterministic across reruns.
