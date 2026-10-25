"""Shared setup for the two preference-learning labs (05 InstructGPT/RLHF, 08 DPO).

The DPO paper's controlled experiment: steer GPT-2 to write *positive* movie reviews.

* prompts   - the first few words of real IMDb reviews
* policy    - GPT-2 (124M), first fine-tuned on IMDb text ("SFT", step 1 of InstructGPT)
* the human - a sentiment classifier (distilbert-imdb). It plays the labeller: shown two
              completions, it prefers the more positive one. Because we can also ask it for a
              score, we can measure the *true* reward of any policy - which real RLHF cannot.

Everything slow is cached under data/pref/ and resumes:
  sft/                - the SFT model (checkpointed every 100 steps, resumable)
  pairs.jsonl         - preference pairs sampled from the SFT model
"""

from __future__ import annotations

import json, math, random, re, time
from pathlib import Path

import torch
import torch.nn.functional as F

from paperkit import DATA, device

PREF = DATA / "pref"
PREF.mkdir(exist_ok=True)
DEV = device()
GEN_TOKENS = 32          # every completion is exactly this long (EOS suppressed), so lengths never differ between arms
CLASSIFIER = "lvwerra/distilbert-imdb"


def _clean(t):
    return re.sub(r"<br\s*/?>", " ", t).replace("  ", " ").strip()


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def prompts(split="train", n=2000, seed=0):
    """Prefixes of 2-8 words from IMDb reviews, as in the DPO paper."""
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/imdb", split=split)
    g = random.Random(seed)
    idx = g.sample(range(len(ds)), n)
    return [" ".join(_clean(ds[i]["text"]).split()[: g.randint(2, 8)]) for i in idx]


# ------------------------------------------------------------------ ground-truth reward
_clf = None
def true_reward(texts: list[str], bs=64) -> torch.Tensor:
    """P(positive) from the classifier: the 'human' we are trying to please. 0 = hostile, 1 = glowing."""
    global _clf
    if _clf is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        ctok = AutoTokenizer.from_pretrained(CLASSIFIER)
        cm = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER).to(DEV).eval()
        _clf = (ctok, cm)
    ctok, cm = _clf
    pos = cm.config.label2id.get("POSITIVE", 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = ctok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEV)
            out.append(cm(**enc).logits.softmax(-1)[:, pos].cpu())
    return torch.cat(out)


# ------------------------------------------------------------------ SFT (step 1)
def sft_model(steps=600, bs=16, lr=5e-5):
    """GPT-2 fine-tuned on IMDb reviews. Checkpoints every 100 steps; rerunning resumes."""
    from transformers import AutoModelForCausalLM
    final = PREF / "sft"
    if (final / "config.json").exists():
        return AutoModelForCausalLM.from_pretrained(final).to(DEV)
    from datasets import load_dataset
    tok = tokenizer(); tok.padding_side = "right"
    ck = PREF / "sft_ckpt.pt"
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    start = 0
    if ck.exists():
        state = torch.load(ck, map_location=DEV, weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); start = state["step"]
        print(f"SFT: resumed at step {start}/{steps}")
    texts = [_clean(t) for t in load_dataset("stanfordnlp/imdb", split="train")["text"]]
    g = random.Random(1234)
    order = list(range(len(texts))); g.shuffle(order)
    model.train(); t0 = time.time()
    for step in range(start, steps):
        batch = [texts[order[(step * bs + j) % len(order)]] for j in range(bs)]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64).to(DEV)
        labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
        loss = model(**enc, labels=labels).loss
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"SFT step {step:4d} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % 100 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1}, ck)
    model.save_pretrained(final)
    ck.unlink(missing_ok=True)
    return model


# ------------------------------------------------------------------ sampling and log-probs
@torch.no_grad()
def sample(model, tok, prompt_list, n_per_prompt=1, temperature=1.0, seed=0, bs=64):
    """Returns (prompt, completion) text pairs; completions are exactly GEN_TOKENS long."""
    torch.manual_seed(seed)
    model.eval(); out = []
    flat = [p for p in prompt_list for _ in range(n_per_prompt)]
    for i in range(0, len(flat), bs):
        chunk = flat[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True).to(DEV)
        gen = model.generate(**enc, do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                             max_new_tokens=GEN_TOKENS, min_new_tokens=GEN_TOKENS, pad_token_id=tok.eos_token_id)
        comp = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        out += list(zip(chunk, comp))
    return out


def seq_logprob(model, tok, prompts_, completions, grad=False):
    """Sum of log π(completion token | everything before) over the completion tokens only."""
    tok.padding_side = "right"
    p_ids = [tok(p).input_ids for p in prompts_]
    c_ids = [tok(c).input_ids for c in completions]
    L = max(len(a) + len(b) for a, b in zip(p_ids, c_ids))
    ids = torch.full((len(p_ids), L), tok.eos_token_id); mask = torch.zeros_like(ids); cmask = torch.zeros_like(ids, dtype=torch.float)
    for i, (a, b) in enumerate(zip(p_ids, c_ids)):
        ids[i, :len(a) + len(b)] = torch.tensor(a + b); mask[i, :len(a) + len(b)] = 1; cmask[i, len(a):len(a) + len(b)] = 1
    tok.padding_side = "left"
    ids, mask, cmask = ids.to(DEV), mask.to(DEV), cmask.to(DEV)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
        lp = torch.gather(logits.log_softmax(-1), 2, ids[:, 1:, None]).squeeze(-1)
        return (lp * cmask[:, 1:]).sum(-1)


def kl_to_ref(policy, ref, tok, pairs, bs=64):
    """Monte-Carlo KL(π || π_ref) per completion: mean over samples from π of Σ log π − log π_ref."""
    vals = []
    for i in range(0, len(pairs), bs):
        p, c = zip(*pairs[i:i + bs])
        vals.append((seq_logprob(policy, tok, p, c) - seq_logprob(ref, tok, p, c)).cpu())
    return torch.cat(vals)


def evaluate(policy, ref, tok, test_prompts, n_per_prompt=4, seed=99):
    """The two numbers every point on the reward-vs-KL plot is made of."""
    pairs = sample(policy, tok, test_prompts, n_per_prompt, seed=seed)
    r = true_reward([p + c for p, c in pairs])
    kl = kl_to_ref(policy, ref, tok, pairs)
    return {"true_reward": r.mean().item(), "kl": kl.mean().item(), "samples": [p + c for p, c in pairs[:8]]}


# ------------------------------------------------------------------ preference pairs
def preference_pairs(n_prompts=2000):
    """Two SFT samples per prompt; the classifier prefers one. Cached in data/pref/pairs.jsonl."""
    f = PREF / "pairs.jsonl"
    if f.exists():
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        if len(rows) >= n_prompts:
            return rows[:n_prompts]
    tok = tokenizer(); sft = sft_model()
    ps = prompts("train", n_prompts, seed=0)
    pairs = sample(sft, tok, ps, n_per_prompt=2, seed=1)
    scores = true_reward([p + c for p, c in pairs])
    rows = []
    for k in range(n_prompts):
        (p, a), (_, b) = pairs[2 * k], pairs[2 * k + 1]
        sa, sb = scores[2 * k].item(), scores[2 * k + 1].item()
        ch, rj, sc, sr = (a, b, sa, sb) if sa >= sb else (b, a, sb, sa)
        rows.append({"prompt": p, "chosen": ch, "rejected": rj, "score_chosen": sc, "score_rejected": sr})
    f.write_text("\n".join(json.dumps(r) for r in rows))
    return rows
