# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: paper_labs
#     language: python
#     name: paper_labs
# ---

# %% [markdown]
# # Training Language Models to Follow Instructions with Human Feedback (InstructGPT)
# Ouyang et al., 2022 — [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
#
# ## 0. What you are looking at
#
# **The claim.**
# A pretrained model predicts likely text, not helpful text. InstructGPT fixes that in three steps:
#
# ```
#  ① SFT                         ② Reward model                        ③ RL (PPO)
#  people write good answers  →  people rank pairs of answers      →  the model writes, the reward model scores,
#  fine-tune on them             train a model to predict the rank     PPO pushes towards higher scores,
#                                                                      a KL penalty keeps it near the SFT model
# ```
#
# The headline: a 1.3B InstructGPT was preferred by labellers over the 175B GPT-3.
#
# **What we run** — the same three steps, small enough for a laptop, with one change that makes it *measurable*:
# the "human" is a sentiment classifier, and the task is "continue this movie review **positively**".
# Real RLHF can never check its reward model against the true human preference on every sample. We can,
# because we can ask the classifier for a score directly. That lets us watch the thing the paper worries about: **reward hacking** —
# the policy finding text the reward model likes more than the human would.
#
# | piece | paper | here |
# |---|---|---|
# | policy | GPT-3, 1.3B–175B | GPT-2, 124M |
# | SFT data | 13k labeller-written demos | IMDb reviews (step ① = learn the review style) |
# | preference data | 33k labeller rankings | 2,000 pairs; the classifier picks the more positive of two SFT samples |
# | RL | PPO with a value network + pretraining mix | PPO-clip with a group baseline (no value network) — see section 3 |
#
# ### 0.1 The data

# %%
import json, math, random, sys, time, copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn.functional as F

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
from paperkit import DATA
import prefkit as pk
from prefkit import DEV

tok = pk.tokenizer()
pairs = pk.preference_pairs()            # builds SFT + samples on first run, cached afterwards
train_pairs, held_pairs = pairs[:1800], pairs[1800:]
test_prompts = pk.prompts("test", 100, seed=5)
pd.set_option("display.max_colwidth", 70)
print(f"{len(pairs)} preference pairs; prompts are 2–8 word IMDb review openings; completions are {pk.GEN_TOKENS} tokens")
pd.DataFrame(pairs[:5])

# %% [markdown]
# | column | meaning |
# |---|---|
# | `prompt` | the opening words of a real IMDb review |
# | `chosen`, `rejected` | two continuations sampled from the SFT model; the classifier preferred `chosen` |
# | `score_chosen`, `score_rejected` | the classifier's P(positive) for each — **hidden from the reward model**; it only sees which one won |

# %% [markdown]
# ## 1. Step ① — supervised fine-tuning
#
# GPT-2 fine-tuned on IMDb reviews (600 steps), so it writes in the review style.
# This is also the **reference policy** π_ref that step ③ must not drift far from.

# %%
from transformers import AutoModelForCausalLM
sft = pk.sft_model().eval()
base = AutoModelForCausalLM.from_pretrained("gpt2").to(DEV).eval()
for name, m in [("GPT-2 (no SFT)", base), ("SFT", sft)]:
    s = pk.sample(m, tok, test_prompts[:3], seed=3)
    print(f"--- {name}")
    for p, c in s: print(f"   [{p}]{c}")
sft_eval = pk.evaluate(sft, sft, tok, test_prompts)
print(f"\nSFT model: mean true reward (P positive) = {sft_eval['true_reward']:.3f}")
del base

# %% [markdown]
# ## 2. Step ② — the reward model
#
# A copy of the SFT model with its word-prediction head replaced by **one number**: how good is this text?
# Trained only on *which of two* was preferred, with the Bradley–Terry loss:
#
# $$\mathcal{L} = -\log \sigma\big(r(x, y_\text{chosen}) - r(x, y_\text{rejected})\big)$$
#
# Read it from the simplest case: if the two scores are equal, σ(0) = ½ and the loss is log 2 ≈ 0.69.
# The loss falls only by pushing the chosen score *above* the rejected one. The absolute scale is never fixed — only differences matter.

# %%
from transformers import AutoModelForSequenceClassification
RM_DIR = pk.PREF / "reward_model"

def rm_scores(rm, texts, bs=32):
    tok.padding_side = "right"; out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(DEV)
            out.append(rm(**enc).logits[:, 0].float().cpu())
    tok.padding_side = "left"
    return torch.cat(out)

if (RM_DIR / "config.json").exists():
    rm = AutoModelForSequenceClassification.from_pretrained(RM_DIR, num_labels=1).to(DEV)
    rm_hist = json.loads((RM_DIR / "hist.json").read_text())
else:
    torch.manual_seed(0)
    rm = AutoModelForSequenceClassification.from_pretrained(pk.PREF / "sft", num_labels=1).to(DEV)
    rm.config.pad_token_id = tok.eos_token_id
    opt = torch.optim.AdamW(rm.parameters(), lr=1e-5)
    rm_hist = []; g = random.Random(0); tok.padding_side = "right"
    for epoch in range(2):
        order = list(range(len(train_pairs))); g.shuffle(order)
        for i in range(0, len(order), 16):
            b = [train_pairs[j] for j in order[i:i + 16]]
            enc = tok([x["prompt"] + x["chosen"] for x in b] + [x["prompt"] + x["rejected"] for x in b], return_tensors="pt", padding=True).to(DEV)
            s = rm(**enc).logits[:, 0]; sc, sr = s[:len(b)], s[len(b):]
            loss = -F.logsigmoid(sc - sr).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            rm_hist.append({"loss": loss.item(), "acc": (sc > sr).float().mean().item()})
    tok.padding_side = "left"
    rm.save_pretrained(RM_DIR); (RM_DIR / "hist.json").write_text(json.dumps(rm_hist))
rm.eval()

sc = rm_scores(rm, [x["prompt"] + x["chosen"] for x in held_pairs]); sr = rm_scores(rm, [x["prompt"] + x["rejected"] for x in held_pairs])
gap = torch.tensor([x["score_chosen"] - x["score_rejected"] for x in held_pairs])
print(f"held-out pair accuracy: {(sc > sr).float().mean():.1%}  (200 pairs the RM never saw)")
print(f"  on clear pairs (true score gap > 0.5): {(sc > sr)[gap > 0.5].float().mean():.1%}  (n={(gap > 0.5).sum().item()})")
print(f"  on near-ties   (true score gap < 0.1): {(sc > sr)[gap < 0.1].float().mean():.1%}  (n={(gap < 0.1).sum().item()})")

# %% [markdown]
# Does the reward model's score track the true reward on *new* text? Fresh SFT samples, both scores:

# %%
fresh = pk.sample(sft, tok, test_prompts, 2, seed=11)
rm_f = rm_scores(rm, [p + c for p, c in fresh]); true_f = pk.true_reward([p + c for p, c in fresh])
rho = pd.Series(rm_f.numpy()).corr(pd.Series(true_f.numpy()), method="spearman")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
h = pd.DataFrame(rm_hist)
axes[0].plot(h.loss.rolling(10).mean(), label="loss"); axes[0].plot(h.acc.rolling(10).mean(), label="batch accuracy")
axes[0].axhline(math.log(2), ls=":", color="#666"); axes[0].text(0, math.log(2) + .02, "log 2 = no preference", fontsize=8)
axes[0].set_xlabel("step"); axes[0].legend(); axes[0].set_title("reward-model training")
axes[1].scatter(true_f, rm_f, s=8, alpha=.5); axes[1].set_xlabel("true reward (classifier P positive)"); axes[1].set_ylabel("reward-model score")
axes[1].set_title(f"fresh SFT samples: Spearman ρ = {rho:.2f}")
plt.tight_layout(); plt.show()
RM_MU, RM_SD = rm_f.mean().item(), rm_f.std().item()   # used to put RM rewards on a unit scale in step ③

# %% [markdown]
# ## 3. Step ③ — RL against the reward model
#
# Each iteration: take 32 prompts, sample 4 completions each from the current policy, and score them.
# The reward for one completion is
#
# $$R = \underbrace{\frac{r_\phi(x,y) - \mu}{\sigma}}_{\text{reward model, standardised}} \;-\; \beta \underbrace{\big(\log\pi(y|x) - \log\pi_\text{ref}(y|x)\big)}_{\text{how far from SFT}}$$
#
# The **KL term** is the leash. Without it, the policy is free to drift anywhere the reward model scores highly — including places
# the reward model never saw in training and scores wrongly.
#
# **Simplification, said plainly:** the paper's PPO learns a value network to estimate a baseline. We use the mean reward of the *other three*
# samples for the same prompt (a leave-one-out baseline, as in RLOO/GRPO). The update itself is PPO's clipped objective, applied per token:
#
# $$\mathcal{L} = -\,\mathbb{E}\Big[\min\big(\rho_t A,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A\big)\Big], \qquad \rho_t = \frac{\pi_\text{new}(y_t|\cdot)}{\pi_\text{old}(y_t|\cdot)}$$
#
# **Two arms**: β = 0.1 (leashed) and β = 0 (no leash). Same seed, same everything else.
# What would have to be true for the leash to matter: the reward model has errors the policy can find, so at β = 0 the RM score keeps climbing
# while the true reward does not follow.
#
# Each arm checkpoints every 10 iterations (policy, optimiser, RNG, history) to `data/pref/ppo_beta*/`; rerunning resumes.

# %%
def token_logprobs(model, prompts_, completions, grad=False, L=None):
    """Per-token log π for completion tokens: (B, L-1) and a mask. Pass L to pad every call to the same width."""
    tok.padding_side = "right"
    p_ids = [tok(p).input_ids for p in prompts_]; c_ids = [tok(c).input_ids for c in completions]
    L = L or max(len(a) + len(b) for a, b in zip(p_ids, c_ids))
    ids = torch.full((len(p_ids), L), tok.eos_token_id); att = torch.zeros_like(ids); cm = torch.zeros_like(ids, dtype=torch.float)
    for i, (a, b) in enumerate(zip(p_ids, c_ids)):
        ids[i, :len(a) + len(b)] = torch.tensor(a + b); att[i, :len(a) + len(b)] = 1; cm[i, len(a):len(a) + len(b)] = 1
    tok.padding_side = "left"
    ids, att, cm = ids.to(DEV), att.to(DEV), cm.to(DEV)
    with (torch.enable_grad() if grad else torch.no_grad()):
        lp = torch.gather(model(input_ids=ids, attention_mask=att).logits[:, :-1].log_softmax(-1), 2, ids[:, 1:, None]).squeeze(-1)
    return lp, cm[:, 1:]

train_prompts = list(dict.fromkeys(x["prompt"] for x in train_pairs))

def ppo(beta, iters=100, n_prompts=32, k=4, lr=1e-5, clip=0.2, ppo_epochs=2, mb=32):
    d = pk.PREF / f"ppo_beta{beta}"; d.mkdir(exist_ok=True)
    policy = AutoModelForCausalLM.from_pretrained(pk.PREF / "sft").to(DEV)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    hist, start = [], 0
    if (d / "latest.pt").exists():
        st = torch.load(d / "latest.pt", map_location=DEV, weights_only=False)
        policy.load_state_dict(st["policy"]); opt.load_state_dict(st["opt"]); hist, start = st["hist"], st["iter"]
        random.setstate(st["py_rng"]); torch.set_rng_state(st["torch_rng"].cpu())
        print(f"β={beta}: resumed at iteration {start}/{iters} with {len(hist)} history rows")
    else:
        random.seed(0); torch.manual_seed(0)
    t0 = time.time()
    for it in range(start, iters):
        ps = random.sample(train_prompts, n_prompts)
        smp = pk.sample(policy, tok, ps, k, seed=1000 + it)
        P, C = [p for p, _ in smp], [c for _, c in smp]
        L = max(len(tok(p).input_ids) + len(tok(c).input_ids) for p, c in smp)
        lp_old, cm = token_logprobs(policy, P, C, L=L); lp_ref, _ = token_logprobs(sft, P, C, L=L)
        kl_seq = ((lp_old - lp_ref) * cm).sum(-1)
        r_rm = (rm_scores(rm, [p + c for p, c in smp]).to(DEV) - RM_MU) / RM_SD
        R = (r_rm - beta * kl_seq).view(n_prompts, k)
        A = (R - (R.sum(1, keepdim=True) - R) / (k - 1)).view(-1)            # leave-one-out baseline
        A = (A - A.mean()) / (A.std() + 1e-8)
        policy.train()
        for _ in range(ppo_epochs):
            perm = torch.randperm(len(P))
            for j in range(0, len(P), mb):
                idx = perm[j:j + mb].tolist()
                lp_new, m = token_logprobs(policy, [P[i] for i in idx], [C[i] for i in idx], grad=True, L=L)
                ratio = torch.exp(lp_new - lp_old[idx]); a = A[idx, None]
                loss = -(torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        policy.eval()
        true_r = pk.true_reward([p + c for p, c in smp])
        hist.append({"iter": it + 1, "rm_reward": r_rm.mean().item(), "true_reward": true_r.mean().item(), "kl": kl_seq.mean().item(),
                     "example": P[0] + C[0]})
        if (it + 1) % 10 == 0 or it + 1 == iters:
            torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "hist": hist, "iter": it + 1,
                        "py_rng": random.getstate(), "torch_rng": torch.get_rng_state()}, d / "latest.pt")
            print(f"β={beta} it {it + 1:3d}  RM {hist[-1]['rm_reward']:+.2f}  true {hist[-1]['true_reward']:.3f}  KL {hist[-1]['kl']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    return policy, pd.DataFrame(hist)

runs = {}
for beta in [0.1, 0.0]:
    runs[beta] = ppo(beta)

# %% [markdown]
# ## 4. What happened during RL

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for beta, (_, h) in runs.items():
    lab = f"β = {beta}"
    axes[0].plot(h.iter, h.rm_reward.rolling(5, min_periods=1).mean(), label=lab)
    axes[1].plot(h.iter, h.true_reward.rolling(5, min_periods=1).mean(), label=lab)
    axes[2].plot(h.iter, h.kl.rolling(5, min_periods=1).mean(), label=lab)
axes[1].axhline(sft_eval["true_reward"], ls=":", color="#666"); axes[1].text(1, sft_eval["true_reward"] + .01, "SFT", fontsize=8)
for a, t in zip(axes, ["reward-model score (what PPO sees)", "true reward (what we wanted)", "KL to SFT (nats per completion)"]):
    a.set_title(t, fontsize=10); a.set_xlabel("iteration"); a.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# Evaluate each final policy on 100 *test* prompts (never used in training), 4 samples each:

# %%
final = {"SFT": sft_eval}
for beta, (pol, _) in runs.items():
    final[f"PPO β={beta}"] = pk.evaluate(pol, sft, tok, test_prompts)
tab = pd.DataFrame({k: {"true reward": v["true_reward"], "KL to SFT": v["kl"]} for k, v in final.items()}).T
print(tab.round(3).to_string())
(pk.PREF / "ppo_results.json").write_text(json.dumps({k: {"true_reward": v["true_reward"], "kl": v["kl"]} for k, v in final.items()}))

for k, v in final.items():
    print(f"\n--- {k}")
    for s in v["samples"][:4]: print("   ", s.replace("\n", " "))

# %% [markdown]
# ## 5. Reward hacking, measured
#
# Did the policy learn what the reward model likes, or what the "human" likes?
# On the final policy's samples, compare the two rankings: if the RM is being exploited, its scores and the true scores drift apart.

# %%
import re
def degenerate(text, n=5):
    """True if any word repeats n or more times in a row - text no human reviewer would accept."""
    return re.search(r"\b(\w+)(?:\W+\1\b){%d,}" % (n - 1), text.lower()) is not None

for name, pol in [("SFT", sft)] + [(f"PPO β={b}", p) for b, (p, _) in runs.items()]:
    s = pk.sample(pol, tok, test_prompts, 2, seed=21)
    print(f"{name:10s}: {np.mean([degenerate(c) for _, c in s]):5.1%} of 200 samples repeat one word 5+ times in a row")
print()
for beta, (pol, _) in runs.items():
    s = pk.sample(pol, tok, test_prompts, 2, seed=21)
    a = rm_scores(rm, [p + c for p, c in s]); b = pk.true_reward([p + c for p, c in s])
    print(f"β={beta}: Spearman(RM, true) on its own samples = {pd.Series(a.numpy()).corr(pd.Series(b.numpy()), method='spearman'):.2f}"
          f"   (SFT samples: {rho:.2f})   mean RM score {((a - RM_MU) / RM_SD).mean():+.2f}σ")

# %% [markdown]
# The true reward here is a classifier, and a classifier can be gamed too: repeated praise words push P(positive) to ~1.
# A human reader would reject the same text. The repetition count above is a crude stand-in for that reader.
#
# ## 6. What to take away
#
# Read sections 4–5 first; the conclusion is what they show.
#
# * Step ② turns a *ranking* into a *score*. It is a learned model with its own errors, measured in section 2.
# * Step ③ optimises that score, not the human. The KL leash is what keeps it in the region where the score is trustworthy.
#   Compare the two arms' KL and the gap between "what PPO sees" and "what we wanted".
# * Every real RLHF pipeline faces this blind — it cannot query the human on every sample. Here we could, which is the point of the toy.
#
# **Limits.** One seed per arm; 124M model; the "human" is itself a classifier, so it can be fooled too (look at the samples).
#
# ## 7. Check your understanding
#
# 1. The reward model only ever sees *which* completion won. Why can its scores still be used as a reward, and why must we standardise them?
# 2. Held-out accuracy is lower on near-tie pairs. Why is that expected, and why does it not mean the RM is bad?
# 3. Write the reward R for β = 0. What, in that objective, stops the policy from producing one repeated word that the RM happens to love?
# 4. The leave-one-out baseline subtracts the other samples' mean reward for the same prompt. Why per prompt, not over the whole batch?
# 5. Look at the KL curve for β = 0. Explain in one sentence why KL is the right "distance" to penalise here.
# 6. InstructGPT also mixed in pretraining gradients ("PPO-ptx") to avoid regressions on public benchmarks. Which of the problems you saw would that address, and which not?
