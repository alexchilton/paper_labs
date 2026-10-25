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
# # Direct Preference Optimization: Your Language Model Is Secretly a Reward Model
# Rafailov et al., 2023 — [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
#
# ## 0. What you are looking at
#
# **The problem.** RLHF (InstructGPT) needs three models in memory — policy, reference, reward model — plus sampling inside the training loop,
# and PPO is notoriously fiddly.
#
# **The claim.** You can skip the reward model and the RL entirely.
# The KL-constrained objective RLHF optimises has a closed-form best policy, and rearranging it turns preference learning into
# **a classification loss on the preference pairs themselves**. Same data, one model to train, no sampling.
#
# ```
#  RLHF:   pairs ──► train reward model ──► PPO: sample, score, update, repeat ──► policy
#  DPO:    pairs ─────────────────────────────────────► one supervised loss ─────► policy
# ```
#
# **What we run** — the paper's own controlled experiment (its Figure 2): GPT-2 continues IMDb review openings,
# a sentiment classifier plays the human, and we plot **true reward against KL from the reference model**.
# A better method gets more reward for the same KL.
#
# ### 0.1 The data
#
# 2,000 preference pairs: two continuations sampled from the SFT model (GPT-2 fine-tuned on IMDb), and the classifier preferred one.
# DPO sees only which one won, never the scores.
#
# | column | meaning |
# |---|---|
# | `prompt` | the opening 2–8 words of a real IMDb review |
# | `chosen`, `rejected` | two 32-token continuations from the SFT model |
# | `score_chosen`, `score_rejected` | classifier P(positive) — **not used for training**; shown so you can see what "preferred" means |

# %%
import json, math, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
import prefkit as pk
from prefkit import DEV

tok = pk.tokenizer()
pairs = pk.preference_pairs()
train_pairs, held_pairs = pairs[:1800], pairs[1800:]
test_prompts = pk.prompts("test", 100, seed=5)
pd.set_option("display.max_colwidth", 70)
pd.DataFrame(pairs[:5])

# %% [markdown]
# ## 1. The derivation, from the simplest step
#
# **Step 1 — what RLHF maximises.** Reward, minus a penalty for drifting from the reference model:
#
# $$\max_\pi \; \mathbb{E}_{y\sim\pi}\big[r(x,y)\big] - \beta\,\mathrm{KL}\big(\pi(\cdot|x)\,\|\,\pi_\text{ref}(\cdot|x)\big)$$
#
# **Step 2 — its best policy has a closed form.** (Standard result; it is the Gibbs distribution.)
#
# $$\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_\text{ref}(y|x)\,e^{\,r(x,y)/\beta}$$
#
# Read it: start from the reference model, and up-weight each answer by e^{reward/β}. Small β → reward dominates; large β → stay near π_ref.
#
# **Step 3 — solve for the reward.** Take logs and rearrange:
#
# $$r(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_\text{ref}(y|x)} + \beta \log Z(x)$$
#
# A policy *defines* a reward: how much more likely it makes y than the reference does. That is the title's "secretly a reward model".
#
# **Step 4 — plug into the preference model.** The Bradley–Terry model says P(y_w beats y_l) = σ(r(x,y_w) − r(x,y_l)).
# The awkward Z(x) is the same for both answers, so it **cancels**:
#
# $$\mathcal{L}_\text{DPO} = -\log\sigma\Big(\beta\Big[\underbrace{\log\tfrac{\pi(y_w|x)}{\pi_\text{ref}(y_w|x)}}_{\text{winner's implicit reward}/\beta} - \underbrace{\log\tfrac{\pi(y_l|x)}{\pi_\text{ref}(y_l|x)}}_{\text{loser's}}\Big]\Big)$$
#
# Everything in it is a log-probability we can compute with one forward pass. No reward model, no sampling.

# %%
def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta):
    """All inputs are summed log-probs of the completion. Returns loss, and the implicit rewards."""
    rw, rl = beta * (pi_w - ref_w), beta * (pi_l - ref_l)
    return -F.logsigmoid(rw - rl).mean(), rw, rl

# Check on numbers small enough to do by hand.
z = torch.tensor([-10.0])
print("policy == reference  -> loss", dpo_loss(z, z, z, z, 0.1)[0].item(), " (log 2 =", round(math.log(2), 4), ")")
print("winner up by 5 nats  -> loss", round(dpo_loss(z + 5, z, z, z, 0.1)[0].item(), 4), " = -log σ(0.5)")
print("winner up by 50 nats -> loss", round(dpo_loss(z + 50, z, z, z, 0.1)[0].item(), 4), " (saturates: no more push)")

# %% [markdown]
# **What the gradient does.** Differentiate and the update is, per pair:
#
# $$\nabla \propto -\,\sigma\big(\hat r_l - \hat r_w\big)\,\big[\nabla\log\pi(y_w) - \nabla\log\pi(y_l)\big]$$
#
# Raise the winner, lower the loser, weighted by **how wrong the implicit reward model currently is**. Pairs it already ranks correctly get little push.

# %% [markdown]
# ## 2. Train with three values of β
#
# The reference log-probs never change, so compute them once.
# Then: 2 epochs over 1,800 pairs, batch 16, lr 1e-5, for β = 0.05, 0.1 and 0.5.
# Each arm checkpoints every 50 steps to `data/pref/dpo_beta*/` and resumes.

# %%
sft = pk.sft_model().eval()
def logps(model, rows, which, grad=False, bs=32):
    out = []
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        out.append(pk.seq_logprob(model, tok, [x["prompt"] for x in b], [x[which] for x in b], grad=grad))
    return torch.cat(out)

REF_F = pk.PREF / "dpo_ref_logps.pt"
if REF_F.exists():
    REF = torch.load(REF_F)
else:
    REF = {w: logps(sft, pairs, w).cpu() for w in ["chosen", "rejected"]}; torch.save(REF, REF_F)
print("reference log-probs:", {k: f"{v.mean():.1f} nats on average" for k, v in REF.items()})

def train_dpo(beta, epochs=2, bs=16, lr=1e-5):
    d = pk.PREF / f"dpo_beta{beta}"; d.mkdir(exist_ok=True)
    policy = AutoModelForCausalLM.from_pretrained(pk.PREF / "sft").to(DEV)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    g = random.Random(0); orders = []
    for _ in range(epochs):
        o = list(range(len(train_pairs))); g.shuffle(o); orders += [o[i:i + bs] for i in range(0, len(o) - bs + 1, bs)]
    hist, start = [], 0
    if (d / "latest.pt").exists():
        st = torch.load(d / "latest.pt", map_location=DEV, weights_only=False)
        policy.load_state_dict(st["policy"]); opt.load_state_dict(st["opt"]); hist, start = st["hist"], st["step"]
        print(f"β={beta}: resumed at step {start}/{len(orders)} with {len(hist)} history rows")
    policy.train(); t0 = time.time()
    for step in range(start, len(orders)):
        idx = orders[step]; b = [train_pairs[i] for i in idx]
        pw = pk.seq_logprob(policy, tok, [x["prompt"] for x in b], [x["chosen"] for x in b], grad=True)
        pl = pk.seq_logprob(policy, tok, [x["prompt"] for x in b], [x["rejected"] for x in b], grad=True)
        rw0, rl0 = REF["chosen"][idx].to(DEV), REF["rejected"][idx].to(DEV)
        loss, rw, rl = dpo_loss(pw, pl, rw0, rl0, beta)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append({"step": step + 1, "loss": loss.item(), "acc": (rw > rl).float().mean().item(),
                     "chosen_shift": (pw - rw0).mean().item(), "rejected_shift": (pl - rl0).mean().item()})
        if (step + 1) % 50 == 0 or step + 1 == len(orders):
            torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "hist": hist, "step": step + 1}, d / "latest.pt")
            print(f"β={beta} step {step + 1:3d}/{len(orders)} loss {np.mean([h['loss'] for h in hist[-50:]]):.3f} "
                  f"acc {np.mean([h['acc'] for h in hist[-50:]]):.2f} ({time.time() - t0:.0f}s)", flush=True)
    policy.eval()
    return policy, pd.DataFrame(hist)

BETAS = [0.05, 0.1, 0.5]
runs = {b: train_dpo(b) for b in BETAS}

# %% [markdown]
# ## 3. Training curves — and a surprise worth knowing
#
# Left: the loss and the *implicit reward model's* accuracy on the training pairs.
# Right: how far the policy moved the log-probability of the chosen and the rejected completions, relative to the reference.
# The loss only needs the **gap** to grow. It does not care whether that happens by raising the winner or by lowering both.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for b, (_, h) in runs.items():
    axes[0].plot(h.step, h.acc.rolling(20, min_periods=1).mean(), label=f"β={b}")
    axes[1].plot(h.step, h.chosen_shift.rolling(20, min_periods=1).mean(), label=f"β={b} chosen")
    axes[1].plot(h.step, h.rejected_shift.rolling(20, min_periods=1).mean(), ls="--", label=f"β={b} rejected")
axes[0].set_title("implicit reward accuracy on training pairs"); axes[0].set_xlabel("step"); axes[0].legend()
axes[1].axhline(0, color="#666", lw=.8); axes[1].set_title("log π − log π_ref (nats, per completion)"); axes[1].set_xlabel("step"); axes[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
for b, (_, h) in runs.items():
    t = h.tail(50)
    print(f"β={b}: last 50 steps — chosen shifted {t.chosen_shift.mean():+.1f} nats, rejected {t.rejected_shift.mean():+.1f} nats")

# %% [markdown]
# **Held-out preference accuracy.** The policy *is* a reward model, so it can rank pairs it never trained on:

# %%
for b, (pol, _) in runs.items():
    w = logps(pol, held_pairs, "chosen").cpu() - REF["chosen"][1800:]
    l = logps(pol, held_pairs, "rejected").cpu() - REF["rejected"][1800:]
    print(f"β={b}: implicit reward ranks {(w > l).float().mean():.1%} of 200 held-out pairs correctly")

# %% [markdown]
# ## 4. The frontier: true reward vs KL
#
# The paper's Figure 2. Each point is one trained policy, evaluated on 100 test prompts × 4 samples:
# x = how far it moved from the reference (KL), y = how positive its reviews are (the classifier's P(positive)).
# Up and to the left is better. If the RLHF notebook (05) has been run, its PPO policies are added from `data/pref/ppo_results.json`.

# %%
pts = {"SFT (reference)": pk.evaluate(sft, sft, tok, test_prompts)}
for b, (pol, _) in runs.items():
    pts[f"DPO β={b}"] = pk.evaluate(pol, sft, tok, test_prompts)
ppo_f = pk.PREF / "ppo_results.json"
ppo = {k: v for k, v in json.loads(ppo_f.read_text()).items() if k.startswith("PPO")} if ppo_f.exists() else {}
if not ppo: print("no PPO results found — run 05_instructgpt_rlhf first to add them to this plot")

tab = pd.DataFrame({k: {"true reward": v["true_reward"], "KL": v["kl"]} for k, v in {**pts, **ppo}.items()}).T
print(tab.round(3).to_string())
fig, ax = plt.subplots(figsize=(7, 4))
for k, v in tab.iterrows():
    c = "#9aa0a6" if k.startswith("SFT") else ("#e8710a" if k.startswith("DPO") else "#1a73e8")
    ax.scatter(v.KL, v["true reward"], s=70, color=c); ax.annotate(k, (v.KL, v["true reward"]), textcoords="offset points", xytext=(6, -4), fontsize=8)
ax.set_xlabel("KL(π ‖ π_ref), nats per completion"); ax.set_ylabel("true reward (P positive)")
ax.set_title("More reward for less drift is better (up and left)"); plt.show()

for k, v in pts.items():
    print(f"\n--- {k}")
    for s in v["samples"][:3]: print("   ", s.replace("\n", " "))

# %% [markdown]
# ## 5. What to take away
#
# Read the table first; the conclusion is what it shows.
#
# * DPO uses the same preference data as RLHF but trains like supervised learning: one model plus frozen reference log-probs, no sampling loop.
# * β plays the same role as in RLHF — the KL leash. Smaller β lets the policy move further.
# * Section 3's "both log-probs fall" is a known DPO behaviour: the loss rewards the *gap*. It is why later variants add a term that keeps the chosen likelihood up.
# * DPO learns from a *fixed* set of pairs sampled from the SFT model. PPO keeps sampling from the current policy, so it sees its own new mistakes. Where the frontier differs, that is a candidate reason.
#
# **Limits.** One seed per arm; 2,000 pairs; 124M model; the "human" is a classifier.
#
# ## 6. Check your understanding
#
# 1. In step 4 of the derivation, why does Z(x) cancel? What would go wrong if the two answers had different prompts?
# 2. The hand checks in section 1: why is the loss exactly log 2 when the policy equals the reference?
# 3. The gradient is weighted by σ(r̂_l − r̂_w). Describe a pair that gets almost no gradient, and say why that is sensible.
# 4. Section 3 may show the *chosen* log-prob falling. How can the loss go down while the model makes the preferred answer less likely?
# 5. Your frontier plot has PPO and DPO points. Name one reason each might sit higher, from how each method gets its training samples.
# 6. You have 50k human-ranked pairs for a support chatbot and one GPU. Argue for DPO or RLHF in three sentences.
