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
# # LoRA: Low-Rank Adaptation of Large Language Models
# Hu et al., 2021 — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
#
# ## 0. What you are looking at
#
# **The problem.**
# Fine-tuning changes every weight of a model. For GPT-3 that is 175 billion numbers per task:
# a full copy of the model for every customer, and optimiser state three times that size during training.
#
# **The claim.**
# The *change* a fine-tune makes to a weight matrix, ΔW, has low "intrinsic rank".
# So freeze W and learn ΔW as the product of two thin matrices, **ΔW = B·A**, with rank *r* as small as 1–8.
# Trainable parameters drop by orders of magnitude, and accuracy matches full fine-tuning.
#
# ```
#            ┌───────────── frozen W  (d × d) ─────────────┐
#   x ──────►│                                              ├──► (+) ──► h = W x + (α/r)·B A x
#       │    └──────────────────────────────────────────────┘     ▲
#       └──► A (r × d) ──► B (d × r) ──────── × α/r ──────────────┘
#            trainable      trainable, starts at 0
# ```
#
# **What we run.**
# `Qwen2.5-0.5B` (base model, not instruction-tuned) on a task it cannot do out of the box.
# We write LoRA ourselves, check it against Hugging Face `peft`, then sweep the rank r = 1, 4, 16, 64
# and compare with full fine-tuning of all 494M weights.
#
# **What each arm changes:** only how many numbers are allowed to move.
# For LoRA to "win", rank 1–4 must land close to the full fine-tune while training < 1% of the parameters.
#
# ### 0.1 The data
#
# Invented, so the answer is checkable by exact match: a restaurant-booking sentence → a JSON record.
# The model must convert number words ("four"), times ("half past seven" → `19:30`), and keep names exact.
#
# | column | meaning | values |
# |---|---|---|
# | `text` | a booking request, from 8 sentence templates | free text |
# | `name` | who books | invented first name |
# | `people` | party size | integer 1–12 (written as digits or words) |
# | `day` | weekday | Monday–Sunday |
# | `time` | 24-hour time | `HH:MM`, from "7pm", "19:30", "half past seven in the evening" … |
# | `restaurant` | where | invented name |
#
# Score: the generated JSON parses **and** all five fields match. One wrong field = wrong.

# %%
import json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
from paperkit import device, DATA

DEV = device(); print("device:", DEV)
OUT = DATA / "lora"; OUT.mkdir(exist_ok=True)

NAMES = ["Ana", "Bram", "Chiara", "Dev", "Elif", "Femi", "Gus", "Hana", "Ivo", "Jun", "Kaia", "Lior", "Mats", "Noor", "Otto", "Priya"]
REST = ["Luigi's", "The Copper Pot", "Sakura House", "Blue Fig", "Casa Verde", "The Old Mill", "Nordlys", "Pepper & Pine",
        "Le Petit Four", "Golden Wok", "Harbour Grill", "Zest", "Olive Tree", "The Lantern", "Smokehouse 9", "Tavola"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WORDS = "one two three four five six seven eight nine ten eleven twelve".split()

def time_phrase(r, h, m):
    h12 = h - 12 if h > 12 else h
    return r.choice([
        f"{h}:{m:02d}",
        f"{h12}{'' if m == 0 else ':' + format(m, '02d')}pm",
        {0: f"{WORDS[h12-1]} o'clock in the evening", 30: f"half past {WORDS[h12-1]} in the evening",
         15: f"quarter past {WORDS[h12-1]} in the evening", 45: f"quarter to {WORDS[h12]} in the evening"}[m],
    ])

TEMPLATES = [
    "Hi, this is {name}. Could I book a table for {n} at {rest} on {day} at {t}?",
    "{name} here - table for {n} people, {rest}, {day}, {t} please.",
    "Please reserve {rest} for {name}, party of {n}, {day} {t}.",
    "I'd like a reservation at {rest} on {day} around {t}. We are {n}. Name: {name}.",
    "Can you get us into {rest}? {day} at {t}, {n} of us, under {name}.",
    "Booking for {name}: {n} guests at {rest}, {t} on {day}.",
    "{day}, {t}, {rest} - {n} people. The booking is for {name}.",
    "Table at {rest} for {name} and friends ({n} total) on {day}, arriving {t}.",
]

def make_example(r):
    h = r.choice(range(17, 23)); m = r.choice([0, 15, 30, 45])
    if m == 45 and h == 22: m = 30
    n = r.randint(1, 12)
    rec = {"name": r.choice(NAMES), "people": n, "day": r.choice(DAYS), "time": f"{h}:{m:02d}", "restaurant": r.choice(REST)}
    text = r.choice(TEMPLATES).format(name=rec["name"], n=r.choice([str(n), WORDS[n - 1]]), rest=rec["restaurant"],
                                      day=rec["day"], t=time_phrase(r, h, m))
    return {"text": text, **rec}

r = random.Random(0)
train_set = [make_example(r) for _ in range(2000)]
test_set = [make_example(random.Random(10_000 + i)) for i in range(300)]
pd.set_option("display.max_colwidth", 100)
pd.DataFrame(train_set[:6])

# %% [markdown]
# The model sees a short instruction and the sentence, and must continue with the JSON:

# %%
FIELDS = ["name", "people", "day", "time", "restaurant"]
def prompt_of(ex):
    return f"Extract the booking as JSON with keys name, people, day, time (24h HH:MM), restaurant.\nText: {ex['text']}\nJSON:"
def target_of(ex):
    return " " + json.dumps({k: ex[k] for k in FIELDS}) + "\n"
print(prompt_of(train_set[0]) + target_of(train_set[0]))

# %% [markdown]
# ## 1. Load the base model and score it untouched
#
# This is the floor: what a 0.5B base model does with the instruction alone.

# %%
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token

def load_base():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV)

def score(pred_text, ex):
    """Parse the first JSON object in the output (it may span lines), then compare all five fields."""
    try:
        d, _ = json.JSONDecoder().raw_decode(pred_text[pred_text.index("{"):])
        return all(str(d.get(k)).strip() == str(ex[k]) for k in FIELDS), d
    except Exception:
        return False, None

@torch.no_grad()
def evaluate(model, data=test_set, bs=32):
    model.eval(); preds = []
    for i in range(0, len(data), bs):
        chunk = data[i:i + bs]
        enc = tok([prompt_of(e) for e in chunk], return_tensors="pt", padding=True).to(DEV)
        out = model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tok.pad_token_id)
        preds += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    ok = [score(p, e)[0] for p, e in zip(preds, data)]
    return float(np.mean(ok)), preds

base = load_base()
n_total = sum(p.numel() for p in base.parameters())
base_acc, base_preds = evaluate(base)
print(f"{MODEL}: {n_total/1e6:.0f}M parameters, untouched exact-match = {base_acc:.1%}")
for p, e in list(zip(base_preds, test_set))[:3]:
    print(f"  gold {target_of(e).strip()}\n  said {p.strip()[:110]!r}")
del base

# %% [markdown]
# ## 2. LoRA, from scratch
#
# Wrap an existing `nn.Linear`. Keep its weight frozen. Add A (r × d_in) and B (d_out × r).
#
# * **A** starts random, **B** starts at **zero** — so at step 0, B·A = 0 and the model is *exactly* the base model.
#   Training starts from the pretrained behaviour, not from noise.
# * The update is scaled by **α / r**. With α fixed, changing r does not change the size of the initial updates, so the learning rate need not be retuned per rank.

# %%
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # same init as peft
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged_weight(self):
        return self.base.weight + self.scale * (self.B @ self.A)

def add_lora(model, r, alpha=16, targets=("q_proj", "v_proj")):
    """Freeze everything, then swap each target Linear for a LoRALinear. The paper adapts W_q and W_v."""
    for p in model.parameters():
        p.requires_grad = False
    for name, mod in list(model.named_modules()):
        for t in targets:
            if hasattr(mod, t) and isinstance(getattr(mod, t), nn.Linear):
                setattr(mod, t, LoRALinear(getattr(mod, t), r, alpha).to(DEV))
    return model

def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# %% [markdown]
# **Three checks before we trust it.**
# 1. At initialisation the LoRA model gives *identical* outputs to the base model (B = 0).
# 2. Our trainable-parameter count equals `peft`'s for the same config.
# 3. After training, merging B·A into W gives the same outputs — so LoRA adds **no inference latency**. (Checked in section 4.)

# %%
from peft import LoraConfig, get_peft_model
probe = tok(["Hi, this is Ana. Could I book a table for two?"], return_tensors="pt").to(DEV)
m0 = load_base(); ref_logits = m0(**probe).logits
m1 = add_lora(load_base(), r=8)
print("check 1 — max |LoRA(init) − base| logits:", (m1(**probe).logits - ref_logits).abs().max().item())
pm = get_peft_model(load_base(), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
ours, theirs = trainable(m1), sum(p.numel() for p in pm.parameters() if p.requires_grad)
print(f"check 2 — trainable params, ours: {ours:,}   peft: {theirs:,}")
assert ours == theirs
del m0, m1, pm

# %% [markdown]
# ## 3. Train: rank 1, 4, 16, 64 — and full fine-tuning
#
# Identical recipe for every arm: 300 steps, batch 16, AdamW, loss on the JSON tokens only (not the prompt).
# LoRA arms use learning rate 1e-3 (A and B start tiny); full fine-tuning uses 2e-5 (moving pretrained weights by 1e-3 wrecks them).
# Learning rates are the one thing that differs, and they differ because the paper and every practitioner tune them separately.
#
# Each finished arm saves its result to `data/lora/<arm>.json` (and the full fine-tune's ΔW for one layer, used in section 5).
# Rerunning skips finished arms.

# %%
def batches(data, bs, seed):
    g = random.Random(seed); idx = list(range(len(data)))
    while True:
        g.shuffle(idx)
        for i in range(0, len(idx) - bs + 1, bs):
            yield [data[j] for j in idx[i:i + bs]]

def encode(exs):
    p = [tok(prompt_of(e)).input_ids for e in exs]; t = [tok(target_of(e)).input_ids for e in exs]
    L = max(len(a) + len(b) for a, b in zip(p, t))
    ids = torch.full((len(exs), L), tok.pad_token_id); lab = torch.full((len(exs), L), -100); att = torch.zeros((len(exs), L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(p, t)):
        ids[i, :len(a) + len(b)] = torch.tensor(a + b); lab[i, len(a):len(a) + len(b)] = torch.tensor(b); att[i, :len(a) + len(b)] = 1
    return ids.to(DEV), att.to(DEV), lab.to(DEV)

PROBE_LAYER = "model.layers.12.self_attn.q_proj"

def run_arm(arm, steps=300, bs=16):
    f = OUT / f"{arm}.json"
    if f.exists():
        return json.loads(f.read_text())
    model = load_base()
    if arm == "full":
        lr = 2e-5; w0 = dict(model.named_modules())[PROBE_LAYER].weight.detach().cpu().clone()
    else:
        lr = 1e-3; add_lora(model, r=int(arm[1:]))
    n_train = trainable(model) if arm != "full" else sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    model.train(); losses = []; t0 = time.time(); it = batches(train_set, bs, seed=0)
    for step in range(steps):
        ids, att, lab = encode(next(it))
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"  [{arm}] step {step:3d} loss {loss.item():.3f}  ({time.time() - t0:.0f}s)", flush=True)
    acc, preds = evaluate(model)
    res = {"arm": arm, "trainable": n_train, "acc": acc, "losses": losses, "seconds": time.time() - t0, "preds": preds[:20]}
    if arm == "full":
        dW = dict(model.named_modules())[PROBE_LAYER].weight.detach().cpu() - w0
        torch.save(dW, OUT / "full_dW_q12.pt")
    if arm == "r4":   # check 3: merged weights give the same output
        lora_logits = model(**probe).logits
        for name, mod in list(model.named_modules()):
            for t in ("q_proj", "v_proj"):
                if isinstance(getattr(mod, t, None), LoRALinear):
                    lin = getattr(mod, t); new = nn.Linear(lin.base.in_features, lin.base.out_features, bias=lin.base.bias is not None).to(DEV)
                    new.weight.data = lin.merged_weight().detach(); new.bias = lin.base.bias
                    setattr(mod, t, new)
        res["merge_max_diff"] = (model(**probe).logits - lora_logits).abs().max().item()
        torch.save({n: p for n, p in model.state_dict().items() if "q_proj" in n and "layers.12." in n}, OUT / "r4_q12.pt")
    f.write_text(json.dumps(res))
    del model, opt
    if DEV == "mps": torch.mps.empty_cache()
    return res

ARMS = ["r1", "r4", "r16", "r64", "full"]
results = {a: run_arm(a) for a in ARMS}

# %% [markdown]
# ## 4. The result

# %%
tab = pd.DataFrame([{"arm": a, "trainable params": r["trainable"], "% of model": 100 * r["trainable"] / n_total,
                     "exact match": r["acc"], "train seconds": r["seconds"]} for a, r in results.items()])
tab.loc[len(tab)] = {"arm": "untouched", "trainable params": 0, "% of model": 0, "exact match": base_acc, "train seconds": 0}
print(tab.to_string(index=False, formatters={"trainable params": "{:,}".format, "% of model": "{:.3f}".format,
                                              "exact match": "{:.1%}".format, "train seconds": "{:.0f}".format}))
print("\ncheck 3 — max |merged − unmerged| logits for r=4:", results["r4"].get("merge_max_diff"))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for a, r in results.items():
    sm = pd.Series(r["losses"]).rolling(10, min_periods=1).mean()
    axes[0].plot(sm, label=a)
axes[0].set_yscale("log"); axes[0].set_xlabel("step"); axes[0].set_ylabel("loss (10-step mean)"); axes[0].legend(); axes[0].set_title("training loss")
lo = tab[tab.arm != "untouched"]
axes[1].scatter(lo["trainable params"], lo["exact match"] * 100, s=60, color="#e8710a")
for _, rr in lo.iterrows():
    axes[1].annotate(rr.arm, (rr["trainable params"], rr["exact match"] * 100), textcoords="offset points", xytext=(5, -12))
axes[1].axhline(base_acc * 100, ls=":", color="#666"); axes[1].text(lo["trainable params"].min(), base_acc * 100 + 2, "untouched base", fontsize=8)
axes[1].set_xscale("log"); axes[1].set_xlabel("trainable parameters (log)"); axes[1].set_ylabel("exact match % (300 test)")
axes[1].set_ylim(0, 105); axes[1].set_title("accuracy vs how much of the model moves")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Do not read the "train seconds" column as cost.** The arms ran while other jobs shared the GPU, so the times mostly measure contention.
# The parameter counts are the cost that matters: optimiser state and the saved adapter scale with them.
#
# ## 5. Is ΔW really low-rank?
#
# The paper's argument rests on it, so look.
# Take the full fine-tune's change to one weight matrix (layer 12, W_q, 896 × 896) and compute its singular values.
# If ΔW is low-rank, a few singular values carry most of the energy.
# For contrast: a random matrix of the same shape and norm, which has no low-rank structure.

# %%
dW = torch.load(OUT / "full_dW_q12.pt").float()
s_full = torch.linalg.svdvals(dW)
s_rand = torch.linalg.svdvals(torch.randn_like(dW) * dW.std())
energy = lambda s: (s ** 2).cumsum(0) / (s ** 2).sum()
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(energy(s_full) * 100, label="ΔW from full fine-tuning"); ax.plot(energy(s_rand) * 100, label="random matrix, same size")
for k in [1, 4, 16, 64]:
    ax.axvline(k, ls=":", color="#ccc")
ax.set_xscale("log"); ax.set_xlabel("number of singular directions kept (log)"); ax.set_ylabel("% of ΔW's energy")
ax.set_title("How many directions does the update actually use?"); ax.legend(); plt.show()
for k in [1, 4, 16, 64]:
    print(f"top {k:2d} directions hold {energy(s_full)[k-1]:.1%} of ΔW (random: {energy(s_rand)[k-1]:.1%})")

# %% [markdown]
# **Caveat, stated before you read too much into it:** full fine-tuning here ran 300 steps at lr 2e-5 with AdamW.
# Part of ΔW is optimiser noise, which is *not* low-rank, so this plot understates how low-rank the useful part of the update is.
#
# ## 6. What to take away
#
# Read section 4 first — the conclusion is what the table shows.
#
# * If rank 1–4 sits near the full fine-tune, the task's adaptation fits in a handful of directions per layer, as the paper claims.
# * The adapter is the product you ship: kilobytes to megabytes, versus the 2 GB model. One base model can serve many adapters.
# * After merging, inference cost is identical to the base model (check 3).
#
# **Limits.** One task, one model size, one seed per arm, 300 test examples (±5 points). The paper evaluated GLUE, WikiSQL, SAMSum and E2E, up to GPT-3 175B.
#
# ## 7. Check your understanding
#
# 1. Why must B start at zero rather than A? What would go wrong at step 0 if both were random?
# 2. Count by hand: Qwen2.5-0.5B has 24 layers; W_q is 896 × 896 and W_v is 128 × 896 (grouped-query attention). How many trainable parameters does rank 4 add? Compare with the table.
# 3. The α/r scaling: if you double r but keep α, what happens to the size of the update at initialisation? Why does that matter for the learning rate?
# 4. Full fine-tuning uses lr 2e-5, LoRA 1e-3. Why can LoRA tolerate a 50× larger learning rate?
# 5. A team serves 40 customers, each with their own fine-tune of a 7B model. Estimate the storage for full fine-tunes vs rank-8 LoRA adapters on W_q and W_v.
# 6. Section 5's caveat says optimiser noise inflates ΔW's rank. Propose a measurement that separates the useful part of ΔW from the noise.
