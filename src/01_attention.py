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
# # Attention Is All You Need
# Vaswani et al., 2017 — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
#
# ## 0. What you are looking at
#
# **The claim.**
# Before 2017, sequence models read tokens one at a time (RNNs, LSTMs).
# The paper drops recurrence entirely.
# Every token looks at every other token in one step, through *attention*, and the model learns where to look.
#
# **What we build.**
# Attention by hand on three tokens, then multi-head attention from scratch (checked against PyTorch),
# then a tiny transformer that we train on a task attention must solve: **reverse a sequence of digits**.
#
# **The two things we test.**
#
# 1. Why divide by √d? We show what goes wrong without it.
# 2. Why positional encoding? We train the same model with and without it.
#    Without it, attention cannot tell position 1 from position 7, so reversal should be impossible.
#
# ### 0.1 The data
#
# Invented, generated on the fly: there is nothing to download.
#
# | column | meaning | values |
# |---|---|---|
# | `src` | input sequence | 8 digits, each 0–9, uniform random |
# | `tgt` | target sequence | `src` reversed |
#
# A model that ignores order cannot reverse, but it is not reduced to 1-in-10 guessing.
# It can see *which digits* are present (the bag) and answer with the most common one.
# That is right about 30% of the time — we measure the exact number below.
# **The bag-only floor is ~30%.** A model that learned reversal gets 100%.

# %%
import math, sys
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
from paperkit import device

torch.manual_seed(0); np.random.seed(0)
DEV = "cpu"  # this model is tiny; CPU is fast enough and, unlike MPS, gives the same numbers on every rerun
print("training device:", DEV, "(MPS available:", device() == "mps", ")")
SEQ, VOCAB = 8, 10

def batch(n, g=None):
    src = torch.randint(0, VOCAB, (n, SEQ), generator=g)
    return src, src.flip(1)

src, tgt = batch(5, torch.Generator().manual_seed(1))
s_, t_ = batch(20000, torch.Generator().manual_seed(5))
FLOOR = (torch.mode(s_, 1).values[:, None] == t_).float().mean().item()
print(f"bag-only floor (answer the most common digit in the input): {FLOOR:.1%}")

pd.DataFrame({"src": [" ".join(map(str, r.tolist())) for r in src],
              "tgt": [" ".join(map(str, r.tolist())) for r in tgt]})

# %% [markdown]
# ## 1. Attention on three tokens, by hand
#
# Each token carries three vectors:
#
# * **query** *q* — what am I looking for?
# * **key** *k* — what do I offer?
# * **value** *v* — what do I hand over if picked?
#
# Token *i* scores every token *j* by the dot product *qᵢ · kⱼ*.
# Softmax turns the scores into weights that sum to 1.
# The output is the weighted average of the values:
#
# $$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V$$
#
# Start with the simplest case: 3 tokens, d = 2, numbers you can check with a pencil.

# %%
Q = np.array([[1., 0.], [0., 1.], [1., 1.]])
K = np.array([[1., 0.], [0., 1.], [-1., 0.]])
V = np.array([[10., 0.], [0., 10.], [5., 5.]])
d = Q.shape[1]

scores = Q @ K.T / math.sqrt(d)
weights = np.exp(scores) / np.exp(scores).sum(1, keepdims=True)
out = weights @ V
print("scores = QKᵀ/√d\n", scores.round(2))
print("\nweights = softmax(scores), rows sum to 1\n", weights.round(2))
print("\noutput = weights · V\n", out.round(2))

fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
for ax, M, t in zip(axes, [scores, weights, out], ["scores", "weights (softmax)", "output"]):
    im = ax.imshow(M, cmap="Oranges")
    for (i, j), val in np.ndenumerate(M):
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title(t); ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(3))
    ax.set_ylabel("query token" if t != "output" else "token")
    ax.set_xlabel("key token" if t != "output" else "dimension")
plt.tight_layout(); plt.show()

# %% [markdown]
# Read row 0: token 0's query `[1,0]` matches key 0 best and key 2 worst (`[-1,0]` points the other way).
# So token 0's output leans towards value 0, `[10, 0]`.
#
# ## 2. Why divide by √d?
#
# If q and k have d independent entries with variance 1, then q·k is a sum of d terms, so its variance is **d**.
# At d = 512 the scores are spread over roughly ±45.
# Softmax of numbers that far apart is almost one-hot: one weight ≈ 1, the rest ≈ 0, and the gradient through the rest vanishes.
# Dividing by √d brings the variance back to 1, whatever d is.
#
# The counterexample, measured:

# %%
rng = np.random.default_rng(0)
rows = []
for d in [2, 8, 32, 128, 512]:
    q = rng.standard_normal((2000, d)); k = rng.standard_normal((2000, 16, d))
    raw = np.einsum("nd,nkd->nk", q, k)
    for name, s in [("raw q·k", raw), ("q·k / √d", raw / math.sqrt(d))]:
        w = np.exp(s - s.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        rows.append({"d": d, "scaling": name, "score std": s.std(), "max weight": w.max(1).mean()})
sc = pd.DataFrame(rows)
print(sc.pivot(index="d", columns="scaling", values=["score std", "max weight"]).round(2).to_string())

fig, ax = plt.subplots(figsize=(6, 3.2))
for name, g in sc.groupby("scaling"):
    ax.plot(g["d"], g["max weight"], marker="o", label=name)
ax.axhline(1 / 16, ls=":", color="#666"); ax.text(2, 1 / 16 + .02, "uniform over 16 keys", fontsize=8)
ax.set_xscale("log", base=2); ax.set_xlabel("dimension d"); ax.set_ylabel("mean largest softmax weight")
ax.set_title("Without scaling, softmax collapses to one-hot as d grows"); ax.legend(); plt.show()

# %% [markdown]
# ## 3. Multi-head attention, from scratch
#
# One attention can only look for one thing at a time.
# **Multi-head** attention runs *h* smaller attentions in parallel, each with its own projections,
# and concatenates their outputs. One head can track "the digit two places back", another "my mirror position".
#
# ```
# x ──► W_Q ──► split into h heads ─┐
# x ──► W_K ──► split into h heads ─┼─► h × softmax(QKᵀ/√d_h)V ──► concat ──► W_O ──► out
# x ──► W_V ──► split into h heads ─┘
# ```
#
# We write it out, then check it against PyTorch's fused kernel on the same weights.

# %%
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d_model, d_model) for _ in range(4))
        self.last_weights = None  # kept for plotting

    def forward(self, x, mask=None):
        B, T, D = x.shape
        split = lambda t: t.view(B, T, self.h, self.dh).transpose(1, 2)        # (B, h, T, dh)
        q, k, v = split(self.wq(x)), split(self.wk(x)), split(self.wv(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)                  # (B, h, T, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        w = scores.softmax(-1)
        self.last_weights = w.detach()
        out = (w @ v).transpose(1, 2).reshape(B, T, D)                         # concat heads
        return self.wo(out)

mha = MultiHeadAttention(32, 4)
x = torch.randn(2, 5, 32)
ours = mha(x)
split = lambda t: t.view(2, 5, 4, 8).transpose(1, 2)
ref = F.scaled_dot_product_attention(split(mha.wq(x)), split(mha.wk(x)), split(mha.wv(x)))
ref = mha.wo(ref.transpose(1, 2).reshape(2, 5, 32))
print("max |ours - torch| =", (ours - ref).abs().max().item())
assert torch.allclose(ours, ref, atol=1e-5)

# %% [markdown]
# ## 4. Attention has no idea of order — positional encoding
#
# Shuffle the input tokens and attention's output is shuffled the same way, nothing else changes.
# (Every token scores every other token; a permutation only renames who is who.)
# That property is called *permutation equivariance*, and we can check it:

# %%
perm = torch.tensor([3, 0, 4, 1, 2])
print("attention(shuffled x) == shuffled attention(x):",
      torch.allclose(mha(x[:, perm]), mha(x)[:, perm], atol=1e-5))

# %% [markdown]
# So without extra information, "reverse the sequence" cannot be learned: position 0 and position 7 look identical.
# The paper adds a fixed **sinusoidal** vector to each token embedding:
#
# $$PE_{(pos,\,2i)} = \sin\!\big(pos / 10000^{2i/d}\big), \qquad PE_{(pos,\,2i+1)} = \cos\!\big(pos / 10000^{2i/d}\big)$$
#
# Low dimensions oscillate fast, high dimensions slowly — like the hands of a clock.
# Every position gets a distinct pattern.

# %%
def sinusoidal(T, d):
    pos = torch.arange(T)[:, None]; i = torch.arange(0, d, 2)[None]
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos / 10000 ** (i / d)); pe[:, 1::2] = torch.cos(pos / 10000 ** (i / d))
    return pe

pe = sinusoidal(50, 64)
fig, axes = plt.subplots(1, 2, figsize=(11, 3))
axes[0].imshow(pe.T, aspect="auto", cmap="RdBu"); axes[0].set_xlabel("position"); axes[0].set_ylabel("dimension")
axes[0].set_title("sinusoidal positional encoding")
for dim in [0, 10, 30]:
    axes[1].plot(pe[:, dim], label=f"dim {dim}")
axes[1].set_xlabel("position"); axes[1].set_title("fast and slow 'clock hands'"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Train a tiny transformer to reverse digits
#
# One encoder block as in the paper: attention → add & norm → feed-forward → add & norm.
# Two blocks, d = 64, 4 heads, ~70k parameters.
#
# We train two copies that are identical except for one line: **with** and **without** positional encoding.
# Both start their embeddings the way the paper does (std 1/√d, so that after the ×√d scaling they have std 1 — the same size as the positional signal).
# What has to be true for the encoding to matter: the no-PE model is permutation-equivariant, so it must stay at the bag-only floor.

# %%
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.att = MultiHeadAttention(d, h)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x):
        x = self.n1(x + self.att(x))
        return self.n2(x + self.ff(x))

class TinyTransformer(nn.Module):
    def __init__(self, use_pe, d=64, h=4, layers=2, paper_init=True):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        if paper_init:   # the paper multiplies embeddings by √d, which assumes they start with std 1/√d
            nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.register_buffer("pe", sinusoidal(SEQ, d) if use_pe else torch.zeros(SEQ, d))
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.out = nn.Linear(d, VOCAB)
        self.d = d

    def forward(self, src):
        x = self.emb(src) * math.sqrt(self.d) + self.pe
        for b in self.blocks:
            x = b(x)
        return self.out(x)

def train(use_pe, steps=1500, bs=256, paper_init=True):
    torch.manual_seed(0)
    m = TinyTransformer(use_pe, paper_init=paper_init).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(123)
    hist = []
    for step in range(steps + 1):
        s, t = batch(bs, g); s, t = s.to(DEV), t.to(DEV)
        logits = m(s)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), t.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            hist.append({"step": step, "loss": loss.item(), "acc": (logits.argmax(-1) == t).float().mean().item()})
    return m, pd.DataFrame(hist)

models_, hists = {}, {}
for use_pe in [True, False]:
    label = "with PE" if use_pe else "no PE"
    models_[label], hists[label] = train(use_pe)
    print(f"{label}: params {sum(p.numel() for p in models_[label].parameters()):,}  final train acc {hists[label].acc.iloc[-1]:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
for label, h in hists.items():
    axes[0].plot(h.step, h.loss, label=label); axes[1].plot(h.step, h.acc * 100, label=label)
axes[1].axhline(FLOOR * 100, ls=":", color="#666"); axes[1].text(0, FLOOR * 100 + 3, f"bag-only floor {FLOOR:.0%}", fontsize=8)
axes[0].set_title("training loss"); axes[1].set_title("per-token accuracy %")
for a in axes: a.set_xlabel("step"); a.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# Held-out test on 5,000 fresh sequences (a different random stream from training):

# %%
s, t = batch(5000, torch.Generator().manual_seed(999))
res = {}
with torch.no_grad():
    for label, m in models_.items():
        pred = m(s.to(DEV)).argmax(-1).cpu()
        res[label] = {"per-token accuracy": (pred == t).float().mean().item(),
                      "whole sequence right": (pred == t).all(1).float().mean().item()}
print(pd.DataFrame(res).T.map(lambda v: f"{v:.1%}").to_string())

# %% [markdown]
# ## 6. Look inside: where does each position attend?
#
# For reversal, output position *i* needs input position 7 − *i*.
# If the model learned that through attention, the weights should form an **anti-diagonal**.
# Below: the 4 heads of the *first* block of each trained model, averaged over 500 inputs.

# %%
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
with torch.no_grad():
    for row, (label, m) in enumerate(models_.items()):
        m(s[:500].to(DEV))
        W = m.blocks[0].att.last_weights.mean(0).cpu()   # (heads, T, T)
        for hd in range(4):
            ax = axes[row, hd]; ax.imshow(W[hd], cmap="Oranges", vmin=0, vmax=W.max())
            ax.set_title(f"{label} · head {hd}", fontsize=9); ax.set_xticks(range(SEQ)); ax.set_yticks(range(SEQ))
            if hd == 0: ax.set_ylabel("output position (query)")
            if row == 1: ax.set_xlabel("input position (key)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Top row (with PE):** weight runs along the anti-diagonal, bottom-left to top-right — output position *i* looks at input 7 − *i*.
#
# **Bottom row (no PE):** head 0 has a sharp *diagonal*: each token attends to itself, because a token's query matches its own key.
# That is all it can aim at. Without position, "the token 3 places to my left" does not exist, so no head finds the mirror.
#
# ## 7. A one-line detail that costs a thousand steps
#
# PyTorch's `nn.Embedding` starts its weights at std **1**, not 1/√d.
# Multiply those by √64 = 8, as the paper's formula says, and the token embedding is ~8× larger than the positional encoding.
# The position signal is still there, just buried — so the model learns the bag statistics first and sits on the 30% floor until it digs position out.
#
# Same model, same data, same seed; only the embedding initialisation differs.

# %%
m_default, h_default = train(True, steps=3000, paper_init=False)
_, h_paper = train(True, steps=3000, paper_init=True)
print(f"embedding std after ×√d — paper init: {(TinyTransformer(True).emb.weight * 8).std():.2f}, "
      f"PyTorch default: {(TinyTransformer(True, paper_init=False).emb.weight * 8).std():.2f}  (PE values lie in [-1, 1])")
def first_above(h, thr=.95):
    hit = h[h.acc > thr]
    return int(hit.step.iloc[0]) if len(hit) else None
print("first logged step above 95% train accuracy — paper init:", first_above(h_paper), " PyTorch default:", first_above(h_default))

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(h_paper.step, h_paper.acc * 100, label="paper init (std 1/√d)")
ax.plot(h_default.step, h_default.acc * 100, label="PyTorch default init (std 1)")
ax.axhline(FLOOR * 100, ls=":", color="#666"); ax.text(1800, FLOOR * 100 + 3, "bag-only floor", fontsize=8)
ax.set_xlabel("step"); ax.set_ylabel("per-token accuracy %"); ax.set_title("Both have positional encoding; one buries it"); ax.legend()
plt.show()

# %% [markdown]
# The plateau is the model doing the easy thing first.
# How long it lasts depends on how loud the positional signal is — and on luck: in testing, the default-init model escaped anywhere between step 1,000 and never (within 3,000).
#
# ## 8. What the paper adds that we skipped
#
# * **Encoder–decoder.** The paper translates, so a decoder generates the output one token at a time.
#   Its self-attention uses a **causal mask** (token *i* may not look at *j > i*), and a second attention looks at the encoder's output.
#   Our `MultiHeadAttention` already accepts a `mask`; the causal one is `torch.tril(torch.ones(T, T)).bool()`.
# * **Scale.** The base model is d = 512, 8 heads, 6+6 layers, 65M parameters, trained on 4.5M sentence pairs.
# * **Tricks.** Label smoothing, dropout, and a learning-rate warm-up schedule.
#
# ## 9. Check your understanding
#
# 1. In section 1, token 2's query is `[1, 1]`. Before running anything, which key does it score lowest, and why?
# 2. The √d plot: at d = 512 without scaling, the mean largest weight is close to 1. Why does that make training slow?
# 3. Explain in one sentence why the no-PE model's attention rows all look the same.
# 4. The bag-only floor is ~30%, not 10%. Work out roughly why: with 8 digits drawn from 10, how often does the most common one appear?
# 5. Would a no-PE model learn to **sort** the digits? Sorting doesn't care about input order — but output position 0 must be the smallest. Reason it through.
# 6. Section 7: why does a *louder* token embedding make the model learn the bag statistics first? What does that tell you about initialisation in general?
# 7. GPT models use *learned* positional embeddings or rotary encodings instead of sinusoids. What does a sinusoid give you that a learned table for 8 positions does not?
