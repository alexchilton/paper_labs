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
# # A Fix for Softmax and Cross-Entropy
# Barron, Gnanapragasam, Tschannen (Google DeepMind) — [arXiv:2610.31642](https://arxiv.org/abs/2610.31642)
#
# ## 0. What you are looking at
#
# **The problem.** Every classifier ends in softmax and cross-entropy. The paper shows two places where the usual
# floating-point implementation is silently wrong.
#
# 1. **Softmax Collapse.** Once the model is confident enough, the target class's probability rounds to exactly 1.0.
#    Its gradient, `p_t − 1`, becomes exactly 0, while the other classes keep a small positive gradient.
#    The gradients should sum to zero; now they do not, and training keeps pushing in a direction no loss asked for.
# 2. **Softmax Cancellation.** In distillation the student's and teacher's probabilities are nearly equal.
#    Subtracting two nearly equal rounded numbers leaves rounding noise, which becomes a spurious gradient.
#
# **The claim.** Compute the small quantities directly (`logsumexp` over the *other* classes, `softplus`, `expm1`,
# `log1p`) instead of as differences of rounded probabilities, and both bugs disappear, at no extra cost.
#
# ```
#  standard:  z ──► p = softmax(z) ──► loss = −log p_t      gradient p − onehot   (p_t rounds to 1 → 0)
#  fixed:     z ──► m = z_t − logsumexp(z_others) ──► loss = softplus(−m)   (tiny values kept until underflow)
# ```
#
# **What we run.**
#
# | section | what | paper's setup | ours |
# |---|---|---|---|
# | 1 | the cliffs, by hand | c ≈ 5.5 bf16, 16.6 fp32, 36.7 fp64 | measured, same |
# | 2 | the fixed functions, ported from the paper's JAX code to PyTorch | — | checked against fp64 |
# | 3 | grokking a²+b² mod 97 without weight decay | 1-layer width-64 ReLU transformer, AdamW 1e-3, β₂ 0.98, full batch, 10,000 epochs, ε 1e-16 | same task and optimiser, 6,000 steps, 2 seeds, fp32 and a bf16 loss |
# | 4 | distillation where student = teacher | 1-layer transformer, a+b mod 53, T = 4 | the gradient at step 0 only |
#
# **Scaled down.** 6,000 instead of 10,000 steps (the fixed arm plateaus by about 4,000 here); 2 seeds instead of 5;
# the bf16 arm casts only the **logits** to bf16 before the loss, which is where the bug lives, instead of training the
# whole network in bf16. CPU only, about 20 minutes.

# %%
import json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(4)
DATA = Path.cwd().parent / "data" / "softmax_fix" if Path.cwd().name == "notebooks" else Path("data/softmax_fix")
DATA.mkdir(parents=True, exist_ok=True)
print("torch", torch.__version__, "| results cached in", DATA)

# %% [markdown]
# ## 1. The precision cliff, by hand
#
# Take two logits, `[m, 0]`, so the target is ahead by exactly the margin `m`. The exact target gradient is
# `p_t − 1 = −e^{−m}/(1+e^{−m})`:
# tiny but never zero. Find the margin where each dtype rounds it to exactly zero.

# %%
def standard_grad(m, dtype):
    z = torch.tensor([m, 0.0], dtype=dtype, requires_grad=True)
    F.cross_entropy(z[None], torch.tensor([0])).backward()
    return z.grad
rows = []
for dtype in (torch.bfloat16, torch.float32, torch.float64):
    cliff = next(m for m in np.arange(0, 60, 0.05) if standard_grad(float(m), dtype)[0].item() == 0.0)
    g = standard_grad(cliff + 1.0, dtype)
    rows.append(dict(dtype=str(dtype).split('.')[1], measured_cliff=round(cliff, 2), paper_cliff={torch.bfloat16: 5.5, torch.float32: 16.6, torch.float64: 36.7}[dtype],
                     target_grad_past_cliff=g[0].item(), other_grads=g[1].item(), sum_of_grads=g.sum().item()))
pd.DataFrame(rows)

# %% [markdown]
# Past the cliff the target gradient is exactly 0 while the other one is still positive, so the gradients sum to a
# positive number. The model keeps getting pushed to make the *other* logits smaller, forever, even though the loss is
# already as small as the dtype can represent.

# %% [markdown]
# ## 2. The fix, ported from the paper
#
# The paper's JAX code, line for line in PyTorch. The idea: never form `p_t` and subtract it from 1. Compute the
# margin `m = z_t − logsumexp(z_others)` and the loss `softplus(−m)` directly. Autograd then builds the target gradient
# as **minus the sum of the other gradients**, so they sum to zero by construction.

# %%
NEG_INF = -math.inf

def log_softmax_fixed(z):
    i_max = z.argmax(-1, keepdim=True)
    z_max = z.gather(-1, i_max)
    is_max = F.one_hot(i_max.squeeze(-1), z.shape[-1]).bool()
    shifted = torch.where(is_max, torch.zeros_like(z), z - z_max)
    others = torch.where(is_max, torch.full_like(z, NEG_INF), shifted)
    m = -torch.logsumexp(others, -1, keepdim=True)
    return shifted - F.softplus(-m)

def cross_entropy_fixed(z, t):
    z_t = z.gather(-1, t[..., None])
    is_t = F.one_hot(t, z.shape[-1]).bool()
    others = torch.where(is_t, torch.full_like(z, NEG_INF), z - z_t)
    m = -torch.logsumexp(others, -1)
    return F.softplus(-m).mean()

def soft_target_cross_entropy_fixed(z_s, z_t):
    """Distillation loss with the paper's cancellation-free gradient (value: −Σ p log q)."""
    log_q = log_softmax_fixed(z_s); q, p = log_q.exp(), log_softmax_fixed(z_t).exp()
    delta = z_s - z_t
    d = delta - (p * delta).sum(-1, keepdim=True)
    s = d - torch.log1p((p * torch.expm1(d)).sum(-1, keepdim=True))
    u = p * torch.expm1(s)
    g = u - q * u.sum(-1, keepdim=True)
    loss = -(p * log_q.detach()).sum(-1)
    return (loss + (g.detach() * (z_s - z_s.detach())).sum(-1)).mean()

def fixed_grad(m, dtype):
    z = torch.tensor([m, 0.0], dtype=dtype, requires_grad=True)
    cross_entropy_fixed(z[None], torch.tensor([0])).backward(); return z.grad
rows = []
for dtype in (torch.bfloat16, torch.float32):
    for m in (3.0, 10.0, 20.0, 40.0):
        exact = -math.exp(-m) / (1 + math.exp(-m))
        rows.append(dict(dtype=str(dtype).split('.')[1], margin=m, exact_target_grad=exact,
                         standard=standard_grad(m, dtype)[0].item(), fixed=fixed_grad(m, dtype)[0].item(),
                         fixed_sum=fixed_grad(m, dtype).sum().item()))
pd.DataFrame(rows)

# %% [markdown]
# The fixed target gradient follows the exact value until it underflows (around 10⁻³⁸ in fp32, far past any margin a
# model reaches), and the gradients sum to zero. Check that the *loss values* agree with PyTorch where PyTorch is right:

# %%
z = torch.randn(256, 10, dtype=torch.float64) * 3; t = torch.randint(0, 10, (256,))
print("max |fixed − F.cross_entropy| (fp64, ordinary logits):", (cross_entropy_fixed(z, t) - F.cross_entropy(z, t)).abs().item())
print("max |fixed − F.log_softmax|:", (log_softmax_fixed(z) - F.log_softmax(z, -1)).abs().max().item())

# %% [markdown]
# ## 3. Does it change training? Grokking without weight decay
#
# The paper's sharpest experiment: learn `a² + b² mod 97` from half of all 9,409 pairs, with **no weight decay**, so
# nothing stops the logits growing until they hit the cliff. A 1-layer, width-64 transformer reads the three tokens
# `a, b, =` and predicts the answer from the last position. AdamW, lr 1e-3, β = (0.9, 0.98), ε = 1e-16, full batch.
#
# We record, every 250 steps: held-out accuracy, the median training margin, and the **fraction of training samples
# whose target gradient is exactly zero**, which is the collapse itself.
#
# Each arm is cached in `data/softmax_fix/`; a rerun reads it instead of training again.

# %%
class Net(nn.Module):
    def __init__(s, p, d=64, heads=4):
        super().__init__()
        s.emb = nn.Embedding(p + 1, d); s.pos = nn.Parameter(torch.randn(3, d) * 0.02)
        s.att = nn.MultiheadAttention(d, heads, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d)); s.out = nn.Linear(d, p)
    def forward(s, x):
        h = s.emb(x) + s.pos; h = h + s.att(h, h, h, need_weights=False)[0]; h = h + s.mlp(h)
        return s.out(h[:, -1])

def margins(z, t):
    z = z.double(); is_t = F.one_hot(t, z.shape[-1]).bool()
    return z.gather(-1, t[:, None]).squeeze(-1) - torch.logsumexp(z.masked_fill(is_t, NEG_INF), -1)

def train(loss_name, loss_dtype, seed, p=97, steps=6000, every=250):
    f = DATA / f"{loss_name}_{loss_dtype}_s{seed}.json"
    if f.exists():
        return json.loads(f.read_text())
    torch.manual_seed(seed)
    a, b = [g.ravel() for g in torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")]
    y = (a * a + b * b) % p; X = torch.stack([a, b, torch.full_like(a, p)], 1)
    perm = torch.randperm(len(y)); tr, te = perm[: len(y) // 2], perm[len(y) // 2:]
    net = Net(p); opt = torch.optim.AdamW(net.parameters(), 1e-3, betas=(0.9, 0.98), eps=1e-16, weight_decay=0.0)
    lf = cross_entropy_fixed if loss_name == "fixed" else F.cross_entropy
    dt = dict(fp32=torch.float32, bf16=torch.bfloat16)[loss_dtype]; hist = []; t0 = time.time()
    for step in range(1, steps + 1):
        z = net(X[tr]); zl = z.to(dt)
        if step % every == 0:
            zl.retain_grad()
        loss = lf(zl, y[tr]).float(); opt.zero_grad(); loss.backward()
        if step % every == 0:
            gt = zl.grad.gather(-1, y[tr][:, None]).squeeze(-1)
            with torch.no_grad():
                acc = (net(X[te]).argmax(-1) == y[te]).float().mean().item()
            hist.append(dict(step=step, test_acc=acc, median_margin=margins(z.detach(), y[tr]).median().item(),
                             zero_target_grad=(gt == 0).float().mean().item(), grad_sum=zl.grad.float().sum(-1).abs().mean().item()))
        opt.step()
    print(f"{loss_name:8s} {loss_dtype} seed {seed}: test acc {hist[-1]['test_acc']:.3f} ({time.time() - t0:.0f}s)")
    f.write_text(json.dumps(hist)); return hist

RUNS = {(l, d, s): train(l, d, s) for d in ("fp32", "bf16") for l in ("standard", "fixed") for s in (0, 1)}

# %%
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for r, d in enumerate(("fp32", "bf16")):
    for (l, dd, s), h in RUNS.items():
        if dd != d: continue
        H = pd.DataFrame(h); c = "C3" if l == "standard" else "C0"; ls = "-" if s == 0 else "--"
        ax[r, 0].plot(H.step, H.test_acc, c, ls=ls, label=f"{l} seed {s}")
        ax[r, 1].plot(H.step, H.median_margin, c, ls=ls)
        ax[r, 2].plot(H.step, H.zero_target_grad, c, ls=ls)
    cliff = 16.6 if d == "fp32" else 5.5
    ax[r, 1].axhline(cliff, c="k", ls=":"); ax[r, 0].set_ylabel(f"loss in {d}")
    ax[r, 0].set_title("held-out accuracy"); ax[r, 1].set_title(f"median train margin (cliff {cliff})"); ax[r, 2].set_title("training samples with target gradient exactly 0")
    ax[r, 0].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %%
tab = pd.DataFrame([dict(loss_dtype=d, loss=l, seed=s, final_test_acc=h[-1]["test_acc"], best_test_acc=max(x["test_acc"] for x in h),
                         final_margin=h[-1]["median_margin"], zero_grad_fraction=h[-1]["zero_target_grad"]) for (l, d, s), h in RUNS.items()])
summary = tab.groupby(["loss_dtype", "loss"])[["final_test_acc", "final_margin", "zero_grad_fraction"]].mean()
print(summary.round(3).to_string()); tab.round(3)

# %% [markdown]
# Read the right-hand column first: it is the mechanism. With the standard loss the share of training samples that get
# **no** target gradient climbs once the margin passes the cliff (early in bf16, later in fp32); with the fixed loss it
# stays at zero. Whether that costs held-out accuracy is the left column, and the table above.
#
# **What we measured (2 seeds each, 6,000 steps):**
#
# | loss computed in | standard | fixed | samples with target gradient exactly 0 (standard → fixed) |
# |---|---|---|---|
# | fp32 | 0.712 | **0.750** | 79% → 0.1% |
# | bf16 (logits only) | **0.779** | 0.743 | 99.6% → 0.2% |
#
# * **fp32 agrees with the paper:** the fix is +3.8 points on both seeds. The paper's gap is far larger (61% → 23% for
#   the standard loss in their setup); ours is a smaller model run for fewer steps.
# * **bf16 does not:** the collapsed standard loss scores 3.6 points *higher*, although almost every sample gets no
#   target gradient. The collapse is real (right column) but here it did not cost accuracy. One candidate reason, not
#   tested: our bf16 arm casts only the logits, so the network itself still trains in fp32, unlike the paper's bf16 runs.
# * The robust finding is the mechanism, which both dtypes show cleanly; whether it hurts depends on the setup.

# %% [markdown]
# ## 4. Softmax Cancellation: distillation from yourself
#
# Copy a model and distil it into itself: student logits = teacher logits. The true gradient of the distillation loss
# is exactly zero. Measure what each implementation returns, at temperature 4 like the paper.

# %%
def soft_ce_standard(z_s, z_t):
    return -(F.softmax(z_t, -1) * F.log_softmax(z_s, -1)).sum(-1).mean()
torch.manual_seed(0)
logits = torch.randn(512, 97) * 8 / 4.0          # confident logits at temperature 4
rows = []
for dtype in (torch.bfloat16, torch.float32, torch.float64):
    for name, fn in (("standard", soft_ce_standard), ("fixed", soft_target_cross_entropy_fixed)):
        zs = logits.to(dtype).clone().requires_grad_(True); zt = logits.to(dtype)
        fn(zs, zt).backward()
        rows.append(dict(dtype=str(dtype).split('.')[1], loss=name, max_abs_grad=zs.grad.abs().max().item(), mean_abs_grad=zs.grad.abs().float().mean().item()))
pd.DataFrame(rows).pivot(index="dtype", columns="loss", values="max_abs_grad")

# %% [markdown]
# The exact answer is 0 in every row. The standard loss returns rounding noise, largest in bf16; the fixed loss
# returns zero, or noise many orders of magnitude smaller. In a real distillation run that noise is a random push
# applied every step, which is why the paper's bf16 student drifts away from its teacher.
#
# ## 5. What to take away
#
# * The bug is not exotic: it is `p_t − 1` evaluated in floating point. Any confident classifier trained long enough
#   meets it; bf16 meets it at a margin of only 5.5 nats.
# * Meeting it is not the same as being hurt by it: in our runs the fix helped in fp32 (+3.8 points) and the
#   collapsed loss did better in bf16 (+3.6 points). Measure on your own setup before assuming either.
# * The fix changes no values that were right, only gradients that were wrong (section 2's fp64 check).
# * Weight decay hides the bug by keeping logits small; that is one reason it went unnoticed.
# * PyTorch's `binary_cross_entropy_with_logits` and `F.cross_entropy` compute the *loss* stably; the collapse is in
#   the *gradient* of the target class, which they still form as `p − onehot`.
#
# **Limits.** 2 seeds, 6,000 steps, one small architecture, the bf16 arm only casts the logits; CPU.
#
# ## 6. Check your understanding
#
# 1. Why do the gradients of the standard loss stop summing to zero, and in which direction does the leftover push?
# 2. Why does weight decay make the collapse rarer?
# 3. The fixed loss builds the target gradient as minus the sum of the others. Why does that survive rounding when
#    `p_t − 1` does not?
# 4. In section 4, why is the standard loss's noise largest in bf16?
# 5. Would label smoothing (targets 0.9 / 0.1 instead of 1 / 0) avoid the collapse? What would it cost?
