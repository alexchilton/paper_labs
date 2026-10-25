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
# # Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
# Wei et al., 2022 — [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
#
# ## 0. What you are looking at
#
# **The claim.**
# Show a model a few worked examples whose answers *write out the steps* before the final number,
# and it solves multi-step maths word problems far better than if the examples show only the final number.
# Nothing is trained. Only the examples in the prompt change.
#
# **The second claim, and the more interesting one.**
# The gain is *emergent*: it appears only above a certain model size.
# Small models write fluent-looking steps that are wrong, and do no better — or worse — than answering directly.
#
# **What we run.**
# Four sizes of one model family, served locally by Ollama: Qwen2.5 at 0.5B, 1.5B, 3B and 7B.
# The paper used LaMDA, GPT-3 and PaLM up to 540B, in 2022.
# Our models are *instruction-tuned* and were trained on step-by-step data after this paper came out,
# so we expect their "direct" answers to be stronger than 2022 models' — that changes the size of the gap, and we say so where it shows.
#
# **The one thing that changes between arms** is the format of the 8 worked examples in the prompt.
# The questions, the model and the decoding settings are identical.
#
# ### 0.1 The data
#
# **GSM8K** (Cobbe et al., 2021): grade-school maths word problems, 2–8 steps each, written by people.
# We use the first 150 of the 1,319 test problems, and the first 8 *training* problems as the worked examples.
#
# | column | meaning | example |
# |---|---|---|
# | `question` | the word problem | "Natalia sold clips to 48 of her friends in April…" |
# | `answer` | a written rationale with calculator notes `<<48/2=24>>`, then `#### <final number>` | "Natalia sold 48/2 = <<48/2=24>>24 clips in May. … #### 72" |
#
# Only the final number is scored: exact numeric match.

# %%
import re, sys, math
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
from paperkit import llm, Cache, models

MODELS = ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]
for m in MODELS:
    assert m in models(), f"ollama pull {m}"

train = load_dataset("openai/gsm8k", "main", split="train")
test = load_dataset("openai/gsm8k", "main", split="test")
N_TEST = 150
pd.set_option("display.max_colwidth", 120)
pd.DataFrame(test.select(range(3)))

# %% [markdown]
# ## 1. The four prompt formats
#
# Every arm shows the same 8 training problems. Only what follows "A:" differs.
#
# | arm | exemplar answer looks like | what it tests |
# |---|---|---|
# | **standard** | `The answer is 72.` | the baseline: few-shot, answer only |
# | **chain-of-thought** | `Natalia sold 48/2 = 24 clips in May. … The answer is 72.` | the paper's method |
# | **equation only** | `48/2 = 24. 48+24 = 72. The answer is 72.` | is it the *maths* or the *language*? (paper's ablation) |
# | **reasoning after answer** | `The answer is 72. Natalia sold 48/2 = 24 …` | are the steps *used* to compute, or decoration? (paper's ablation) |
#
# The last arm is the sharpest test.
# A transformer produces each token from the tokens before it.
# If the steps come *after* the answer, they cannot have helped compute it.
# So if CoT works by giving the model room to compute, "reasoning after" should fall back to the standard score.

# %%
def gold(ans):                 # "#### 72" -> 72.0
    return float(ans.split("####")[-1].strip().replace(",", ""))

def rationale(ans):            # prose steps, calculator notes removed
    body = ans.split("####")[0]
    return " ".join(re.sub(r"<<[^>]*>>", "", body).split())

def equations(ans):            # only the calculator notes: "48/2 = 24. 48+24 = 72."
    return " ".join(f"{e.split('=')[0]} = {e.split('=')[1]}." for e in re.findall(r"<<([^>]*)>>", ans))

def fmt_num(x):
    return str(int(x)) if x == int(x) else str(x)

EX = [train[i] for i in range(8)]
def exemplar(row, arm):
    a = f"The answer is {fmt_num(gold(row['answer']))}."
    body = {"standard": a,
            "cot": f"{rationale(row['answer'])} {a}",
            "equation": f"{equations(row['answer'])} {a}",
            "after": f"{a} {rationale(row['answer'])}"}[arm]
    return f"Q: {row['question']}\nA: {body}"

def build_prompt(question, arm):
    return "\n\n".join(exemplar(r, arm) for r in EX) + f"\n\nQ: {question}\nA:"

ARMS = ["standard", "cot", "equation", "after"]
for arm in ARMS:
    print(f"--- {arm} ---\n{exemplar(EX[0], arm)}\n")

# %% [markdown]
# **Scoring.** We take the number after the first "The answer is"; if the model never writes that phrase, the last number in its output.
# The same rule applies to every arm, so a format slip costs every arm equally.

# %%
def extract(text):
    m = re.search(r"answer is\s*:?\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
    nums = re.findall(r"-?[\d,]*\.?\d+", text)
    s = m.group(1) if m else (nums[-1] if nums else None)
    try:
        return float(s.replace(",", "")) if s else None
    except ValueError:
        return None

for t in ["The answer is 1,250.", "So she has $18 left. The answer is $18.", "I think 7 and then 9", "no idea"]:
    print(f"{t!r:45} -> {extract(t)}")

# %% [markdown]
# ## 2. Run it
#
# 150 questions × 4 arms × 4 models = 2,400 calls, temperature 0, same `max_tokens=400` for every arm
# (so a short answer is the model's choice, not a cap).
# Calls are cached to `data/chain_of_thought.jsonl`; rerunning resumes.

# %%
cache = Cache("chain_of_thought")

def run(model, i, arm):
    key = f"{model}|{arm}|{i}"
    if (row := cache.get(key)) is None:
        q = test[i]
        out = llm(build_prompt(q["question"], arm), model=model, num_ctx=8192, max_tokens=400, stop=["\nQ:", "\n\nQ:"])
        pred, g = extract(out["text"]), gold(q["answer"])
        row = cache.put(key, {"model": model, "arm": arm, "i": i, "gold": g, "pred": pred, "output": out["text"],
                              "output_tokens": out["output_tokens"], "prompt_tokens": out["prompt_tokens"],
                              "correct": pred is not None and abs(pred - g) < 1e-6})
    return row

todo = sum(cache.get(f"{m}|{a}|{i}") is None for m in MODELS for a in ARMS for i in range(N_TEST))
print(f"{len(MODELS) * len(ARMS) * N_TEST} calls in the design, {todo} still to run")
df = pd.DataFrame([run(m, i, a) for m in MODELS for a in ARMS for i in range(N_TEST)])
print("finished:", len(df), "  max prompt tokens:", df.prompt_tokens.max())

# %% [markdown]
# **Check the instrument first.** Did each arm actually change what the model wrote?
# If "standard" outputs are as long as "cot" outputs, the instruct model is reasoning anyway and the arms are not different treatments.

# %%
ln = df.pivot_table(index="model", columns="arm", values="output_tokens", aggfunc="median")[ARMS].reindex(MODELS)
print("median output tokens per answer:\n", ln.round(0).to_string())

# Did the model copy the exemplar's *shape*? standard/after exemplars start with "The answer is";
# equation exemplars contain no words before the answer. We count outputs that match.
def follows(row):
    t = row.output.strip()
    if row.arm in ("standard", "after"):
        return t.lower().startswith("the answer is")
    if row.arm == "equation":
        head = t.split("The answer is")[0]
        return len(re.findall(r"[A-Za-z]{4,}", head)) <= 2
    return True
df["follows_format"] = df.apply(follows, axis=1)
fc = df[df.arm != "cot"].pivot_table(index="model", columns="arm", values="follows_format", aggfunc="mean").reindex(MODELS)
print("\nshare of outputs that copy the exemplar format:\n", (fc * 100).round(0).to_string())

# %% [markdown]
# ## 3. The result

# %%
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

acc = df.groupby(["model", "arm"])["correct"].agg(["sum", "count"]).reset_index()
acc["acc"] = acc["sum"] / acc["count"]
acc[["lo", "hi"]] = acc.apply(lambda r: pd.Series(wilson(r["sum"], r["count"])), axis=1)
table = acc.pivot(index="model", columns="arm", values="acc")[ARMS].reindex(MODELS)
print("accuracy %\n", (table * 100).round(1).to_string())

size = {"qwen2.5:0.5b": 0.5, "qwen2.5:1.5b": 1.5, "qwen2.5:3b": 3, "qwen2.5:7b": 7}
colors = {"standard": "#9aa0a6", "cot": "#e8710a", "equation": "#1a73e8", "after": "#34a853"}
fig, ax = plt.subplots(figsize=(7, 4))
for arm in ARMS:
    a = acc[acc.arm == arm].set_index("model").reindex(MODELS)
    x = [size[m] for m in MODELS]
    ax.errorbar(x, a.acc * 100, yerr=[(a.acc - a.lo) * 100, (a.hi - a.acc) * 100], marker="o", capsize=3,
                label=arm, color=colors[arm])
ax.set_xscale("log"); ax.set_xticks(list(size.values())); ax.set_xticklabels([f"{v}B" for v in size.values()])
ax.set_xlabel("model size (parameters, log scale)"); ax.set_ylabel("GSM8K accuracy % (150 problems)")
ax.set_title("Same model, same questions — only the worked examples differ"); ax.legend()
plt.show()

# %%
for m in MODELS:
    r = table.loc[m]
    print(f"{m:13s} CoT − standard = {100 * (r['cot'] - r['standard']):+5.1f} pts   "
          f"reasoning-after − standard = {100 * (r['after'] - r['standard']):+5.1f} pts   "
          f"equation − standard = {100 * (r['equation'] - r['standard']):+5.1f} pts")

# %% [markdown]
# ## 4. Same question, both arms
#
# The gain is an average. Below: for the largest model, how many problems did CoT fix, and how many did it break?
# Then one of each, verbatim.

# %%
big = MODELS[-1]
w = df[df.model == big].pivot(index="i", columns="arm", values="correct")
flow = pd.crosstab(w["standard"].map({True: "standard right", False: "standard wrong"}),
                   w["cot"].map({True: "CoT right", False: "CoT wrong"}))
print(flow.to_string())

def show(i, arm):
    r = df[(df.model == big) & (df.arm == arm) & (df.i == i)].iloc[0]
    print(f"  [{arm}] pred={r.pred} gold={r.gold}\n    " + r.output.strip().replace("\n", "\n    ")[:700])

fixed = w[(~w["standard"].astype(bool)) & (w["cot"].astype(bool))].index
broke = w[(w["standard"].astype(bool)) & (~w["cot"].astype(bool))].index
for title, idx in [("CoT FIXED this one:", fixed), ("CoT BROKE this one:", broke)]:
    if len(idx):
        i = idx[0]; print(f"\n{title}\nQ: {test[i]['question']}")
        show(i, "standard"); show(i, "cot")

# %% [markdown]
# ## 5. Is a wrong chain wrong arithmetic, or a wrong plan?
#
# The paper hand-labelled errors. We can check one kind automatically:
# every `a op b = c` the model writes can be recomputed.
# If a chain contains an equation whose result is wrong, the error is at least partly *arithmetic*.

# %%
EQ = re.compile(r"(-?\d[\d,]*\.?\d*)\s*([+\-*/×x])\s*(-?\d[\d,]*\.?\d*)\s*=\s*\$?(-?\d[\d,]*\.?\d*)")
def bad_arithmetic(text):
    for a, op, b, c in EQ.findall(text):
        try:
            a, b, c = (float(v.replace(",", "")) for v in (a, b, c))
            v = {"+": a + b, "-": a - b, "*": a * b, "×": a * b, "x": a * b, "/": a / b if b else math.nan}[op]
            if not math.isclose(v, c, rel_tol=1e-3, abs_tol=0.01):
                return True
        except (ValueError, ZeroDivisionError):
            pass
    return False

cw = df[(df.arm == "cot") & (~df.correct)].copy()
cw["arith"] = cw.output.map(bad_arithmetic)
err = cw.groupby("model")["arith"].agg(wrong_answers="count", with_a_bad_equation="sum").reindex(MODELS)
err["share"] = (err.with_a_bad_equation / err.wrong_answers).map("{:.0%}".format)
print(err.to_string())

# %% [markdown]
# ## 6. What to take away
#
# Read section 3 before this: the conclusion is what the table shows, not what the paper showed.
#
# * The question the paper asks is not "does CoT help?" but "**at what size** does it start to help?".
#   Look at where the orange line crosses the grey one.
# * The **reasoning-after** arm tells you whether the written steps do work.
#   If it scores like *standard*, the tokens before the answer are where the computation happens — the order matters, not the text.
# * The **equation-only** arm tells you whether the prose matters or only the arithmetic.
# * Modern instruct models reason step by step even when not asked; the length table in section 2 shows how far each model obeyed the "answer only" examples.
#   Where it did not, the standard arm is not a clean baseline, and the gap understates the 2022 effect.
#
# **Limits.** 150 problems → each accuracy has a ±7–8 point interval. One model family. Greedy decoding only (no self-consistency).
#
# ## 7. Check your understanding
#
# 1. Why do all four arms use the *same* 8 training problems, rather than the best examples for each format?
# 2. Explain in two sentences why "reasoning after answer" is the test that separates "the steps compute" from "the steps look nice".
# 3. A model's standard-arm outputs have a median of 90 tokens. What does that tell you, and what does it do to the CoT − standard gap?
# 4. Section 5 finds a bad equation in some wrong chains. Why is "no bad equation" *not* proof that the arithmetic was right?
# 5. The paper calls CoT "emergent". Using your plot, at what size would you say it emerges for Qwen2.5 — and how confident are you, given the error bars?
# 6. You have a 1.5B model on a phone and want better maths. Based on these results, is CoT prompting worth the extra tokens? What would you try instead?
