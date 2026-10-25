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
# # Lost in the Middle: How Language Models Use Long Contexts
# Liu et al., 2023 — [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
#
# ## 0. What you are looking at
#
# **The claim.**
# Give a model many documents and one question.
# Exactly one document holds the answer.
# The paper found that accuracy depends on *where* that document sits:
# high when it is first, high-ish when it is last, and lowest in the middle.
# A U-shape.
#
# **Why it matters.**
# Every RAG system pastes retrieved chunks into a prompt.
# If the model reads the middle badly, then the order of the chunks matters,
# and "retrieve more chunks" can make answers worse.
#
# **What we run.**
# Two local models served by Ollama: `qwen2.5:3b` and `qwen2.5:7b`.
# The paper used GPT-3.5, Claude 1.3, MPT and LongChat (2023 models).
# We do not reproduce their numbers. We test whether the *shape* appears on current small models.
#
# **The one thing that changes between runs** is the index where the gold document is inserted.
# For a given question, the distractors and their order are fixed.
# If position does not matter, every curve below is flat at the "oracle" level.

# %%
import random, math, collections, re, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
from paperkit import llm, Cache, models

for m in ["qwen2.5:3b", "qwen2.5:7b"]:
    assert m in models(), f"ollama pull {m}"
print("models present")

# %% [markdown]
# ### 0.1 The data
#
# The paper used NaturalQuestions with Wikipedia passages.
# We **invent** every fact instead.
# Reason: a model may already know a Wikipedia answer, so a correct answer would not prove it read the document.
# An invented fact ("the Lundren Bridge rests on 34 stone arches") can only come from the prompt.
#
# The distractors are hard on purpose, like retrieved passages are:
#
# * **same-entity distractors** — other facts about the *same* bridge, town or ship, each with its own number or name;
# * **look-alike distractors** — the *same kind* of fact about a different, similar-sounding entity.
#
# So a model that skims for "a number near the word arches" will often be wrong.

# %%
SYL = ["vel","mor","ka","dren","sil","tho","ra","bek","lun","ost","fa","rin","gal","ve","nor","tak","shu","pel","dar","ix"]

def name(r, person=False):
    w = "".join(r.choice(SYL) for _ in range(r.randint(2, 3)))
    return (w.title() + " " + "".join(r.choice(SYL) for _ in range(2)).title()) if person else w

KINDS = {  # attribute: (question, sentence, value generator)
    "bridge": {
        "opened":   ("In what year did the {e} open?", "The {e} opened to traffic in {v} after a long construction.", lambda r: str(r.randint(1820, 1990))),
        "architect":("Who designed the {e}?", "The {e} was designed by the engineer {v}.", lambda r: name(r, person=True)),
        "length":   ("How long is the {e}, in metres?", "The {e} spans {v} metres from bank to bank.", lambda r: str(r.randint(120, 2400))),
        "river":    ("Which river does the {e} cross?", "The {e} crosses the {v} river near its mouth.", lambda r: name(r).title()),
        "arches":   ("How many arches does the {e} have?", "The {e} rests on {v} stone arches.", lambda r: str(r.randint(3, 41))),
    },
    "town": {
        "founded":  ("In what year was {e} founded?", "{e} was founded in {v} by a group of salt traders.", lambda r: str(r.randint(900, 1880))),
        "mayor":    ("Who is the mayor of {e}?", "The current mayor of {e} is {v}.", lambda r: name(r, person=True)),
        "population":("What is the population of {e}?", "{e} has a population of {v} residents.", lambda r: str(r.randint(2000, 90000))),
        "festival": ("Which festival is {e} known for?", "{e} is known for the annual {v} festival.", lambda r: name(r).title()),
        "altitude": ("At what altitude, in metres, does {e} lie?", "{e} lies at an altitude of {v} metres.", lambda r: str(r.randint(50, 2900))),
    },
    "ship": {
        "launched": ("In what year was the {e} launched?", "The {e} was launched in {v} from a northern shipyard.", lambda r: str(r.randint(1840, 1990))),
        "captain":  ("Who was the first captain of the {e}?", "The first captain of the {e} was {v}.", lambda r: name(r, person=True)),
        "crew":     ("How many crew did the {e} carry?", "The {e} carried a crew of {v} sailors.", lambda r: str(r.randint(12, 900))),
        "port":     ("What was the home port of the {e}?", "The home port of the {e} was {v}.", lambda r: name(r).title()),
        "tonnage":  ("What was the tonnage of the {e}?", "The {e} had a tonnage of {v} tons.", lambda r: str(r.randint(300, 52000))),
    },
}
FILLER = ["Local historians have written about it at length.", "It appears in several regional guidebooks.",
          "Records from the period are incomplete.", "Visitors often remark on its appearance.",
          "It was mentioned in a newspaper series in the last century.", "Several photographs of it survive in archives."]

def entity(r, kind):
    base = name(r).title()
    return {"bridge": f"{base} Bridge", "town": base, "ship": f"SS {base}"}[kind]

def passage(r, e, kind, attr, v):
    s = KINDS[kind][attr][1].format(e=e, v=v)
    extra = r.sample(FILLER, 2)
    return " ".join([extra[0], s, extra[1]]) if r.random() < .5 else " ".join([s] + extra)

def make_question(seed, n_docs):
    """One question, its gold document, and n_docs-1 hard distractors (each tagged with its value)."""
    r = random.Random(seed)
    kind = r.choice(list(KINDS)); attr = r.choice(list(KINDS[kind]))
    e = entity(r, kind); gold_v = KINDS[kind][attr][2](r)
    gold = {"title": e, "text": passage(r, e, kind, attr, gold_v), "type": "gold", "value": gold_v}
    dis = []
    for a in [a for a in KINDS[kind] if a != attr]:                     # same entity, other facts
        v = KINDS[kind][a][2](r)
        dis.append({"title": e, "text": passage(r, e, kind, a, v), "type": "same-entity", "value": v})
    while len(dis) < n_docs - 1:                                         # look-alike entities
        e2 = entity(r, kind)
        if e2 == e: continue
        a = attr if r.random() < .6 else r.choice(list(KINDS[kind]))
        v = KINDS[kind][a][2](r)
        dis.append({"title": e2, "text": passage(r, e2, kind, a, v), "type": "look-alike", "value": v})
    r.shuffle(dis)
    return {"question": KINDS[kind][attr][0].format(e=e), "answer": gold_v, "gold": gold,
            "distractors": dis[: n_docs - 1], "kind": kind, "attr": attr}

INSTR = ("Write a high-quality answer for the given question using only the provided search results "
         "(some of which might be irrelevant).")

def build_prompt(q, pos, n_docs):
    """The paper's prompt format. `pos` is the 0-based index of the gold document."""
    docs = list(q["distractors"][: n_docs - 1]); docs.insert(pos, q["gold"])
    body = "\n".join(f"Document [{i+1}](Title: {d['title']}) {d['text']}" for i, d in enumerate(docs))
    return f"{INSTR}\n\n{body}\n\nQuestion: {q['question']}\nAnswer:"

def correct(text, answer):
    """The paper's metric: the gold answer string appears anywhere in the output.
    Thousands separators are removed first, so "51,119" matches "51119"."""
    return answer.lower() in re.sub(r"(?<=\d),(?=\d)", "", text).lower()

# %% [markdown]
# One question, as a table.
# Every row is one document the model will see.
#
# | column | meaning | values |
# |---|---|---|
# | `type` | role of the document | `gold` (holds the answer), `same-entity`, `look-alike` |
# | `title` | entity the document is about | invented name |
# | `value` | the fact's value inside that document | year, count, or invented name |
# | `text` | the passage, one fact plus two filler sentences | ~40 tokens |

# %%
q = make_question(seed=1, n_docs=10)
print("QUESTION:", q["question"], "   GOLD ANSWER:", q["answer"])
pd.set_option("display.max_colwidth", 90)
pd.DataFrame([q["gold"]] + q["distractors"])[["type", "title", "value", "text"]]

# %% [markdown]
# And the exact prompt the model receives, here with 5 documents and the gold one at position 3 (index 2):

# %%
print(build_prompt(make_question(1, 5), pos=2, n_docs=5))

# %% [markdown]
# ## 1. The experiment, drawn
#
# Each row is one prompt.
# The grey boxes are distractors, in a fixed order.
# The orange box is the gold document. Only it moves.

# %%
def draw_layout(n=10, positions=(0, 2, 5, 7, 9)):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for row, p in enumerate(positions):
        for i in range(n):
            c = "#e8710a" if i == p else "#c9ccd1"
            ax.add_patch(mpatches.FancyBboxPatch((i, -row), .85, .7, boxstyle="round,pad=0.02", color=c))
        ax.text(n + .2, -row + .35, f"gold at {p+1}/{n}", va="center", fontsize=9)
        ax.text(-1.8, -row + .35, "prompt →", va="center", fontsize=8, color="#666")
    ax.text(n / 2, .95, "documents in the prompt (left = first read)", ha="center", fontsize=9)
    ax.set_xlim(-2, n + 2.5); ax.set_ylim(-len(positions) + .5, 1.3); ax.axis("off")
    ax.text(n + .2, -len(positions) + .7, "+ question at the end", fontsize=8, color="#666")
    plt.show()

draw_layout()

# %% [markdown]
# Two baselines frame the curve:
#
# * **closed-book** — the question with *no* documents. Facts are invented, so this should be near 0%. If it is not, the scorer is broken.
# * **oracle** — the question with *only* the gold document. This is the ceiling: what the model scores when there is nothing to get lost in.
#
# Everything in between is the cost of the distractors, and the question is whether that cost depends on position.

# %% [markdown]
# ## 2. Run it
#
# 40 questions per cell. Temperature 0, so each call is deterministic and the spread comes from the questions.
# Every finished call is appended to `data/lost_in_the_middle.jsonl`; rerunning the cell resumes, it does not recompute.

# %%
MODELS = ["qwen2.5:3b", "qwen2.5:7b"]
SIZES = [10, 30, 60]
N_Q = 40
cache = Cache("lost_in_the_middle")

def positions(n):
    return sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})

def run(model, q_seed, n_docs, pos, mode="sweep"):
    key = f"{model}|{mode}|{n_docs}|{pos}|{q_seed}"
    if (row := cache.get(key)) is None:
        q = make_question(q_seed, max(SIZES))
        if mode == "closed":
            p = f"Answer the question.\n\nQuestion: {q['question']}\nAnswer:"
        elif mode == "oracle":
            p = build_prompt(q, 0, 1)
        else:
            p = build_prompt(q, pos, n_docs)
        out = llm(p, model=model, num_ctx=8192, max_tokens=40)
        row = cache.put(key, {"model": model, "mode": mode, "n_docs": n_docs, "pos": pos, "q": q_seed,
                              "answer": q["answer"], "output": out["text"], "prompt_tokens": out["prompt_tokens"],
                              "correct": correct(out["text"], q["answer"])})
    return row

jobs = [(m, s, 0, 0, "closed") for m in MODELS for s in range(N_Q)]
jobs += [(m, s, 1, 0, "oracle") for m in MODELS for s in range(N_Q)]
jobs += [(m, s, n, p, "sweep") for m in MODELS for n in SIZES for p in positions(n) for s in range(N_Q)]
todo = sum(cache.get(f"{m}|{mode}|{n}|{p}|{s}") is None for m, s, n, p, mode in jobs)
print(f"{len(jobs)} calls in the design, {todo} still to run")
rows = [run(*j) for j in jobs]
df = pd.DataFrame(rows)
df["correct"] = [correct(o, a) for o, a in zip(df.output, df.answer)]   # always rescore from the raw output, never trust a cached flag
print("finished:", len(df))

# %% [markdown]
# **Check the instrument before reading the result.**
# A long prompt that Ollama silently cut short would look exactly like "lost in the middle".
# So: the longest prompt must fit well inside `num_ctx=8192`.

# %%
print(df.groupby("n_docs")["prompt_tokens"].agg(["min", "max"]).rename(columns={"min": "min prompt tokens", "max": "max prompt tokens"}))
assert df["prompt_tokens"].max() < 8192 * 0.9, "prompt near the context limit - truncation risk"

# %% [markdown]
# ## 3. Baselines

# %%
base = df[df["mode"].isin(["closed", "oracle"])].groupby(["model", "mode"])["correct"].mean().unstack()
print((base * 100).round(1).to_string())
ax = (base * 100).plot.bar(figsize=(6, 3.2), color=["#9aa0a6", "#1a73e8"], rot=0)
ax.set_ylabel("accuracy %"); ax.set_ylim(0, 105); ax.set_title("No documents vs only the gold document")
plt.show()

# %% [markdown]
# ## 4. The curve
#
# x = where the gold document sits (as a fraction: 0 = first, 1 = last).
# Bars are 95% Wilson intervals over 40 questions — wide, because 40 is small.
# The dashed line is the oracle ceiling for that model.

# %%
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

sw = df[df["mode"] == "sweep"]
curve = sw.groupby(["model", "n_docs", "pos"])["correct"].agg(["sum", "count"]).reset_index()
curve["acc"] = curve["sum"] / curve["count"]
curve["rel_pos"] = curve["pos"] / (curve["n_docs"] - 1)
curve[["lo", "hi"]] = curve.apply(lambda r: pd.Series(wilson(r["sum"], r["count"])), axis=1)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
colors = {10: "#34a853", 30: "#1a73e8", 60: "#d93025"}
for ax, m in zip(axes, MODELS):
    for n in SIZES:
        c = curve[(curve.model == m) & (curve.n_docs == n)]
        ax.errorbar(c.rel_pos, c.acc * 100, yerr=[(c.acc - c.lo) * 100, (c.hi - c.acc) * 100],
                    marker="o", capsize=3, label=f"{n} docs", color=colors[n])
    ax.axhline(base.loc[m, "oracle"] * 100, ls="--", color="#666", lw=1, label="oracle (gold only)")
    ax.set_title(m); ax.set_xlabel("position of the gold document (0 = first, 1 = last)")
    ax.set_xticks([0, .25, .5, .75, 1])
axes[0].set_ylabel("accuracy %"); axes[0].legend(fontsize=8); axes[0].set_ylim(0, 105)
plt.tight_layout(); plt.show()

table = curve.pivot_table(index=["model", "n_docs"], columns="pos", values="acc")
print((table * 100).round(0).to_string())

# %% [markdown]
# The numbers printed below are computed from the run, not written by hand.

# %%
for m in MODELS:
    for n in SIZES:
        c = curve[(curve.model == m) & (curve.n_docs == n)].set_index("pos")["acc"]
        first, last, mid = c.iloc[0], c.iloc[-1], c.iloc[1:-1].min()
        print(f"{m:11s} {n:2d} docs: first {first:5.0%}  worst middle {mid:5.0%}  last {last:5.0%}  "
              f"-> worst middle is {100 * (max(first, last) - mid):.0f} points below the better edge")

# %% [markdown]
# ## 5. What the wrong answers are
#
# When the model is wrong, *what* did it say?
# We look up whether its output contains the value from some distractor.
#
# * **same-entity** — it answered with another fact about the right entity (e.g. the length when asked for arches);
# * **look-alike** — it answered with the right *kind* of fact, but from a similar entity;
# * **other** — neither: a refusal, an invented value, or a reformatted answer.

# %%
def error_type(row):
    q = make_question(row["q"], max(SIZES))
    shown = q["distractors"][: row["n_docs"] - 1]
    out = row["output"].lower()
    for t in ["same-entity", "look-alike"]:
        if any(d["value"].lower() in out for d in shown if d["type"] == t):
            return t
    return "other"

wrong = sw[~sw["correct"]].copy()
wrong["error"] = wrong.apply(error_type, axis=1)
et = wrong.groupby(["model", "error"]).size().unstack(fill_value=0)
print(et.to_string())
ax = et.plot.bar(stacked=True, figsize=(6, 3.2), rot=0, color={"same-entity": "#e8710a", "look-alike": "#1a73e8", "other": "#9aa0a6"})
ax.set_ylabel("wrong answers"); ax.set_title("Where wrong answers came from")
plt.show()

print("\nthree wrong answers, verbatim:")
for _, r in wrong.head(3).iterrows():
    q = make_question(r["q"], max(SIZES))
    print(f"- [{r['model']}, {r['n_docs']} docs, gold at {r['pos']+1}] {q['question']}  gold={r['answer']!r}  said={r['output'].strip()[:80]!r}  ({r['error']})")

# %% [markdown]
# ## 6. What to take away for RAG
#
# Read the results above before this section: the conclusion is whatever the curves show, not what the paper showed.
#
# * If the curves dip in the middle, **put the highest-ranked chunk first** (or first and last) rather than in retrieval order reversed or shuffled.
# * If the curves fall as documents are added (the 60-doc line below the 10-doc line), **more retrieved chunks is not free**: fewer, better chunks win.
# * The gap between the oracle and the curves is the price of the distractors. A reranker that drops distractors buys back that gap; reordering only moves you along the curve.
#
# **Limits of this run.**
# 40 questions per point; intervals are ±15 points.
# Passages are short (~40 tokens), so 60 docs is only ~2.7k tokens — far below the 32k context these models accept.
# Invented facts and templated sentences are easier to skim than real Wikipedia text.

# %% [markdown]
# ## 7. Check your understanding
#
# 1. Why are the facts invented instead of taken from Wikipedia? What would a correct answer *not* prove otherwise?
# 2. Closed-book accuracy is the first thing to look at. What would a closed-book score of 30% tell you about the scorer?
# 3. The distractors stay in the same order while the gold document moves. What confound would appear if each position used freshly shuffled distractors?
# 4. Section 2 asserts that prompts are well inside `num_ctx`. Describe the result you would get if Ollama truncated the *start* of a long prompt — which positions would fail?
# 5. Look at the error breakdown. If most errors are "same-entity", what does that say about how the model reads — and would a reranker fix it?
# 6. You have a RAG pipeline that retrieves 20 chunks. Using your measured curve, write down the chunk order you would use and the number of chunks you would keep.
