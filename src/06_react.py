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
# # ReAct: Synergizing Reasoning and Acting in Language Models
# Yao et al., 2022 — [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
#
# ## 0. What you are looking at
#
# **The claim.**
# A model that answers multi-hop questions by *thinking only* (chain-of-thought) makes up facts.
# A model that *acts only* (calls a search tool, step after step) loses track of what it is doing.
# Interleave the two — **Thought → Action → Observation → Thought → …** — and it does better than either.
# This loop is the skeleton of nearly every LLM agent built since.
#
# **What we run.**
# The paper used PaLM-540B on HotpotQA with a live Wikipedia API.
# We use local `qwen2.5:3b` and `qwen2.5:7b`, and an **invented** mini-encyclopedia, so:
#
# * the model cannot know any answer in advance — the only route is to search;
# * every run is offline and repeatable.
#
# **Four arms**, the paper's four:
#
# | arm | what the model may do |
# |---|---|
# | **standard** | answer straight away |
# | **CoT** | think step by step, then answer — no tools |
# | **Act** | call `search[...]` / `finish[...]` — no written thoughts |
# | **ReAct** | write a thought before each action |
#
# The same two worked trajectories are the few-shot examples for Act and ReAct; Act's copy has the thoughts deleted.
# **That deletion is the only difference between those two arms.**
#
# ### 0.1 The data: an invented encyclopedia
#
# Three kinds of page: **bridges**, **people** (engineers), **towns**.
# A bridge page names its designer; a person page names their birthplace; a town page gives its founding year and population.
# Questions need **2 or 3 hops** through these links, a **comparison** of two pages,
# or a **deep compare**: follow two 3-hop chains and compare the ends (6 searches, so the agent must keep track of what it has found).
#
# | column | meaning | example |
# |---|---|---|
# | `question` | the question | "In which town was the designer of the Velmora Bridge born?" |
# | `answer` | the gold answer | "Rinost" |
# | `type` | `2-hop`, `3-hop`, `compare` or `deep compare` | |
# | `path` | the pages a correct search sequence visits | `["Velmora Bridge", "Kadren Silor", "Rinost"]` |

# %%
import random, re, sys, math, difflib, collections
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
from paperkit import llm, Cache, models

MODELS = ["qwen2.5:3b", "qwen2.5:7b"]
for m in MODELS:
    assert m in models(), f"ollama pull {m}"

r = random.Random(7)
SYL = ["vel","mor","ka","dren","sil","tho","ra","bek","lun","ost","fa","rin","gal","ve","nor","tak","shu","pel","dar","ix"]
def word(k=2): return "".join(r.choice(SYL) for _ in range(k)).title()

towns = {}
while len(towns) < 40:
    t = word(r.choice([2, 3]))
    towns[t] = {"founded": r.randint(900, 1880), "population": r.randint(2000, 90000), "river": word()}
people = {}
while len(people) < 40:
    p = f"{word()} {word()}"
    people[p] = {"born": r.choice(list(towns)), "year": r.randint(1790, 1950)}
bridges = {}
while len(bridges) < 40:
    b = f"{word()} Bridge"
    bridges[b] = {"designer": r.choice(list(people)), "opened": r.randint(1820, 1990), "length": r.randint(120, 2400)}

PAGES = {}
for t, v in towns.items():
    PAGES[t] = (f"{t} is a town on the {v['river']} river. It was founded in {v['founded']}. "
                f"{t} has a population of {v['population']}. It is known for its covered market.")
for p, v in people.items():
    PAGES[p] = (f"{p} was a civil engineer, born in {v['year']} in the town of {v['born']}. "
                f"{p.split()[0]} trained as a surveyor before turning to bridges.")
for b, v in bridges.items():
    PAGES[b] = (f"The {b} opened in {v['opened']}. It was designed by {v['designer']}. "
                f"The bridge is {v['length']} metres long.")
print(f"{len(PAGES)} pages:", len(towns), "towns,", len(people), "people,", len(bridges), "bridges")
for k in [list(bridges)[0], bridges[list(bridges)[0]]["designer"], people[bridges[list(bridges)[0]]["designer"]]["born"]]:
    print(f"\n[{k}]\n{PAGES[k]}")

# %%
def make_questions(n=80, seed=1):
    g = random.Random(seed); qs = []
    bl = list(bridges)
    while len(qs) < n:
        kind = ["2-hop", "3-hop", "compare", "deep compare"][len(qs) % 4]
        b = g.choice(bl); d = bridges[b]["designer"]; t = people[d]["born"]
        if kind == "2-hop":
            qs.append({"question": f"In which town was the designer of the {b} born?", "answer": t, "type": kind, "path": [b, d, t]})
        elif kind == "3-hop":
            qs.append({"question": f"In what year was the birthplace of the designer of the {b} founded?",
                       "answer": str(towns[t]["founded"]), "type": kind, "path": [b, d, t]})
        elif kind == "deep compare":
            b2 = g.choice(bl); d2 = bridges[b2]["designer"]; t2 = people[d2]["born"]
            if b2 == b or towns[t]["founded"] == towns[t2]["founded"]: continue
            first = b if towns[t]["founded"] < towns[t2]["founded"] else b2
            qs.append({"question": f"Which bridge's designer was born in the older town (the town founded earlier): the {b} or the {b2}?",
                       "answer": first, "type": kind, "path": [b, d, t, b2, d2, t2]})
        else:
            b2 = g.choice(bl)
            if b2 == b or bridges[b]["opened"] == bridges[b2]["opened"]: continue
            first = b if bridges[b]["opened"] < bridges[b2]["opened"] else b2
            qs.append({"question": f"Which opened first, the {b} or the {b2}?", "answer": first, "type": kind, "path": [b, b2]})
    return qs

QS = make_questions()
pd.set_option("display.max_colwidth", 100)
pd.DataFrame(QS).head(6)

# %% [markdown]
# ## 1. The tool
#
# One tool, like the paper's Wikipedia API: `search[title]` returns the page.
# A miss returns the five closest titles, so the model can correct a misspelling.
# `finish[answer]` ends the episode.

# %%
def search(q):
    q = q.strip().strip('"').strip("'")
    if q.lower().startswith("the "): q = q[4:]
    for k in PAGES:
        if k.lower() == q.lower():
            return PAGES[k]
    close = difflib.get_close_matches(q, PAGES.keys(), n=5, cutoff=0.0)
    return f"Could not find [{q}]. Similar: {close}."

print(search(QS[0]["path"][0]))
print(search("Velmoor Bridge"))

# %% [markdown]
# ## 2. The loop, drawn
#
# ```
#            ┌──────────────────────── prompt grows each turn ───────────────────────┐
#  question ─►  Thought 1 ─► Action 1: search[X] ─► Observation 1 (page text) ─►  Thought 2 ─► …  ─► Action n: finish[answer]
#            └─ model writes ─┘                └──── our code writes ────┘
# ```
#
# The model writes until it emits an action and we **stop it** there (stop sequence `Observation`).
# Our code runs the action, pastes the result in as the observation, and hands the prompt back.
# For **Act**, the same loop runs with no thought lines.

# %%
B0 = list(bridges)[0]; D0 = bridges[B0]["designer"]; T0 = people[D0]["born"]
B1, B2 = list(bridges)[1], list(bridges)[2]
F12 = B1 if bridges[B1]["opened"] < bridges[B2]["opened"] else B2

EXAMPLES = [
    (f"In what year was the birthplace of the designer of the {B0} founded?", [
        (f"I need the designer of the {B0} first.", f"search[{B0}]"),
        (f"The {B0} was designed by {D0}. Now I need where {D0} was born.", f"search[{D0}]"),
        (f"{D0} was born in {T0}. Now I need when {T0} was founded.", f"search[{T0}]"),
        (f"{T0} was founded in {towns[T0]['founded']}. So the answer is {towns[T0]['founded']}.", f"finish[{towns[T0]['founded']}]"),
    ]),
    (f"Which opened first, the {B1} or the {B2}?", [
        (f"I need the opening year of each bridge. First the {B1}.", f"search[{B1}]"),
        (f"The {B1} opened in {bridges[B1]['opened']}. Now the {B2}.", f"search[{B2}]"),
        (f"The {B2} opened in {bridges[B2]['opened']}. {F12} opened first.", f"finish[{F12}]"),
    ]),
]
QS = [q for q in QS if q["path"][0] not in (B0, B1, B2)]   # never test on an exemplar's bridge

INSTR_TOOLS = ("Answer the question by interleaving {what} steps. "
               "Action can be: search[title], which returns the encyclopedia page with that exact title, "
               "or finish[answer], which returns the answer and ends the task.")

def trajectory(q, steps, thoughts):
    out = [f"Question: {q}"]
    for i, (th, act) in enumerate(steps, 1):
        if thoughts: out.append(f"Thought {i}: {th}")
        out.append(f"Action {i}: {act}")
        if not act.startswith("finish"):
            out.append(f"Observation {i}: {search(act[7:-1])}")
    return "\n".join(out)

def header(thoughts):
    what = "Thought, Action, Observation" if thoughts else "Action and Observation"
    return INSTR_TOOLS.format(what=what) + "\nHere are some examples.\n\n" + \
        "\n\n".join(trajectory(q, s, thoughts) for q, s in EXAMPLES) + "\n\n"

print(header(True)[:1400], "…")

# %% [markdown]
# For the no-tool arms we reuse the same two questions, answered in one go (standard) or with written reasoning (CoT).
# Those exemplars' facts come from the encyclopedia, but the *test* questions' facts do not appear anywhere in the prompt.

# %%
def notool_prompt(q, cot):
    ex = []
    for qq, steps in EXAMPLES:
        ans = steps[-1][1][7:-1]
        reasoning = " ".join(th for th, _ in steps[:-1]) + " " + steps[-1][0]
        ex.append(f"Question: {qq}\nAnswer: " + (f"{reasoning} The answer is {ans}." if cot else f"The answer is {ans}."))
    return "Answer the question.\n\n" + "\n\n".join(ex) + f"\n\nQuestion: {q}\nAnswer:"

ACT = re.compile(r"(search|finish)\[(.*?)\]", re.I)

def run_agent(model, q, thoughts, max_steps=10):
    prompt = header(thoughts) + f"Question: {q}\n"
    trace, actions = [], []
    for i in range(1, max_steps + 1):
        prompt += f"Thought {i}:" if thoughts else f"Action {i}:"
        out = llm(prompt, model=model, num_ctx=8192, max_tokens=150, stop=[f"\nObservation {i}", "\nObservation", "\nQuestion:"])
        text = out["text"]
        m = ACT.search(text)
        if not m:
            trace.append(text.strip()); return {"answer": None, "steps": i, "end": "no valid action", "trace": trace, "actions": actions}
        step_text = text[: m.end()]
        prompt += " " + step_text.strip() + "\n"
        kind, arg = m.group(1).lower(), m.group(2)
        actions.append(f"{kind}[{arg}]")
        if kind == "finish":
            trace.append(step_text.strip()); return {"answer": arg, "steps": i, "end": "finished", "trace": trace, "actions": actions}
        obs = search(arg)
        prompt += f"Observation {i}: {obs}\n"
        trace.append(step_text.strip() + f"\nObservation {i}: {obs}")
    return {"answer": None, "steps": max_steps, "end": "step limit", "trace": trace, "actions": actions}

def first_sentence(text):
    """Keep only the answer itself: up to the first line break or sentence end."""
    t = text.strip().split("\n")[0]
    return re.split(r"(?<=[a-z0-9])\.(\s|$)", t, maxsplit=1)[0]

def options(q):
    """The two names a compare question offers, or None."""
    if q["type"] == "compare": return q["path"][0], q["path"][1]
    if q["type"] == "deep compare": return q["path"][0], q["path"][3]
    return None

def correct(pred, gold, q=None):
    """Gold appears in the answer; for a two-way question the *other* option must not also appear."""
    if not isinstance(pred, str): return False   # None, or NaN after a pandas round-trip
    if q is not None and options(q):
        other = [o for o in options(q) if o != gold][0].lower()
        if other in pred.lower(): return False
    p, g = re.sub(r"(?<=\d),(?=\d)", "", pred).lower().strip(" .\"'"), gold.lower()   # "1,004" == "1004"
    p = p[4:] if p.startswith("the ") else p
    return g == p or g in p.split() or (len(g) > 4 and g in p)

ex = run_agent("qwen2.5:7b", QS[0]["question"], thoughts=True)
print("Q:", QS[0]["question"], "| gold:", QS[0]["answer"], "\n")
print("\n".join(ex["trace"]), "\n\nresult:", ex["end"], ex["answer"], correct(ex["answer"], QS[0]["answer"], QS[0]))

# %% [markdown]
# ## 3. Run all four arms
#
# 80 questions, minus any that reuse an exemplar's bridge, × 4 arms × 2 models. Cached to `data/react.jsonl`.

# %%
cache = Cache("react")
ARMS = ["standard", "cot", "act", "react"]

def run(model, qi, arm):
    key = f"{model}|{arm}|{qi}"
    if (row := cache.get(key)) is None:
        q = QS[qi]
        if arm in ("standard", "cot"):
            out = llm(notool_prompt(q["question"], cot=arm == "cot"), model=model, num_ctx=8192, max_tokens=200, stop=["\nQuestion:"])
            m = re.search(r"answer is\s*(.+)", out["text"].strip(), re.I | re.S)
            res = {"answer": first_sentence(m.group(1) if m else out["text"]), "steps": 0, "end": "answered",
                   "trace": [out["text"]], "actions": []}
        else:
            res = run_agent(model, q["question"], thoughts=arm == "react")
        row = cache.put(key, {"model": model, "arm": arm, "qi": qi, "type": q["type"], "gold": q["answer"],
                              **res, "correct": correct(res["answer"], q["answer"], q)})
    return row

todo = sum(cache.get(f"{m}|{a}|{i}") is None for m in MODELS for a in ARMS for i in range(len(QS)))
print(f"{len(MODELS) * len(ARMS) * len(QS)} episodes in the design, {todo} still to run")
df = pd.DataFrame([run(m, i, a) for m in MODELS for a in ARMS for i in range(len(QS))])
# Rescore every row from the raw model text, never from a cached flag.
def rescore(row):
    q = QS[row["qi"]]
    if row["arm"] in ("standard", "cot"):
        m = re.search(r"answer is\s*(.+)", row["trace"][0].strip(), re.I | re.S)
        row["answer"] = first_sentence(m.group(1) if m else row["trace"][0])
    row["correct"] = correct(row["answer"], q["answer"], q)
    return row
df = df.apply(rescore, axis=1)
print("finished:", len(df))

# %% [markdown]
# ## 4. The result

# %%
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

acc = df.groupby(["model", "arm"])["correct"].agg(["sum", "count"]).reset_index()
acc["acc"] = acc["sum"] / acc["count"]
acc[["lo", "hi"]] = acc.apply(lambda r: pd.Series(wilson(r["sum"], r["count"])), axis=1)
print((acc.pivot(index="model", columns="arm", values="acc")[ARMS] * 100).round(1).to_string())

fig, ax = plt.subplots(figsize=(7, 3.6))
wdt = 0.2; cols = {"standard": "#9aa0a6", "cot": "#fbbc04", "act": "#1a73e8", "react": "#e8710a"}
for j, arm in enumerate(ARMS):
    a = acc[acc.arm == arm].set_index("model").reindex(MODELS)
    xs = [i + (j - 1.5) * wdt for i in range(len(MODELS))]
    ax.bar(xs, a.acc * 100, wdt, color=cols[arm], label=arm,
           yerr=[(a.acc - a.lo) * 100, (a.hi - a.acc) * 100], capsize=3)
ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS); ax.set_ylabel("exact match %")
ax.set_ylim(0, 105); ax.legend(ncol=4, fontsize=8); ax.set_title("Invented multi-hop questions: no tools vs tools")
plt.show()

print((df.pivot_table(index=["model", "type"], columns="arm", values="correct", aggfunc="mean")[ARMS] * 100).round(0).to_string())

# %% [markdown]
# Standard and CoT can only guess: the facts are invented, and the closed-book scores above confirm it.
# Anything they get right is luck or a 50/50 comparison question.
#
# ## 5. How agents fail
#
# The paper's error analysis split failures into: hallucinated answers, repeated actions (stuck in a loop), bad searches, and running out of steps.
# We count the same things from the logged actions.

# %%
def failure(row):
    if row["correct"]: return "correct"
    acts = row["actions"]
    if row["end"] == "no valid action": return "malformed action"
    if len(acts) != len(set(acts)): return "repeated an action"
    if row["end"] == "step limit": return "ran out of steps"
    return "finished with wrong answer"

ag = df[df.arm.isin(["act", "react"])].copy()
ag["outcome"] = ag.apply(failure, axis=1)
ft = ag.groupby(["model", "arm", "outcome"]).size().unstack(fill_value=0)
print(ft.to_string())
order = ["correct", "finished with wrong answer", "repeated an action", "ran out of steps", "malformed action"]
ft = ft.reindex(columns=[c for c in order if c in ft.columns])
ax = ft.plot.barh(stacked=True, figsize=(8, 3), color=["#34a853", "#d93025", "#fbbc04", "#9aa0a6", "#5f6368"][: len(ft.columns)])
ax.set_xlabel("episodes"); ax.legend(fontsize=7, loc="lower right"); plt.show()

print("\nmean actions per episode:\n", ag.groupby(["model", "arm"])["steps"].mean().round(2).to_string())

# %% [markdown]
# ## 6. One trajectory of each kind, verbatim
#
# For the larger model: an episode ReAct got right and Act got wrong, shown side by side.

# %%
big = MODELS[-1]
w = df[df.model == big].pivot(index="qi", columns="arm", values="correct")
diff = w[(w["react"] == True) & (w["act"] == False)].index
if len(diff):
    qi = diff[0]; print("Q:", QS[qi]["question"], "| gold:", QS[qi]["answer"])
    for arm in ["act", "react"]:
        row = df[(df.model == big) & (df.arm == arm) & (df.qi == qi)].iloc[0]
        print(f"\n===== {arm} =====\n" + "\n".join(row.trace) + f"\n-> {row.end}: {row.answer}")
else:
    print("no question where ReAct was right and Act was wrong for", big)

# %% [markdown]
# ## 7. What to take away
#
# Read sections 4–5 first: the conclusion is what the counts show.
#
# * Without tools, invented facts are out of reach — CoT cannot reason its way to a fact it never saw. That is the paper's "hallucination" failure, in its purest form.
# * Act vs ReAct isolates the value of the written thought: same tool, same examples, thoughts deleted.
#   Where ReAct wins, look at *which* failure it removed (loops? wrong final answer after the right pages?).
# * Every modern agent framework (LangChain agents, smolagents, OpenAI/Anthropic tool use) runs this loop.
#   Native "function calling" replaces our regex parsing, but the Thought → Action → Observation shape is the same.
#
# **Limits.** ~75 questions (about 19 per type); one tool; template-made questions are cleaner than HotpotQA. Greedy decoding.
#
# ## 8. Check your understanding
#
# 1. Why must the encyclopedia be invented for the standard/CoT arms to mean anything?
# 2. The loop stops generation at "Observation". What would go wrong if it didn't?
# 3. Act and ReAct share their examples except for the thought lines. Name one thing the thought line lets the model carry from step to step that Act must re-derive from the observations.
# 4. A "compare" question has a 50% chance of being right by guessing. How does that change how you read the standard arm's score per question type?
# 5. Look at the failure chart. Which single change to the loop (not the model) would remove the most failures?
# 6. Your company wants an agent over Jira. Map this notebook's pieces — encyclopedia, search, finish, step limit — onto that system.
