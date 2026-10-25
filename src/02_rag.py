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
# # Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
# Lewis et al., 2020 — [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
#
# ## 0. What you are looking at
#
# **The claim.**
# A language model stores facts in its weights, cannot show where a fact came from, and cannot be updated without retraining.
# RAG splits the job: a **retriever** finds passages in an index, and a **generator** writes the answer from them.
# Three consequences, each tested below:
#
# 1. **Facts the model never saw become answerable** — closed-book vs RAG.
# 2. **The retriever decides the ceiling** — lexical (BM25) vs dense (embedding) search, measured as recall.
# 3. **Knowledge is swappable** — replace the index and the answers change, with no training. (The paper's "index hot-swap".)
#
# Plus the paper's actual architecture, which is *not* "paste the top 5 chunks into the prompt":
# **RAG-Sequence** answers once per retrieved passage and *weights the answers by how relevant each passage is*.
#
# ```
#   question ──► retriever ──► top-k passages z₁ … z_k with scores p(z|x)
#                                   │
#                 ┌─────────────────┼─────────────────┐
#                 ▼                 ▼                 ▼
#        generator(x, z₁)   generator(x, z₂)  …  generator(x, z_k)
#                 └─────── p(y|x) = Σ_z p(z|x) · p(y|x,z) ───────► answer
# ```
#
# **What we run.** The paper: a DPR retriever over 21M Wikipedia passages and BART-large as generator, trained end-to-end.
# Ours: no training at all. BM25 and `bge-small-en-v1.5` as retrievers, `qwen2.5:3b` (Ollama) as generator.
#
# ### 0.1 The data: an invented gazetteer
#
# 80 invented towns, 6 facts each, one passage per fact (480 passages).
# Invented, so the closed-book model cannot know any answer.
# Every fact is asked **twice**: once in the passage's own words ("Who is the current mayor of Rinost?"),
# once **paraphrased** so that no word but the town name overlaps ("Who leads the town council of Rinost?").
# That separates matching words from matching meaning.
#
# | column | meaning | example |
# |---|---|---|
# | `doc_id` | passage id | `Rinost/mayor` |
# | `town` | the town the passage is about | `Rinost` |
# | `attr` | which fact | `mayor`, `population`, `founded`, `river`, `twin`, `dish` |
# | `text` | the passage | "Rinost's current mayor is Kadren Silor, elected after a close race." |
# | `wording` | `lexical` (passage's words) or `paraphrase` (no shared word but the name) | |
# | `question` | the question | "Who leads the town council of Rinost?" |
# | `answer` | gold answer | `Kadren Silor` |

# %%
import random, re, sys, math, collections
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd().parent)) if Path.cwd().name == "notebooks" else None
from paperkit import llm, Cache, models

GEN = "qwen2.5:3b"
assert GEN in models(), f"ollama pull {GEN}"

SYL = ["vel","mor","ka","dren","sil","tho","ra","bek","lun","ost","fa","rin","gal","ve","nor","tak","shu","pel","dar","ix"]
def gazetteer(seed):
    r = random.Random(seed)
    w = lambda k=2: "".join(r.choice(SYL) for _ in range(k)).title()
    towns = []
    names = set()
    while len(towns) < 80:
        t = w(r.choice([2, 3]))
        if t in names: continue
        names.add(t)
        towns.append({"town": t, "mayor": f"{w()} {w()}", "population": str(r.randint(2000, 90000)),
                      "founded": str(r.randint(900, 1880)), "river": w(), "twin": w(3), "dish": f"{w()} stew"})
    return towns

DOC_T = {
    "mayor": "{t}'s current mayor is {v}, elected after a close race.",
    "population": "At the last census, {t} had {v} inhabitants.",
    "founded": "{t} was established in the year {v} by salt merchants.",
    "river": "The town of {t} sits on the banks of the {v} river.",
    "twin": "{t} has been twinned with the town of {v} since 1965.",
    "dish": "Visitors to {t} are told to try {v}, the local speciality.",
}
Q_LEX = {   # reuses the passage's own words
    "mayor": "Who is the current mayor of {t}?",
    "population": "How many inhabitants did {t} have at the last census?",
    "founded": "In what year was {t} established?",
    "river": "On the banks of which river does {t} sit?",
    "twin": "Which town is {t} twinned with?",
    "dish": "What is the local speciality of {t}?",
}
Q_T = {     # paraphrased: shares no word with the passage except the town name
    "mayor": "Who leads the town council of {t}?",
    "population": "How many people live in {t}?",
    "founded": "When did {t} come into existence?",
    "river": "Which waterway flows through {t}?",
    "twin": "What is the partner town of {t}?",
    "dish": "What food is {t} famous for?",
}
ATTRS = list(DOC_T)

def corpus(towns):
    return [{"doc_id": f"{x['town']}/{a}", "town": x["town"], "attr": a, "text": DOC_T[a].format(t=x["town"], v=x[a])}
            for x in towns for a in ATTRS]

TOWNS = gazetteer(1)
DOCS = corpus(TOWNS)
g = random.Random(2)
QS = []
for x in g.sample(TOWNS, 15):
    for a in ATTRS:
        for wording, T in [("lexical", Q_LEX), ("paraphrase", Q_T)]:
            QS.append({"doc_id": f"{x['town']}/{a}", "town": x["town"], "attr": a, "wording": wording,
                       "question": T[a].format(t=x["town"]), "answer": x[a]})
print(len(DOCS), "passages,", len(QS), "questions")
pd.set_option("display.max_colwidth", 90)
pd.DataFrame(DOCS[:6])

# %%
pd.DataFrame(QS[:6])[["doc_id", "wording", "question", "answer"]]

# %% [markdown]
# ## 1. Two retrievers
#
# * **BM25** — classic lexical search: scores passages by shared words, weighted by rarity. No model.
# * **Dense** — embed question and passages with `bge-small-en-v1.5` (33M parameters), rank by cosine similarity.
#   This is the paper's DPR idea with an off-the-shelf encoder.
#
# **Recall@k** = the share of questions whose gold passage is in the top k.
# If the gold passage is not retrieved, no generator can answer — recall is the ceiling.

# %%
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

tokenize = lambda s: re.findall(r"[a-z0-9]+", s.lower())
class BM25:
    def __init__(self, docs):
        self.docs = docs; self.bm = BM25Okapi([tokenize(d["text"]) for d in docs])
    def search(self, q, k):
        s = self.bm.get_scores(tokenize(q)); idx = np.argsort(-s)[:k]
        return [(self.docs[i], float(s[i])) for i in idx]

ENC = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
QPFX = "Represent this sentence for searching relevant passages: "
class Dense:
    def __init__(self, docs):
        self.docs = docs; self.E = ENC.encode([d["text"] for d in docs], normalize_embeddings=True, batch_size=64)
    def search(self, q, k):
        s = self.E @ ENC.encode([QPFX + q], normalize_embeddings=True)[0]; idx = np.argsort(-s)[:k]
        return [(self.docs[i], float(s[i])) for i in idx]

bm25, dense = BM25(DOCS), Dense(DOCS)
KS = [1, 3, 5, 10]
rec = []
for name, ret in [("BM25", bm25), ("dense", dense)]:
    for q in QS:
        ids = [d["doc_id"] for d, _ in ret.search(q["question"], max(KS))]
        rec.append({"retriever": name, "attr": q["attr"], "wording": q["wording"], "top1_attr": ret.search(q["question"], 1)[0][0]["attr"],
                    **{f"R@{k}": q["doc_id"] in ids[:k] for k in KS}})
rec = pd.DataFrame(rec)
print((rec.groupby(["retriever", "wording"])[[f"R@{k}" for k in KS]].mean() * 100).round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for (name, wd), gdf in rec.groupby(["retriever", "wording"]):
    axes[0].plot(KS, [gdf[f"R@{k}"].mean() * 100 for k in KS], marker="o", ls="-" if wd == "lexical" else "--", label=f"{name}, {wd}")
axes[0].set_xlabel("k passages retrieved"); axes[0].set_ylabel("recall@k %"); axes[0].set_ylim(0, 105); axes[0].legend()
axes[0].set_title("Is the gold passage in the top k?")
(rec[rec.wording == "paraphrase"].groupby(["attr", "retriever"])["R@1"].mean().unstack() * 100).plot.bar(ax=axes[1], rot=0)
axes[1].set_ylabel("recall@1 %"); axes[1].set_title("Paraphrased questions: top-1 hit rate by fact"); axes[1].set_ylim(0, 105)
plt.tight_layout(); plt.show()

# %% [markdown]
# Both retrievers find the right *town* easily — the town name is a rare word.
# The hard part is picking the right *fact* among that town's six passages.
#
# For a paraphrased question BM25 has only the town name to go on, and all six passages contain it.
# What decides its ranking then? Which fact does it put first:

# %%
seen = set()
for q in QS:
    if q["wording"] != "paraphrase" or q["attr"] in seen: continue
    seen.add(q["attr"]); d = bm25.search(q["question"], 1)[0][0]
    shared = (set(tokenize(q["question"])) & set(tokenize(d["text"]))) - set(tokenize(q["town"]))
    print(f'asked {q["attr"]:10s} -> BM25 top-1 is the {d["attr"]:10s} passage; words shared besides the name: {sorted(shared)}')
print("\npassage length in words:", {a: len(DOC_T[a].split()) for a in ATTRS})

# %% [markdown]
# With the name matching every passage of the town, BM25 is decided by **filler words** ("of", "the", "town", "in", "is").
# When not even a filler word overlaps, its length normalisation picks the **shortest** passage.
# Neither has anything to do with what was asked.
# The dense retriever has no such blind spot: "waterway" and "river" are close in embedding space.
#
# ## 2. Generate: closed-book vs RAG
#
# Same generator, same question; only the passages in the prompt change.
#
# | arm | passages in the prompt |
# |---|---|
# | closed-book | none |
# | BM25 top-3 | BM25's top 3 |
# | dense top-3 | the dense retriever's top 3 |
# | oracle | only the gold passage — the generator's ceiling |

# %%
cache = Cache("rag")
def answer(q, passages, tag):
    key = f"{tag}|{q['doc_id']}|{q['wording']}"   # a fact is asked in two wordings: both must be in the key
    if (row := cache.get(key)) is None:
        if passages:
            ctx = "\n".join(f"[{i+1}] {p['text']}" for i, p in enumerate(passages))
            prompt = (f"Answer the question using only the passages below. Reply with the answer only, a few words.\n\n"
                      f"{ctx}\n\nQuestion: {q['question']}\nAnswer:")
        else:
            prompt = f"Reply with the answer only, a few words.\n\nQuestion: {q['question']}\nAnswer:"
        out = llm(prompt, model=GEN, max_tokens=30)
        row = cache.put(key, {"tag": tag, "doc_id": q["doc_id"], "output": out["text"]})
    return row["output"]

def hit(output, gold):
    """Gold string appears in the output; thousands separators removed first ("51,119" == "51119")."""
    return gold.lower() in re.sub(r"(?<=\d),(?=\d)", "", output).lower()

ARMS = {
    "closed-book": lambda q: [],
    "BM25 top-3": lambda q: [d for d, _ in bm25.search(q["question"], 3)],
    "dense top-3": lambda q: [d for d, _ in dense.search(q["question"], 3)],
    "oracle": lambda q: [next(d for d in DOCS if d["doc_id"] == q["doc_id"])],
}
res = pd.DataFrame([{"arm": a, "attr": q["attr"], "correct": hit(answer(q, f(q), a), q["answer"])}
                    for a, f in ARMS.items() for q in QS])
acc = res.groupby("arm")["correct"].mean().reindex(ARMS) * 100
print(acc.round(1).to_string())
ax = acc.plot.bar(figsize=(6, 3.2), rot=0, color=["#9aa0a6", "#1a73e8", "#e8710a", "#34a853"])
ax.set_ylabel("answer accuracy %"); ax.set_ylim(0, 105); ax.set_title(f"{GEN}, {len(QS)} questions about invented towns"); plt.show()

# %% [markdown]
# **Read the gap between "dense top-3" and "oracle".**
# It splits into two parts: questions where the gold passage was not retrieved (a retriever problem)
# and questions where it was retrieved but the generator still got it wrong (a generator problem).

# %%
def split_errors(arm, ret):
    rows = []
    for q in QS:
        got = [d["doc_id"] for d, _ in ret.search(q["question"], 3)]
        ok = hit(answer(q, ARMS[arm](q), arm), q["answer"])
        rows.append("correct" if ok else ("gold not retrieved" if q["doc_id"] not in got else "retrieved, generator wrong"))
    return collections.Counter(rows)
for arm, ret in [("BM25 top-3", bm25), ("dense top-3", dense)]:
    print(arm, dict(split_errors(arm, ret)))

# %% [markdown]
# ## 3. How many passages? (k = 1, 3, 10)
#
# More passages raise recall, but every extra passage is a distractor for the generator.
# (See the Lost-in-the-Middle notebook for what distractors do.)

# %%
ks = [1, 3, 10]
kres = []
for k in ks:
    for q in QS:
        out = answer(q, [d for d, _ in dense.search(q["question"], k)], f"dense top-{k}")
        kres.append({"k": k, "correct": hit(out, q["answer"])})
kres = pd.DataFrame(kres).groupby("k")["correct"].mean() * 100
recall = [rec[rec.retriever == "dense"][f"R@{k}"].mean() * 100 if f"R@{k}" in rec else np.nan for k in ks]
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(ks, kres.values, marker="o", label="answer accuracy"); ax.plot([1, 3, 10], [rec[rec.retriever == "dense"]["R@1"].mean() * 100,
        rec[rec.retriever == "dense"]["R@3"].mean() * 100, rec[rec.retriever == "dense"]["R@10"].mean() * 100], marker="s", ls="--", label="recall@k (ceiling)")
ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.set_xlabel("passages in the prompt"); ax.set_ylim(0, 105); ax.legend()
ax.set_title("dense retriever: more passages, more recall — and more noise"); plt.show()
print(kres.round(1).to_string())

# %% [markdown]
# ## 4. RAG-Sequence: weight answers by passage relevance
#
# The paper does not concatenate passages. It runs the generator **once per passage** and combines:
#
# $$p(y \mid x) \;=\; \sum_{z \in \text{top-}k} \underbrace{p(z \mid x)}_{\text{retriever}} \; \underbrace{p(y \mid x, z)}_{\text{generator}}$$
#
# We approximate p(y | x, z) by the generator's greedy answer given that one passage (the paper's "fast decoding"),
# and p(z | x) by a softmax over the retriever's similarity scores (temperature 0.05).
# Then the answer with the most total weight wins. An irrelevant passage tends to produce "unknown" or a wrong value with little weight.

# %%
def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

def rag_sequence(q, k=5, tau=0.05):
    hits = dense.search(q["question"], k)
    w = np.exp(np.array([s for _, s in hits]) / tau); w /= w.sum()
    votes = collections.defaultdict(float)
    for (d, _), wi in zip(hits, w):
        out = answer(q, [d], f"single:{d['doc_id']}")
        votes[norm(out)] += wi
    return max(votes, key=votes.get), votes

seq = []
for q in QS:
    best, _ = rag_sequence(q)
    seq.append(hit(best, norm(q["answer"])))
top1 = res[res.arm == "dense top-3"]  # for reference
print(f"RAG-Sequence (k=5, weighted vote): {np.mean(seq):.1%}")
print(f"concatenate dense top-1:          {kres.loc[1]:.1f}%")
print(f"concatenate dense top-3:          {acc['dense top-3']:.1f}%")

q = next(q for q in QS if q["attr"] == "river")
best, votes = rag_sequence(q)
print(f"\nexample — {q['question']}  gold: {q['answer']}")
for a, v in sorted(votes.items(), key=lambda kv: -kv[1]):
    print(f"   weight {v:.2f}  answer {a!r}")

# %% [markdown]
# ## 5. Hot-swap the index
#
# The paper built one index from 2016 Wikipedia and one from 2018, and asked "who is the president of X?".
# Swap the index and the answers changed to the new leaders — no retraining.
#
# We do the same: an election happens in every town (new mayor) and a new census is taken (new population).
# The generator and retriever are untouched; only the passages change.

# %%
TOWNS_V2 = [dict(x) for x in TOWNS]
r2 = random.Random(99)
for x in TOWNS_V2:
    x["mayor"] = f"{''.join(r2.choice(SYL) for _ in range(2)).title()} {''.join(r2.choice(SYL) for _ in range(2)).title()}"
    x["population"] = str(int(x["population"]) + r2.randint(500, 9000))
dense_v2 = Dense(corpus(TOWNS_V2))
v1 = {x["town"]: x for x in TOWNS}; v2 = {x["town"]: x for x in TOWNS_V2}

swap = []
for q in [q for q in QS if q["attr"] in ("mayor", "population")]:
    for tag, ret in [("index v1", dense), ("index v2", dense_v2)]:
        out = answer(q, [d for d, _ in ret.search(q["question"], 3)], f"swap {tag}")
        swap.append({"index": tag, "answers with v1 fact": hit(out, v1[q["town"]][q["attr"]]),
                     "answers with v2 fact": hit(out, v2[q["town"]][q["attr"]])})
sw = pd.DataFrame(swap).groupby("index").mean() * 100
print(sw.round(1).to_string())
ax = sw.plot.bar(figsize=(6, 3.2), rot=0, color=["#9aa0a6", "#e8710a"]); ax.set_ylabel("% of mayor/population questions")
ax.set_title("Same model, new index"); ax.set_ylim(0, 105); plt.show()

# %% [markdown]
# ## 6. What to take away
#
# Read the numbers above first.
#
# * The retriever sets the ceiling: if recall@k is low, no prompt or bigger generator recovers it.
#   Measure recall on your own questions before tuning anything else.
# * Paraphrase is where lexical search breaks. The per-fact chart shows which wordings BM25 cannot bridge.
# * Knowledge lives in the index: updating a fact is a document edit, auditable and instant.
# * RAG-Sequence costs k generator calls per question. Whether it beats concatenation depends on whether irrelevant passages produce scattered answers or confident wrong ones — measured in section 4.
#
# **Limits.** 180 questions (15 towns × 6 facts × 2 wordings); templated sentences; one generator; no end-to-end training (the paper fine-tunes the query encoder and BART jointly).
#
# ## 7. Check your understanding
#
# 1. Why is closed-book accuracy near zero here, and why is that the point of using invented towns?
# 2. Both retrievers almost always find the right *town*. Why does BM25 pick the *shortest* passage of that town for a paraphrased question?
# 3. Section 2 splits errors into "gold not retrieved" and "retrieved, generator wrong". Which one would a better embedding model fix, and which one a better LLM?
# 4. In section 3, recall rises with k. Explain why answer accuracy need not rise with it.
# 5. RAG-Sequence uses temperature τ = 0.05 for p(z|x). What happens to the vote as τ → 0, and as τ → ∞?
# 6. Your company's policy documents change monthly. Using section 5, explain to a manager why RAG is cheaper to keep current than fine-tuning.
