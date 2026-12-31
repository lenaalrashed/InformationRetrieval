"""Bloom: Phase 1 search + Phase 2 learning-to-rank GUI.

Built from src/search_code.ipynb so that it runs without a notebook.
"""
import os, sys, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import re, json, html
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
from tqdm.auto import tqdm

DATA = Path("Data")                      # the folder from our GitHub repo
CORPUS_JSON = DATA / "corpus.json"       # metadata of all papers (made by collect_corpus.ipynb)
TEXT_DIR = DATA / "texts"                # full text of each paper, one .txt per paper

raw = json.load(open("Data/corpus.json", encoding="utf-8"))

corpus = []
for p in raw:
    text_path = TEXT_DIR / Path(p["text_file"]).name
    text = text_path.read_text(encoding="utf-8", errors="ignore") if text_path.exists() else ""
    corpus.append({
        "arxiv_id": p["arxiv_id"],
        "title": p["title"],
        "abstract": p["abstract"],
        "published": p.get("published", ""),
        "primary_category": p.get("primary_category", ""),
        "subtopic": p["subtopic"],
        "pages": p["pages"],
        "length_tier": str(p["length_category"]).lower(),
        "arxiv_url": p["url"],
        "text": " ".join(text.split()),
    })

df = pd.DataFrame(corpus)
N = len(corpus)

missing = (df.text.str.len() == 0).sum()
print(f"{N} papers loaded, {missing} with missing text files")
print("OK  >= 400 papers" if N >= 400 else "NOT OK  fewer than 400 papers")
print("OK  >= 4 sub-topics" if df.subtopic.nunique() >= 4 else "NOT OK  fewer than 4 sub-topics")
print("OK  all 3 length tiers" if {"short", "medium", "long"} <= set(df.length_tier) else "NOT OK  a length tier is missing")
pd.crosstab(df.subtopic, df.length_tier, margins=True)

from rank_bm25 import BM25Okapi
from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()

def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stemmer.stem(w) for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 1]

bm25 = BM25Okapi([tokenize(d["title"] + " " + d["abstract"] + " " + d["text"]) for d in tqdm(corpus)])

dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
doc_emb = dense_model.encode([d["title"] + ". " + d["abstract"] for d in corpus],
                             normalize_embeddings=True, show_progress_bar=True)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("indexes ready")

ABBREVIATIONS = {
    # general NLP / LLMs
    "nlp": "natural language processing",
    "nlu": "natural language understanding",
    "nlg": "natural language generation",
    "llm": "large language model", "llms": "large language models",
    "lm": "language model", "lms": "language models",
    "plm": "pretrained language model", "plms": "pretrained language models",
    "slm": "small language model",
    "mllm": "multimodal large language model",
    "vlm": "vision language model",
    "mlm": "masked language model",
    "bert": "bidirectional encoder representations from transformers",
    "gpt": "generative pretrained transformer",
    "rag": "retrieval augmented generation",
    "cot": "chain of thought",
    "icl": "in context learning",
    "sft": "supervised fine tuning",
    "rlhf": "reinforcement learning from human feedback",
    "rl": "reinforcement learning",
    "dpo": "direct preference optimization",
    "peft": "parameter efficient fine tuning",
    "lora": "low rank adaptation",
    "moe": "mixture of experts",
    "ood": "out of distribution",
    "oov": "out of vocabulary",
    "ie": "information extraction",
    "ir": "information retrieval",
    "kg": "knowledge graph",
    "ner": "named entity recognition",
    "nli": "natural language inference",
    "wsd": "word sense disambiguation",
    "srl": "semantic role labeling",
    "amr": "abstract meaning representation",
    "sts": "semantic textual similarity",
    "asr": "automatic speech recognition",
    "tts": "text to speech",

    # machine translation
    "mt": "machine translation",
    "nmt": "neural machine translation",
    "smt": "statistical machine translation",
    "qe": "quality estimation",
    "lrl": "low resource language",
    "clir": "cross lingual information retrieval",

    # question answering
    "qa": "question answering",
    "odqa": "open domain question answering",
    "kbqa": "knowledge base question answering",
    "cqa": "community question answering",
    "vqa": "visual question answering",
    "mcqa": "multiple choice question answering",
    "mrc": "machine reading comprehension",

    # summarization
    "mds": "multi document summarization",
    "ats": "automatic text summarization",

    # dialogue systems
    "dst": "dialogue state tracking",
    "tod": "task oriented dialogue",
    "crs": "conversational recommender system",
}

from symspellpy import SymSpell, Verbosity

spell = SymSpell(max_dictionary_edit_distance=2)
word_counts = Counter(w for d in corpus for w in re.findall(r"[a-z]+", (d["title"] + " " + d["abstract"] + " " + d["text"]).lower()))
for w, c in word_counts.items():
    if c >= 3 and len(w) >= 3:
        spell.create_dictionary_entry(w, c)

def process_query(query, use_spell=True, use_abbr=True):
    q = query.lower()
    corrections, expansions = {}, {}
    if use_spell:
        def fix(m):
            w = m.group(0)
            if len(w) < 3 or w in ABBREVIATIONS or w in spell.words:
                return w
            s = spell.lookup(w, Verbosity.CLOSEST, max_edit_distance=2)
            if s and s[0].term != w:
                corrections[w] = s[0].term
                return s[0].term
            return w
        q = re.sub(r"[a-z]+", fix, q)
    phrases = re.findall(r'"([^"]+)"', q)
    plain = q.replace('"', " ")
    if use_abbr:
        for w in re.findall(r"[a-z0-9]+", plain):
            if w in ABBREVIATIONS:
                expansions[w] = ABBREVIATIONS[w]
    full = plain + " " + " ".join(expansions.values())
    return {"text": " ".join(full.split()), "tokens": tokenize(full), "phrases": phrases,
            "corrections": corrections, "expansions": expansions}

def phrase_ok(doc, phrases):

    text = (
        doc["title"] + " " +
        doc["abstract"] + " " +
        doc["text"]
    ).lower()

    return all(phrase.lower() in text for phrase in phrases)


from collections import Counter


def search(
    query,
    method="RRF fusion",
    use_spell=True,
    use_abbr=True,
    k=10,
    candidate_k=100
):

    # STEP 1: Process query
    q = process_query(query, use_spell, use_abbr)

    # STEP 2: Identify eligible papers
    if q["phrases"]:
        allowed = [
            i for i, doc in enumerate(corpus)
            if phrase_ok(doc, q["phrases"])
        ]
    else:
        allowed = list(range(len(corpus)))

    if not allowed:
        return [], q

    # STEP 3: Calculate retrieval scores
    bm25_scores = bm25.get_scores(q["tokens"])

    query_embedding = dense_model.encode(
        q["text"],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    dense_scores = doc_emb @ query_embedding

    # STEP 4: Rank eligible documents
    bm25_rank = sorted(
        allowed,
        key=lambda i: bm25_scores[i],
        reverse=True
    )

    dense_rank = sorted(
        allowed,
        key=lambda i: dense_scores[i],
        reverse=True
    )

    # STEP 5: Select retrieval method
    if method == "BM25":

        results = [
            (i, float(bm25_scores[i]))
            for i in bm25_rank[:k]
        ]

    elif method == "Dense":

        results = [
            (i, float(dense_scores[i]))
            for i in dense_rank[:k]
        ]

    elif method in ("RRF fusion", "RRF + rerank"):

        # Combine the two rankings using RRF
        rrf_scores = Counter()

        for ranking in (bm25_rank[:candidate_k],
                        dense_rank[:candidate_k]):

            for rank, doc_id in enumerate(ranking, start=1):

                rrf_scores[doc_id] += 1 / (60 + rank)

        # Keep the strongest candidates
        pool = rrf_scores.most_common(
            candidate_k if method == "RRF + rerank" else k
        )

        if method == "RRF fusion":

            results = [
                (doc_id, float(score))
                for doc_id, score in pool
            ]

        else:

            # CrossEncoder reranking
            candidate_ids = [doc_id for doc_id, score in pool]

            pairs = [
                (
                    q["text"],
                    corpus[i]["title"] + ". " +
                    corpus[i]["abstract"]
                )
                for i in candidate_ids
            ]

            ce_scores = reranker.predict(
                pairs,
                show_progress_bar=False
            )

            results = sorted(
                [
                    (doc_id, float(score))
                    for doc_id, score in zip(candidate_ids, ce_scores)
                ],
                key=lambda x: x[1],
                reverse=True
            )[:k]

    else:
        raise ValueError(
            "Invalid method. Choose BM25, Dense, RRF fusion, or RRF + rerank."
        )

    return results, q

import sys
sys.path.insert(0, "src")
from phase2_ranker import FEATURE_NAMES, feature_vector

doc_tokens = [(tokenize(d["title"]), tokenize(d["abstract"]), tokenize(d["text"])) for d in tqdm(corpus)]

def candidate_features(query, candidate_k=100):
    """Return (paper indices in Phase 1 RRF order, feature matrix) for one query."""
    results, q = search(query, method="RRF fusion", k=candidate_k, candidate_k=candidate_k)
    bm25_scores = bm25.get_scores(q["tokens"])
    dense_scores = doc_emb @ dense_model.encode(q["text"], normalize_embeddings=True, convert_to_numpy=True)
    ids = [i for i, _ in results]
    X = [feature_vector(q["tokens"], *doc_tokens[i], bm25_scores[i], bm25_scores.max(),
                        dense_scores[i], rrf, corpus[i]["pages"]) for i, rrf in results]
    return ids, np.array(X).reshape(len(ids), len(FEATURE_NAMES))

custom_css = """

/* Main background */
.gradio-container {
    background: #FFF8F7 !important;
    font-family: 'Inter', sans-serif !important;
}

/* Main content */
.main {
    max-width: 1050px !important;
}

/* Header */
.header-box {
    background: linear-gradient(135deg, #F7DCE4, #FBECE9);
    padding: 35px 30px;
    border-radius: 22px;
    text-align: center;
    margin-bottom: 22px;
    border: 1px solid #EBC8D2;
}

.header-box h1 {
    color: #75475D;
    font-size: 30px;
    margin-bottom: 8px;
}

.header-box p {
    color: #967184;
    font-size: 14px;
}

/* Search area */
.search-box {
    background: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #F0DCE3;
    box-shadow: 0 4px 15px rgba(150, 90, 115, 0.06);
}

/* Search button */
button.primary {
    background: #C77D99 !important;
    border: none !important;
    color: white !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
}

button.primary:hover {
    background: #A95F7D !important;
}

/* Query information */
.query-info {
    background: #FCEEF2;
    border-left: 4px solid #C77D99;
    padding: 17px 20px;
    border-radius: 12px;
    margin: 20px 0;
}

.section-label {
    color: #AE7189;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.query-text {
    color: #68475E;
    font-size: 17px;
    font-weight: 600;
}

.query-tag {
    display: inline-block;
    background: white;
    color: #91677C;
    border: 1px solid #EBD2DC;
    padding: 6px 10px;
    border-radius: 20px;
    font-size: 11px;
    margin: 10px 5px 0 0;
}

/* Results header */
.results-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 25px 0 15px;
}

.results-header h3 {
    color: #75475D;
    margin: 0;
}

.result-count {
    background: #F2DCE5;
    color: #89556F;
    border-radius: 20px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 700;
}

/* Paper cards */
.paper-card {
    background: white;
    border: 1px solid #F0DDE4;
    border-radius: 16px;
    padding: 20px;
    margin: 13px 0;
    box-shadow: 0 3px 12px rgba(130, 80, 100, 0.05);
    transition: 0.2s ease;
}

.paper-card:hover {
    border-color: #D99CB2;
    box-shadow: 0 6px 18px rgba(150, 90, 115, 0.12);
}

/* Rank and score */
.paper-top {
    display: flex;
    justify-content: space-between;
    margin-bottom: 12px;
}

.rank {
    color: #B46F8A;
    background: #FCEAF0;
    padding: 4px 11px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 800;
}

.score {
    color: #99768A;
    font-size: 12px;
}

/* Paper title */
.paper-title {
    display: block;
    color: #68475E !important;
    font-size: 17px;
    font-weight: 700;
    line-height: 1.5;
    text-decoration: none !important;
    margin-bottom: 12px;
}

.paper-title:hover {
    color: #C77D99 !important;
}

/* Metadata */
.paper-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    margin-bottom: 15px;
    color: #987D8B;
    font-size: 11px;
}

.tier {
    background: #F8EEF2;
    padding: 2px 9px;
    border-radius: 10px;
}

/* Abstract */
.abstract {
    color: #776873;
    font-size: 13px;
    line-height: 1.8;
    padding: 12px;
    background: #FFFAFA;
    border-radius: 10px;
}

/* Highlighted keywords */
.highlight {
    background: #F7D5E1;
    color: #783E5B;
    font-weight: 700;
    padding: 1px 3px;
    border-radius: 4px;
}

/* Read paper link */
.read-link {
    display: inline-block;
    color: #BC7793 !important;
    font-size: 12px;
    font-weight: 700;
    text-decoration: none !important;
    margin-top: 13px;
}

/* Empty state */
.empty-state {
    background: white;
    border: 1px dashed #DDAFC0;
    border-radius: 18px;
    text-align: center;
    padding: 45px 20px;
    margin-top: 20px;
}

.empty-icon {
    font-size: 35px;
}

.empty-state h3 {
    color: #75475D;
}

.empty-state p {
    color: #A08795;
    font-size: 13px;
}

"""

import gradio as gr
import re
import html


def snippet(doc, q, size=250):

    text = doc["abstract"]
    stems = set(q["tokens"])
    words = text.split()

    start = next(
        (
            j for j, word in enumerate(words)
            if any(token in stems for token in tokenize(word))
        ),
        0
    )

    selected = words[max(0, start - 5):]
    result = " ".join(selected)[:size]

    return ("... " if start > 5 else "") + result + "..."


def highlight(text, q):

    stems = set(q["tokens"])

    def replace(match):

        word = match.group(0)
        word_tokens = tokenize(word)

        if word_tokens and word_tokens[0] in stems:
            return (
                '<span class="highlight">'
                + html.escape(word)
                + '</span>'
            )

        return html.escape(word)

    return re.sub(
        r"[A-Za-z0-9]+",
        replace,
        str(text)
    )

from prepare_judgments import load_qrels
from sklearn.ensemble import GradientBoostingRegressor

QRELS = "evaluation/qrels_to_annotate.csv"
qrels = load_qrels(QRELS)
queries = json.load(open("evaluation/queries.json", encoding="utf-8"))

# queries about the same need stay together, so the model is never tested on a topic it trained on
SAME_NEED = {"N01": "K01", "X01": "K01", "X02": "K02", "X04": "K04", "X05": "K05",
             "N03": "K03", "X03": "K03"}
group = {x["query_id"]: SAME_NEED.get(x["query_id"], x["query_id"]) for x in queries}

data = {x["query_id"]: candidate_features(x["query"]) for x in tqdm(queries)}

def metrics(ranked, rel):
    n_rel = sum(g >= 1 for g in rel.values())
    hits = [rel.get(d, 0) >= 1 for d in ranked]
    ap = sum(sum(hits[:i+1]) / (i+1) for i, h in enumerate(hits) if h) / max(1, n_rel)
    dcg = lambda grades: sum((2**g - 1) / np.log2(i + 2) for i, g in enumerate(grades))
    ideal = dcg(sorted(rel.values(), reverse=True)[:10])
    return {"P@10": sum(hits[:10]) / 10,
            "Recall@10": sum(hits[:10]) / max(1, n_rel),
            "Recall@50": sum(hits[:50]) / max(1, n_rel),
            "AP": ap,
            "nDCG@10": dcg([rel.get(d, 0) for d in ranked[:10]]) / ideal if ideal else 0.0,
            "judged@10": sum(d in rel for d in ranked[:10]) / 10}

rows, learned_rankings = [], {}
for g in sorted(set(group.values())):
    X_train, y_train = [], []
    for qid, (ids, X) in data.items():
        if group[qid] == g:
            continue
        for i, x in zip(ids, X):
            d = corpus[i]["arxiv_id"]
            if d in qrels[qid]:                      # train on judged pairs only
                X_train.append(x)
                y_train.append(qrels[qid][d])
    model = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                      random_state=42).fit(X_train, y_train)
    for qid, (ids, X) in data.items():
        if group[qid] != g:
            continue
        fusion = [corpus[i]["arxiv_id"] for i in ids]
        learned = [fusion[j] for j in np.argsort(-model.predict(X), kind="stable")]
        learned_rankings[qid] = learned
        for name, ranked in [("Fusion", fusion), ("Learned", learned)]:
            rows.append({"query_id": qid, "ranker": name, **metrics(ranked, qrels[qid])})

results = pd.DataFrame(rows).sort_values(["query_id", "ranker"])
results.to_csv("reports/results_per_query.csv", index=False)
print(results.groupby("ranker").mean(numeric_only=True).round(3).to_string())

import re, html
import numpy as np, pandas as pd, gradio as gr
from sklearn.ensemble import GradientBoostingRegressor

# ---------- 1. reject queries that are not real questions ----------
MIN_SIMILARITY = 0.25          # check it with the calibration table printed below
VOCAB = {w for w, c in word_counts.items() if c >= 3}

def validate_query(query):
    """Return (ok, reason)."""
    text = query.strip().lower()
    if not text:
        return False, "empty query"
    words = [w for w in re.findall(r"[a-z]+", text) if len(w) > 1 and w not in ENGLISH_STOP_WORDS]
    if not words:
        return False, "no searchable English words"

    def real(w):
        if w in VOCAB or w in ABBREVIATIONS:
            return True
        # a long word close to a corpus word is treated as a typo
        return len(w) >= 5 and bool(spell.lookup(w, Verbosity.CLOSEST, max_edit_distance=2))

    if sum(real(w) for w in words) / len(words) < 0.5:
        return False, "mostly unknown words"
    emb = dense_model.encode(process_query(query)["text"], normalize_embeddings=True, convert_to_numpy=True)
    if float((doc_emb @ emb).max()) < MIN_SIMILARITY:
        return False, "nothing in the collection is close enough"
    return True, ""

if "phase1_search" not in globals():      # do not wrap twice when the cell is re-run
    phase1_search = search

def search(query, method="RRF fusion", use_spell=True, use_abbr=True, k=10, candidate_k=100):
    if not validate_query(query)[0]:
        return [], process_query(query, use_spell, use_abbr)
    return phase1_search(query, method, use_spell, use_abbr, k, candidate_k)

# ---------- 2. learned ranker for the GUI (trained on all judged pairs) ----------
X_all, y_all = [], []
for qid, (ids, X) in data.items():
    for i, x in zip(ids, X):
        d = corpus[i]["arxiv_id"]
        if d in qrels[qid]:
            X_all.append(x); y_all.append(qrels[qid][d])
ltr = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                random_state=42).fit(X_all, y_all)

# ---------- 3. bonus: diversity-aware re-ranking (MMR) ----------
def diversify(results, k=10, lam=0.7):
    if not results:
        return []
    scores = np.array([s for _, s in results], dtype=float)
    rel = (scores - scores.min()) / (np.ptp(scores) or 1)
    chosen, rest = [], list(range(len(results)))
    while rest and len(chosen) < k:
        def mmr(j):
            sim = max((float(doc_emb[results[j][0]] @ doc_emb[results[c][0]]) for c in chosen), default=0.0)
            return lam * rel[j] - (1 - lam) * sim
        best = max(rest, key=mmr)
        chosen.append(best); rest.remove(best)
    return [results[j] for j in chosen]

def explain(x, mean_x):
    """How much each feature moves this paper's score compared with an average candidate."""
    base = ltr.predict([x])[0]
    effects = []
    for f, name in enumerate(FEATURE_NAMES):
        changed = x.copy(); changed[f] = mean_x[f]
        effects.append((name, x[f], base - ltr.predict([changed])[0]))
    return sorted(effects, key=lambda e: -abs(e[2]))[:4]

def rank(query, ranker, diverse, k=10):
    ok, reason = validate_query(query)
    if not ok:
        return [], {}, reason
    ids, X = candidate_features(query)
    if not ids:
        return [], {}, "no paper contains the quoted phrase"
    if ranker == "Learned ranking":
        results = sorted(zip(ids, ltr.predict(X)), key=lambda r: -r[1])
    else:
        results, _ = phase1_search(query, method="RRF fusion", k=len(ids))
    results = diversify(results[:50], k) if diverse else results[:k]
    return results, {i: x for i, x in zip(ids, X)}, ""

def show(query, ranker, diverse):
    results, feats, reason = rank(query, ranker, diverse)
    if not results:
        return f'<div class="empty-state"><h3>No papers found</h3><p>{html.escape(reason)}</p></div>'
    q = process_query(query)
    mean_x = np.mean(list(feats.values()), axis=0)
    out = f'<div class="query-info"><div class="query-text">{html.escape(q["text"])}</div></div>'
    for n, (i, score) in enumerate(results, 1):
        d = corpus[i]
        why = ""
        if ranker == "Learned ranking":
            rows = "".join(f"<li>{name}: value {value:.3f}, effect {effect:+.3f}</li>"
                           for name, value, effect in explain(feats[i], mean_x))
            why = f"<details><summary>Why this rank? (features)</summary><ul>{rows}</ul></details>"
        out += f'''<div class="paper-card">
          <div class="paper-top"><span class="rank">#{n}</span><span class="score">Score: {float(score):.4f}</span></div>
          <a class="paper-title" href="{html.escape(d["arxiv_url"], quote=True)}" target="_blank">{highlight(d["title"], q)}</a>
          <div class="abstract">{highlight(snippet(d, q), q)}</div>{why}</div>'''
    return out

# ---------- 4. test cases ----------
TESTS = [  # category, query, should return results?
    ("normal", "low resource machine translation", True),
    ("question", "How can chatbots remember what the user wants?", True),
    ("typos", "neural machne transltion", True),
    ("all capitals", "ABSTRACTIVE SUMMARIZATION", True),
    ("known abbreviation", "NMT", True),
    ("punctuation around words", "!!! summarization ???", True),
    ("one word", "alignment", True),
    ("very long", "question answering " * 80, True),
    ("empty", "", False),
    ("spaces only", "     ", False),
    ("symbols", "@#$%^&*()", False),
    ("numbers", "123456789", False),
    ("emoji", "🙂🙂🙂", False),
    ("one letter", "a", False),
    ("stop words only", "the of and is", False),
    ("invented abbreviation", "XQZT", False),
    ("keyboard mash", "asdfghjkl qwertyuiop", False),
    ("repeated letters", "zzzzzzzz", False),
    ("Arabic (not supported)", "الترجمة الآلية", False),
    ("off topic", "chocolate cake recipe", False),
    ("off topic 2", "football match tickets", False),
    ("missing quoted phrase", '"purple elephant translation"', False),
    ("HTML injection (must not crash)", "<script>alert(1)</script>", None),
]

if os.environ.get("RUN_TESTS") == "1":
    report = []
    for category, query, expected in TESTS:
        for ranker in ["Phase 1 fusion ranking", "Learned ranking"]:
            for diverse in [False, True]:
                try:
                    got, error = bool(rank(query, ranker, diverse)[0]), ""
                    show(query, ranker, diverse)
                except Exception as e:
                    got, error = None, repr(e)
                report.append({"test": category, "ranker": ranker, "diverse": diverse,
                               "expected": expected, "got": got, "pass": not error and (expected is None or got == expected), "error": error})
    report = pd.DataFrame(report)
    print(f"{report['pass'].sum()} / {len(report)} passed")
    failed = report[~report["pass"]].drop_duplicates("test")
    print(failed[["test", "expected", "got", "error"]].to_string(index=False) if len(failed) else "no failures")

    lowest = min(float((doc_emb @ dense_model.encode(process_query(x["query"])["text"], normalize_embeddings=True,
                 convert_to_numpy=True)).max()) for x in queries)
    print(f"\nLowest similarity among your 20 real queries: {lowest:.2f}  (MIN_SIMILARITY must stay below it)")
    print("\nCalibration (highest dense similarity per test query):")
    for category, query, expected in TESTS:
        if re.search(r"[a-z]{2}", query.lower()):
            emb = dense_model.encode(process_query(query)["text"], normalize_embeddings=True, convert_to_numpy=True)
            print(f"  {float((doc_emb @ emb).max()):.2f}  results expected: {expected}  [{category}]")

# ---------- 5. GUI ----------
CSS = globals().get("custom_css", "")
NEW_GRADIO = int(gr.__version__.split(".")[0]) >= 6
with gr.Blocks(title="Bloom | Phase 2", **({} if NEW_GRADIO else {"css": CSS})) as demo2:
    gr.HTML('<div class="header-box"><h1>Bloom | Phase 2</h1><p>Compare the two rankers</p></div>')
    query_box = gr.Textbox(label="What are you researching?", lines=2)
    ranker_box = gr.Radio(["Phase 1 fusion ranking", "Learned ranking"], value="Phase 1 fusion ranking", label="Ranking")
    diverse_box = gr.Checkbox(label="Diversify results (bonus)")
    button = gr.Button("Find Research Papers", variant="primary")
    output = gr.HTML()
    for event in (button.click, query_box.submit, ranker_box.change, diverse_box.change):
        event(show, [query_box, ranker_box, diverse_box], output)
demo2.launch(server_name="0.0.0.0", server_port=7860, **({"css": CSS} if NEW_GRADIO else {}))
