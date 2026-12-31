# Run with:  %run -i /content/phase2_gui_cell.py
# (after the search, Phase 2.1 and training cells)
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
demo2.launch(**({"css": CSS} if NEW_GRADIO else {}))
