"""Phase 2: transparent feature-based ranking and IR evaluation.

The module does not create relevance labels. Train only after the qrels CSV has
been manually judged. Document IDs are arXiv IDs (strings).
"""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
from sklearn.ensemble import RandomForestRegressor

FEATURE_NAMES = [
    "bm25_score", "bm25_relative", "dense_cosine", "rrf_score",
    "title_coverage", "abstract_coverage", "body_coverage",
    "title_match", "abstract_match", "body_match",
    "query_title_length_ratio", "query_document_length_ratio",
    "log_document_length", "page_count",
]

def feature_vector(q_tokens, title_tokens, abstract_tokens, body_tokens,
                   bm25_score, bm25_max, dense_score, rrf_score, pages):
    """One feature vector per query-document pair.

    All token lists must come from the Phase 1 tokenize() function, so the query
    and the paper are stemmed the same way.
    """
    q = set(q_tokens)
    fields = [set(title_tokens), set(abstract_tokens), set(body_tokens)]
    coverage = [len(q & f) / max(1, len(q)) for f in fields]
    matched = [float(c > 0) for c in coverage]
    doc_len = len(title_tokens) + len(abstract_tokens) + len(body_tokens)
    return np.asarray([
        bm25_score, bm25_score / bm25_max if bm25_max > 0 else 0.0,
        dense_score, rrf_score,
        *coverage, *matched,
        len(q_tokens) / max(1, len(title_tokens)),
        len(q_tokens) / max(1, doc_len),
        math.log1p(doc_len), float(pages or 0),
    ], dtype=float)

class FeatureRanker:
    """Random-forest regression ranker trained on human relevance grades 0..3."""
    def __init__(self, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1
        )
        self.is_fitted = False

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"X must have {len(FEATURE_NAMES)} feature columns")
        if len(X) < 2 or len(set(y.tolist())) < 2:
            raise ValueError("Need at least two judged rows and two relevance levels.")
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise RuntimeError("Train the ranker before predicting.")
        return self.model.predict(np.asarray(X, float))

def precision_at_k(ranked_ids, grades, k=10):
    return sum(int(grades.get(d, 0)) >= 1 for d in ranked_ids[:k]) / max(1, k)

def recall_at_k(ranked_ids, grades, k=10):
    relevant = {d for d, g in grades.items() if int(g) >= 1}
    return (sum(d in relevant for d in ranked_ids[:k]) / len(relevant)) if relevant else 0.0

def average_precision(ranked_ids, grades):
    relevant = {d for d, g in grades.items() if int(g) >= 1}
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranked_ids, 1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)

def ndcg_at_k(ranked_ids, grades, k=10):
    def dcg(vals):
        return sum((2**int(rel)-1) / math.log2(i+2) for i, rel in enumerate(vals[:k]))
    actual = [int(grades.get(d, 0)) for d in ranked_ids[:k]]
    ideal = sorted((int(g) for g in grades.values()), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(actual) / best if best else 0.0

def evaluate_rankings(rankings, qrels, k=10):
    rows = []
    for qid, ranked in rankings.items():
        grades = qrels.get(qid, {})
        rows.append({
            "query_id": qid,
            f"P@{k}": precision_at_k(ranked, grades, k),
            f"Recall@{k}": recall_at_k(ranked, grades, k),
            "AP": average_precision(ranked, grades),
            f"nDCG@{k}": ndcg_at_k(ranked, grades, k),
        })
    metric_keys = [f"P@{k}", f"Recall@{k}", "AP", f"nDCG@{k}"]
    macro = {key: sum(r[key] for r in rows)/len(rows) for key in metric_keys} if rows else {}
    if rows:
        macro["MAP"] = macro.pop("AP")
    return {"per_query": rows, "macro": macro}
