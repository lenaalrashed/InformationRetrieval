"""Create the relevance-judgment sheet and read it back.

Re-running export_pool keeps the grades already filled in.
"""
import csv, hashlib, json
from pathlib import Path

METHODS = ("BM25", "Dense", "RRF fusion")
FIELDS = ["query_id", "query", "doc_id", "title", "abstract",
          "relevance_grade", "assessor", "notes"]


def _read(path):
    """{(query_id, doc_id): row} from an existing sheet."""
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(r["query_id"], r["doc_id"]): r for r in csv.DictReader(f)}


def export_pool(queries_path, output_path, corpus, search_fn, per_method=30):
    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    old = _read(output_path)
    rows = []
    for item in queries:
        qid = item["query_id"]
        pool = {}
        for method in METHODS:
            results, _ = search_fn(item["query"], method=method, k=per_method)
            for idx, _score in results:
                # the "arXiv:" prefix stops Excel from turning IDs into numbers
                doc_id = "arXiv:" + corpus[idx]["arxiv_id"]
                pool[doc_id] = corpus[idx]
        # papers graded earlier stay in the sheet
        for (old_qid, doc_id), r in old.items():
            if old_qid == qid and r["query"] == item["query"] and r["relevance_grade"].strip():
                pool.setdefault(doc_id, r)
        # blind order: unrelated to any ranking, and the same on every run
        for doc_id in sorted(pool, key=lambda d: hashlib.md5((qid + d).encode()).hexdigest()):
            prev = old.get((qid, doc_id), {})
            if prev.get("query") != item["query"]:
                prev = {}
            rows.append({
                "query_id": qid, "query": item["query"], "doc_id": doc_id,
                "title": pool[doc_id]["title"], "abstract": pool[doc_id]["abstract"],
                "relevance_grade": prev.get("relevance_grade", ""),
                "assessor": prev.get("assessor", ""), "notes": prev.get("notes", ""),
            })
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} query-paper pairs in {output_path}")


def load_qrels(path):
    """{query_id: {arxiv_id: grade}} using only the rows that have a grade."""
    qrels = {}
    for (qid, doc_id), r in _read(path).items():
        grade = r["relevance_grade"].strip()
        if not grade:
            continue
        if grade not in {"0", "1", "2", "3"}:
            raise ValueError(f"{qid} {doc_id}: grade must be 0, 1, 2 or 3, not {grade!r}")
        qrels.setdefault(qid, {})[doc_id.replace("arXiv:", "")] = int(grade)
    return qrels
