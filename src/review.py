"""Review the drafted relevance grades one row at a time. You decide every grade."""
import csv, sys, textwrap

PATH = "evaluation/qrels_to_annotate.csv"
rows = list(csv.DictReader(open(PATH, newline="", encoding="utf-8-sig")))
wanted = sys.argv[2:] or ["N05", "N01"]
name = sys.argv[1] if len(sys.argv) > 1 else input("Your name: ").strip()

def save():
    with open(PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

todo = [r for q in wanted for r in rows
        if r["query_id"] == q and r["assessor"].startswith("AI draft")]
changed = 0
for n, r in enumerate(todo, 1):
    print("\n" + "=" * 70)
    print(f"{n}/{len(todo)}  [{r['query_id']}] {r['query']}")
    print("\nTITLE:", r["title"])
    print(textwrap.fill(r["abstract"], 90))
    print(f"\nDraft grade: {r['relevance_grade']}   (3 exact, 2 relevant, 1 slightly, 0 no)")
    while True:
        a = input("Enter = agree, 0-3 = change, s = skip, q = quit: ").strip().lower()
        if a in ("", "0", "1", "2", "3", "s", "q"):
            break
    if a == "q":
        break
    if a == "s":
        continue
    if a and a != r["relevance_grade"]:
        r["relevance_grade"] = a
        changed += 1
    r["assessor"] = name
    save()

done = sum(not r["assessor"].startswith("AI draft") for r in rows)
print(f"\nReviewed in total: {done} of {len(rows)} rows. Changed this session: {changed}.")
