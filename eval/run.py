"""Score the search on 40 hand-written questions. No API key needed.

  python -m eval.run
"""
import json
from pathlib import Path

from fine_print.corpus import load
from fine_print.retrieve import Index

K = 8
HERE = Path(__file__).parent


def score(results: dict[str, list[str]], questions: list[dict]) -> dict[str, float]:
    n = len(questions)
    found_all = first = mrr = 0.0
    for item in questions:
        ranked, gold = results[item["q"]][:K], set(item["gold"])
        found_all += gold <= set(ranked)
        first += bool(ranked) and ranked[0] in gold
        mrr += next((1 / (i + 1) for i, pid in enumerate(ranked) if pid in gold), 0)
    return {"all_evidence": found_all / n, "right_first": first / n, "mrr": mrr / n}


def main() -> None:
    questions = [json.loads(x) for x in (HERE / "questions.jsonl").read_text().splitlines()]
    index = Index()
    missing = [g for q in questions for g in q["gold"] if g not in index.by_id]
    assert not missing, f"gold passages not in corpus: {missing}"
    everything = Index(load(consumer_only=False))
    methods = {
        "Everything on, but the whole Bank Act": lambda q: [p.id for p in everything.search(q, K)],
        "Keywords only (BM25)": lambda q: index.keyword(q, K),
        "Meaning only (embeddings)": lambda q: index.meaning(q, K),
        "Both together": lambda q: index.hybrid(q, K),
        "Both + cross-references": lambda q: [p.id for p in index.search(q, K)],
    }
    two = [q for q in questions if len(q["gold"]) > 1]
    report = {"questions": len(questions), "two_part_questions": len(two), "k": K, "passages": len(index.passages), "methods": {}}
    print(f"| Search method | All evidence in top {K} | Two-part questions | Right passage first | MRR |\n|---|---|---|---|---|")
    for name, method in methods.items():
        results = {q["q"]: method(q["q"]) for q in questions}
        s, t = score(results, questions), score(results, two)
        report["methods"][name] = {**s, "two_part": t["all_evidence"], "missed": [q["q"] for q in questions if not set(q["gold"]) <= set(results[q["q"]][:K])]}
        print(f"| {name} | {s['all_evidence']:.0%} | {t['all_evidence']:.0%} | {s['right_first']:.0%} | {s['mrr']:.2f} |")
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\nStill missed:", *report["methods"]["Both + cross-references"]["missed"], sep="\n  ")


if __name__ == "__main__":
    main()
