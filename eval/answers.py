"""Score full answers with the real model. Needs ANTHROPIC_API_KEY and costs money.

  python -m eval.answers --limit 5     # try a few first
  python -m eval.answers

Two numbers matter: how often an answer cites a passage a human marked correct,
and how often it admits it doesn't know when it shouldn't know.
"""
import argparse
import json
from pathlib import Path

from fine_print.agent import TRANSLATE, Plan, ask, build_agent
from fine_print.llm import from_env
from fine_print.retrieve import Index

HERE = Path(__file__).parent


def read(name: str, limit: int | None) -> list[dict]:
    return [json.loads(x) for x in (HERE / name).read_text().splitlines()][:limit]


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--limit", type=int)
    limit = args.parse_args().limit
    llm = from_env()
    if llm is None:
        raise SystemExit("Set ANTHROPIC_API_KEY first.")
    index = Index()
    agent = build_agent(index, llm)
    cite_to_id = {p.cite: p.id for p in index.passages}
    rows, found = [], 0
    fresh = read("fresh.jsonl", None)
    questions = (read("questions.jsonl", None) + [q for q in fresh if q["gold"]])[:limit]
    traps = (read("unanswerable.jsonl", None) + [q for q in fresh if not q["gold"]])[:limit]
    for item in questions:
        plan = llm.fill(TRANSLATE, f"<question>{item['q']}</question>", Plan)
        found += set(item["gold"]) <= {p.id for p in index.search([item["q"], *plan.searches[:3]])}
        result = ask(agent, item["q"])
        cited = {cite_to_id[c["cite"]] for c in result["claims"]}
        rows.append({**item, "cited": sorted(cited), "right": bool(cited & set(item["gold"])), "dropped": result["dropped"], "claims": result["claims"]})
    refusals = [{"q": t["q"], "refused": not ask(agent, t["q"])["known"]} for t in traps]
    summary = {
        "evidence_found_after_translation": found / len(rows),
        "cites_a_correct_passage": sum(r["right"] for r in rows) / len(rows),
        "said_dont_know_when_it_should": sum(r["refused"] for r in refusals) / len(refusals),
        "claims_dropped_by_quote_check": sum(r["dropped"] for r in rows),
    }
    print(json.dumps(summary, indent=2))
    (HERE / "answers.json").write_text(json.dumps({"summary": summary, "rows": rows, "refusals": refusals}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
