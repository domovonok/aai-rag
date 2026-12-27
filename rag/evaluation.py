"""Gold annotations are read only when checking the test set and evaluating rankings."""
from collections import Counter
from statistics import mean

from .retrieval import METHODS

TYPES = ("local", "hierarchical", "cross-reference")


def validate(questions, sections):
    """Check question coverage, unique IDs and texts, and gold references against the document."""
    counts = Counter(q["type"] for q in questions)
    if set(counts) != set(TYPES) or min(counts.values()) < 10:
        raise ValueError(f"Expected at least 10 questions of each type, got {counts}")
    for field in ("id", "question"):
        if len(set(q[field] for q in questions)) != len(questions):
            raise ValueError(f"Duplicate {field}")

    for q in questions:
        gold = set(q["relevant_sections"])
        if not gold or not gold.issubset(sections):
            raise ValueError(f"Missing or unknown gold section for {q['id']}")
        if q["type"] == "hierarchical":
            children = set(q["supporting_sections"])
            if len(children) < 2 or {sections[s].parent for s in children} != gold:
                raise ValueError(f"Invalid evidence for {q['id']}")
        if q["type"] == "cross-reference":
            if not gold.issubset(sections[q["source_section"]].links):
                raise ValueError(f"Missing direct link for {q['id']}")


def measure(ranking, relevant):
    """First correct section in top 10. rank=None means a miss."""
    rank = next((i for i, sid in enumerate(ranking[:10], 1) if sid in relevant), None)
    return {"rank": rank, "hit@5": int(rank is not None and rank <= 5),
            "rr@10": 1 / rank if rank else 0.0}


def summarize(rows):
    """Average Hit@5 and RR@10 by method, overall and by question type."""
    for group in ("all", *TYPES):
        for method in METHODS:
            items = [r for r in rows if r["method"] == method
                     and (group == "all" or r["type"] == group)]
            yield {"type": group, "method": method, "n": len(items),
                   "hit@5": f'{mean(i["hit@5"] for i in items):.6f}',
                   "mrr@10": f'{mean(i["rr@10"] for i in items):.6f}'}
