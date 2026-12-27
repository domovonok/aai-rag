"""Reproduce the experiment or inspect both rankings for an English query."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rag.corpus import parse_document
from rag.encoder import Encoder
from rag.evaluation import validate, measure, summarize
from rag.retrieval import METHODS, make_chunks, rank


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def write_table(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_results(sections, chunks, questions, rankings):
    """Evaluate the top ten sections per query and export the experiment tables."""
    RESULTS.mkdir(exist_ok=True)
    write_table("sections.csv", [
        {"section_id": s.id, "parent_id": s.parent, "title": s.title,
         "linked_sections": " ".join(sorted(s.links))}
        for s in sections.values()
    ])
    write_table("chunks.csv", [
        {"method": method, "chunk_id": i, "start": c.start, "end": c.end,
         "prefix_tokens": len(c.tokens) - (c.end - c.start),
         "section_tokens": " ".join(f"{sid}:{n}" for sid, n in c.origins.items())}
        for method in METHODS for i, c in enumerate(chunks[method])
    ])
    rows = []
    for i, q in enumerate(questions):
        for method in METHODS:
            top = [sid for sid, _ in rankings[method][i][:10]]
            gold = q["relevant_sections"]
            rows.append({"id": q["id"], "type": q["type"], "method": method,
                         "gold": " ".join(gold), **measure(top, gold),
                         **{f"top{j}": sid for j, sid in enumerate(top, 1)}})
    metrics = list(summarize(rows))
    write_table("rankings.csv", rows)
    write_table("metrics.csv", metrics)
    print((RESULTS / "metrics.csv").read_text(encoding="utf-8"), end="")


def search(encoder, sections, chunks, texts):
    """Build both chunk indexes and rank sections for each query."""
    # No question type, gold IDs, source links or rationales enter the search.
    queries = encoder.queries(texts)
    rankings = {}
    for method in METHODS:
        passages = chunks[method]
        print(f"{method}: encoding {len(passages)} chunks", flush=True)
        index = encoder.encode([c.tokens for c in passages])
        # Pairwise dot products of normalized vectors, independent of BLAS backend.
        similarities = np.einsum("ij,kj->ik", queries, index)
        if not np.all(np.isfinite(similarities)) or np.max(np.abs(similarities)) > 1.00001:
            raise ValueError(f"Invalid cosine similarities for {method}")
        rankings[method] = [rank(method, sections, passages, scores) for scores in similarities]
    return rankings


def main():
    """Run the full evaluation or print one query's rankings without changing the CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Run a single query without overwriting results")
    args = parser.parse_args()
    sections = parse_document(DATA / "go-modules.html")
    if args.query is None:
        questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
        validate(questions, sections)
        texts = [q["question"] for q in questions]
    else:
        texts = [args.query]
    encoder = Encoder(ROOT / ".cache")
    chunks = make_chunks(sections, encoder.tokens)
    rankings = search(encoder, sections, chunks, texts)
    if args.query is None:
        save_results(sections, chunks, questions, rankings)
    else:
        for method in METHODS:
            print(f"\n{method}")
            for j, (sid, score) in enumerate(rankings[method][0][:10], 1):
                print(f"{j:2}. {score:.4f}  {sections[sid].title}  https://go.dev/ref/mod#{sid}")


if __name__ == "__main__":
    main()
