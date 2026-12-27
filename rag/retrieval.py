"""Both algorithms receive exactly the same document and query encoder."""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np

from .corpus import Section


WINDOW = 256
OVERLAP = 32
STRONG_K = 10
PARENT_BONUS = 0.02
METHODS = ("baseline", "structure_aware")


@dataclass
class Chunk:
    tokens: list[int]
    start: int  # global token offset, excluding the added heading path
    origins: dict[str, int]  # ordered section_id -> number of original tokens

    @property
    def end(self) -> int:
        """Return the exclusive source offset, excluding the added heading prefix."""
        return self.start + sum(self.origins.values())


def make_chunks(sections: dict[str, Section], tokenize) -> dict[str, list[Chunk]]:
    """Split the same tokens into flat and section-bound windows, tracking source spans."""
    stream, spans, tree = [], {}, []
    paths = {}
    for sid, section in sections.items():
        ancestors = paths[section.parent] if section.parent else []
        paths[sid] = ancestors + [section.title]
        start = len(stream)
        stream.extend(tokenize(section.title + "\n" + section.text))
        stop = len(stream)
        spans[sid] = (start, stop)

        # The first window already starts with the current heading.
        pos = start
        while pos < stop:
            titles = ancestors if pos == start else paths[sid]
            prefix = tokenize(" > ".join(titles) + " > ") if titles else []
            capacity = WINDOW - len(prefix)
            if capacity <= OVERLAP:
                raise ValueError(f"Heading path too long: {sid}")
            end = min(pos + capacity, stop)
            tree.append(Chunk(prefix + stream[pos:end], pos, {sid: end - pos}))
            if end == stop:
                break
            pos = end - OVERLAP

    flat = []
    for pos in range(0, len(stream), WINDOW - OVERLAP):
        end = min(pos + WINDOW, len(stream))
        owners = {sid: min(b, end) - max(a, pos) for sid, (a, b) in spans.items()
                  if a < end and b > pos}
        flat.append(Chunk(stream[pos:end], pos, owners))
        if end == len(stream):
            break
    return {"baseline": flat, "structure_aware": tree}


def promote(scores: dict[str, float], sections: dict[str, Section]) -> dict[str, float]:
    """Boost parents once using the original scores of their top-ranked children."""
    children = defaultdict(list)
    for sid, section in sections.items():
        if section.parent:
            children[section.parent].append(sid)
    strong = set(sorted(scores, key=scores.get, reverse=True)[:STRONG_K])
    result = scores.copy()
    for parent, kids in children.items():
        votes = sorted((scores[k] for k in kids if k in strong), reverse=True)
        threshold = min(STRONG_K, max(2, ceil(sqrt(len(kids)))))
        if len(votes) >= threshold:
            lifted = (votes[0] + votes[1]) / 2 + PARENT_BONUS
            result[parent] = max(scores[parent], lifted)
    return result


def rank(method: str, sections: dict[str, Section], chunks: list[Chunk],
         similarities: np.ndarray) -> list[tuple[str, float]]:
    """Rank unique sections by their best chunk score, with optional parent boosts."""
    best = {}
    for chunk, score in zip(chunks, similarities, strict=True):
        for sid, size in chunk.origins.items():
            value = (float(score), size)
            if sid not in best or value > best[sid]:
                best[sid] = value

    scores = {sid: best[sid][0] for sid in sections}
    if method == "structure_aware":
        scores = promote(scores, sections)
    elif method != "baseline":
        raise ValueError(method)
    # The secondary key resolves shared baseline windows. Final ties use source order.
    def key(sid):
        return scores[sid], best[sid][1] if method == "baseline" else 0
    return [(sid, scores[sid]) for sid in sorted(sections, key=key, reverse=True)]
