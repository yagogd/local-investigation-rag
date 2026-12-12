"""Run one deep-research question several times and report how much the runs agree.

Run from a configured project directory::

    python <checkout>/benchmarks/deep_stability.py "Compare A and B ..." --runs 3

Agreement is the Jaccard overlap of the cited quotes and of the filled
(entity, aspect) cells between every pair of runs. 1.0 means identical.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations


def _overlap(left: set, right: set) -> float:
    return len(left & right) / len(left | right) if left | right else 1.0


def agreement(results: list[dict]) -> dict:
    quotes = [{(e["reference"], e["excerpt"]) for e in r["evidence"]} for r in results]
    cells = [{(row["title"], cell["aspect"]) for row in r["rows"] for cell in row["cells"]
              if cell["citations"]} for r in results]
    pairs = list(combinations(range(len(results)), 2))
    mean = lambda sets: round(sum(_overlap(sets[a], sets[b]) for a, b in pairs) / len(pairs), 3)
    return {
        "runs": len(results), "quote_agreement": mean(quotes), "cell_agreement": mean(cells),
        "quotes_per_run": [len(q) for q in quotes], "cells_per_run": [len(c) for c in cells],
        "quotes_in_every_run": len(set.intersection(*quotes)),
    }


def main() -> None:
    from research_rag import cli
    from research_rag.config import load_config, local_store_path
    from research_rag.local import LocalResearch

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    config = load_config()
    with cli.create_research_client(config, ollama_factory=cli.OllamaClient) as client:
        research = LocalResearch(config, local_store_path(), client)
        results = [research.deep_research(args.question) for _ in range(args.runs)]
    print(json.dumps({**agreement(results), "answers": [r["answer"] for r in results]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
