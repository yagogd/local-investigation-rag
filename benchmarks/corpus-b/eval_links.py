"""Measure code-to-paper links (``research-rag links``) on corpus B.

Run from the corpus B run directory (the one holding ``.research-rag/config.toml``
and the synced ``index.db``)::

    cd .research-rag/corpus-b/run
    PYTHONPATH=<checkout>/src python <checkout>/benchmarks/corpus-b/eval_links.py [--coverage]

Ground truth is derived from the frozen ``questions.json`` only: a case of
category ``code`` or ``cross_source`` whose ``gold_quote`` cites a Python
definition (``def name(`` / ``class Name``) in a ``code:*.py`` file and also a
paper (``papers:`` / ``zotero:``) yields one positive pair
``(file::symbol, paper)``. No other pair is labeled, so:

* recall = labeled pairs found with an audited IMPLEMENTS link (also reported for
  IMPLEMENTS-or-RELATED);
* labeled-chunk precision = IMPLEMENTS links of the labeled functions that point
  to the labeled paper (other papers count as false positives);
* precision vs. labels over all predictions is a lower bound, because unlabeled
  functions may legitimately implement a corpus paper. Every predicted
  IMPLEMENTS link is listed so it can be checked by hand.

This file is evaluation code: it never feeds back into prompts or retrieval.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from research_rag.backends.ollama import OllamaClient
from research_rag.config import load_config, local_store_path
from research_rag.links import link_code_to_papers, paper_coverage
from research_rag.local import LocalResearch

QUESTIONS = Path(__file__).with_name("questions.json")
_DEF = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")
_PAPER = ("papers:", "zotero:")


def ground_truth(cases: list[dict]) -> list[dict]:
    pairs = []
    for case in cases:
        if case.get("category") not in {"code", "cross_source"}:
            continue
        gold = case.get("gold_quote") or {}
        papers = [ref for ref in gold if ref.startswith(_PAPER)]
        for reference, quote in gold.items():
            match = _DEF.match(quote or "")
            if not (reference.startswith("code:") and reference.endswith(".py") and match):
                continue
            for paper in papers:
                pairs.append({"case": case["id"], "file": reference.split(":", 1)[1],
                              "symbol": match.group(1), "paper": paper,
                              "paper_quote": gold[paper]})
    return pairs


def _matches(code: dict, pair: dict) -> bool:
    symbol = code["symbol"]
    return code["file"] == pair["file"] and (symbol == pair["symbol"] or symbol.endswith("." + pair["symbol"]))


def evaluate(result: dict, pairs: list[dict]) -> dict:
    predictions = [
        {"file": item["code"]["file"], "symbol": item["code"]["symbol"],
         "location": item["code"]["location"], "paper": link["reference"],
         "verdict": link["verdict"], "section": link.get("section"), "page": link.get("page"),
         "quote": link.get("quote")}
        for item in result["results"] for link in item["links"]
    ]
    implements = [p for p in predictions if p["verdict"] == "IMPLEMENTS"]
    labeled = {(pair["file"], pair["symbol"], pair["paper"]) for pair in pairs}

    def is_tp(prediction):
        return any(_matches(prediction, pair) and prediction["paper"] == pair["paper"] for pair in pairs)

    found = [pair for pair in pairs if any(_matches(p, pair) and p["paper"] == pair["paper"] for p in implements)]
    found_any = [pair for pair in pairs if any(_matches(p, pair) and p["paper"] == pair["paper"]
                                               for p in predictions)]
    labeled_chunk_preds = [p for p in implements if any(_matches(p, pair) for pair in pairs)]
    true_positive = [p for p in implements if is_tp(p)]
    return {
        "labeled_pairs": len(labeled),
        "recall_implements": len(found) / len(pairs) if pairs else None,
        "recall_implements_or_related": len(found_any) / len(pairs) if pairs else None,
        "labeled_chunk_precision": (sum(map(is_tp, labeled_chunk_preds)) / len(labeled_chunk_preds)
                                    if labeled_chunk_preds else None),
        "precision_lower_bound": len(true_positive) / len(implements) if implements else None,
        "implements_predicted": len(implements),
        "related_predicted": sum(p["verdict"] == "RELATED" for p in predictions),
        "missed": [pair for pair in pairs if pair not in found],
        "implements_links": implements,
    }


def coverage_check(research, pairs: list[dict]) -> list[dict]:
    rows = []
    for paper in sorted({pair["paper"] for pair in pairs}):
        report = paper_coverage(research, paper)
        expected = [pair for pair in pairs if pair["paper"] == paper]
        hits = []
        for pair in expected:
            hits.append(any(
                component["status"] == "implemented"
                and any(impl["symbol"] == pair["symbol"] or impl["symbol"].endswith("." + pair["symbol"])
                        for impl in component["implementations"])
                for component in report["components"]
            ))
        rows.append({"paper": paper, "components": len(report["components"]),
                     "summary": report.get("summary"), "expected_symbols_found": hits,
                     "table": [{key: c[key] for key in ("name", "status")} | {
                         "implementations": [i["location"] for i in c["implementations"]]}
                         for c in report["components"]]})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--coverage", action="store_true", help="Also run paper_coverage on labeled papers.")
    parser.add_argument("--output", type=Path, default=None, help="Write the JSON report here.")
    args = parser.parse_args()
    pairs = ground_truth(json.loads(QUESTIONS.read_text(encoding="utf-8")))
    config = load_config()
    with OllamaClient(config.backend_url) as client:
        research = LocalResearch(config, local_store_path(), client)
        started = time.time()
        result = link_code_to_papers(research)
        report = {"model": config.chat_model, "ground_truth": pairs, "stats": result["stats"],
                  "seconds": round(time.time() - started, 1), **evaluate(result, pairs)}
        if args.coverage:
            report["coverage"] = coverage_check(research, pairs)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
