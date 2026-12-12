"""Score ``research-rag check-thesis`` against the labeled claims of corpus B.

Development benchmark; do not treat these scores as holdout measurements.

Each labeled claim (``claims.json``) is located in the draft by its
``tex_quote``; the report item whose line range overlaps it (and shares the
most words) gives the prediction. Labels compare as:

* ``cited_supported``   -> report category ``cited_supported``
* ``uncited_supported`` -> ``uncited_supported`` (missing citation found)
* ``contradicted``      -> ``contradicted``

"label+source" additionally requires the gold paper among the evidence
(or as the suggested citation for uncited claims).

Usage (from the corpus-B run directory, with the index built)::

    python ../../../benchmarks/corpus-b/eval_check_thesis.py [--report report.json] [--out scores.json]

Without ``--report`` it runs the checker (using the result cache).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

CLAIMS = HERE / "claims.json"
DRAFT = HERE / "project" / "code" / "tex" / "memoria.tex"


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w{4,}", text.casefold()))


def _quote_lines(tex: str, quote: str) -> tuple[int, int] | None:
    pattern = r"\s+".join(re.escape(part) for part in quote.split())
    match = re.search(pattern, tex)
    if not match:
        return None
    return tex[:match.start()].count("\n") + 1, tex[:match.end()].count("\n") + 1


def run_checker(draft: Path) -> dict:
    from research_rag.backends.ollama import OllamaClient
    from research_rag.config import load_config, local_store_path, project_dir
    from research_rag.local import LocalResearch
    from research_rag.thesis import CACHE_FILENAME, ThesisChecker

    config = load_config()
    with OllamaClient(config.backend_url) as client:
        checker = ThesisChecker(
            LocalResearch(config, local_store_path(), client),
            cache_path=project_dir() / "cache" / CACHE_FILENAME,
            progress=lambda message: print(message, file=sys.stderr),
        )
        return checker.run(draft)


def score(report: dict, claims: list[dict], tex: str) -> dict:
    rows = []
    for claim in claims:
        span = _quote_lines(tex, claim["tex_quote"])
        candidates = [item for item in report["items"] if span
                      and item["line_start"] <= span[1] and item["line_end"] >= span[0]]
        quote_words = _words(claim["tex_quote"])
        item = max(candidates, key=lambda c: len(quote_words & _words(c["sentence"])), default=None)
        if item and not (quote_words & _words(item["sentence"])):
            item = None
        predicted = item["category"] if item else "not_checked"
        references = set()
        if item:
            references = {e["reference"] for e in item.get("evidence", [])}
            references |= {e["reference"] for e in item.get("library_evidence", [])}
            if item.get("suggestion"):
                references.add(item["suggestion"]["reference"])
        label_ok = predicted == claim["label"]
        source_ok = label_ok and claim["reference"] in references
        rows.append({
            "id": claim["id"], "gold": claim["label"], "predicted": predicted,
            "label_correct": label_ok, "label_and_source_correct": source_ok,
            "gold_reference": claim["reference"], "found_references": sorted(references),
            "line": item["line_start"] if item else (span[0] if span else None),
            "verdict": item.get("verdict") if item else None,
            "classification": item.get("classification") if item else None,
            "trace": item.get("trace") if item else None,
        })
    per_label = defaultdict(lambda: {"n": 0, "label": 0, "label_and_source": 0})
    for row in rows:
        bucket = per_label[row["gold"]]
        bucket["n"] += 1
        bucket["label"] += row["label_correct"]
        bucket["label_and_source"] += row["label_and_source_correct"]
    labeled_lines = {row["line"] for row in rows}
    extra_flags = [
        {"line": item["line_start"], "category": item["category"], "sentence": item["sentence"]}
        for item in report["items"]
        if item["line_start"] not in labeled_lines
        and (item["flag"] if "flag" in item else item["category"] != "cited_supported")
    ]
    return {
        "n": len(rows),
        "label_accuracy": sum(r["label_correct"] for r in rows) / len(rows),
        "label_and_source_accuracy": sum(r["label_and_source_correct"] for r in rows) / len(rows),
        "per_label": {
            label: {**bucket, "label_accuracy": bucket["label"] / bucket["n"],
                    "label_and_source_accuracy": bucket["label_and_source"] / bucket["n"]}
            for label, bucket in sorted(per_label.items())
        },
        "rows": rows,
        "unlabeled_flags": extra_flags,
        "report_summary": report.get("summary"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, help="Existing check-thesis --json output.")
    parser.add_argument("--draft", type=Path, default=DRAFT)
    parser.add_argument("--claims", type=Path, default=CLAIMS, help="Labeled claims JSON.")
    parser.add_argument("--out", type=Path, help="Write scores as JSON.")
    args = parser.parse_args()
    report = (json.loads(args.report.read_text(encoding="utf-8-sig")) if args.report
              else run_checker(args.draft))
    claims = json.loads(args.claims.read_text(encoding="utf-8"))
    result = score(report, claims, args.draft.read_text(encoding="utf-8"))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in result["rows"]:
        mark = "OK " if row["label_and_source_correct"] else ("~  " if row["label_correct"] else "X  ")
        print(f"{mark}{row['id']} gold={row['gold']:<18} pred={row['predicted']:<18} "
              f"line={row['line']} refs={','.join(row['found_references']) or '-'}")
    for label, bucket in result["per_label"].items():
        print(f"{label:<18} label {bucket['label']}/{bucket['n']}  "
              f"label+source {bucket['label_and_source']}/{bucket['n']}")
    print(f"overall label accuracy {result['label_accuracy']:.3f}  "
          f"label+source {result['label_and_source_accuracy']:.3f}")
    print(f"flags on unlabeled sentences: {len(result['unlabeled_flags'])}")


if __name__ == "__main__":
    main()
