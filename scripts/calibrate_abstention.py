"""Fit an abstention model from evaluation output paired with an allowed dev set."""
import argparse
import json
import re
from datetime import date
from pathlib import Path

import numpy as np

FEATURES = ("max_rerank_score", "max_dense_similarity", "bm25_top_score", "bm25_margin",
            "channels_agreeing_top1", "anchor_match_ratio")
ROOT = Path(__file__).resolve().parents[1]


def dev_path(path):
    resolved = Path(path).resolve()
    name = resolved.name.lower()
    parts = {p.lower() for p in resolved.parts}
    if "corpus-c" in parts or name == "retrieval-holdout.json":
        raise ValueError("Frozen holdout files cannot be used for calibration")
    relative = resolved.relative_to(ROOT).as_posix().lower()
    allowed = (relative in {"benchmarks/retrieval-dev.json", "benchmarks/corpus-b/questions.json",
                                     "benchmarks/corpus-b/questions-calibration.json"}
               or (relative.startswith("benchmarks/retrieval-validation") and name.endswith(".json"))
               or (relative.startswith("benchmarks/") and "scifact" in relative and "dev" in relative and name.endswith(".json")))
    if not allowed:
        raise ValueError(f"Not an approved development dataset: {resolved}")
    return resolved


def fit(x, y, l2=0.1):
    weights = np.zeros(x.shape[1] + 1)
    design = np.column_stack((np.ones(len(x)), x))
    for _ in range(1000):
        logits = np.clip(design @ weights, -40, 40)
        probabilities = 1 / (1 + np.exp(-logits))
        gradient = design.T @ (probabilities - y) / len(y)
        gradient[1:] += l2 * weights[1:]
        weights -= 0.1 * gradient
    return weights


def scale_fit(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    return mean, np.where(std > 0, std, 1.0)


def out_of_fold(x, y, fold_count):
    folds = [[] for _ in range(fold_count)]
    rng = np.random.default_rng(42)
    for label in (0, 1):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        for i, index in enumerate(indices):
            folds[i % fold_count].append(index)
    predictions = np.zeros(len(y))
    for fold in folds:
        if not fold:
            continue
        train = np.ones(len(y), dtype=bool)
        train[fold] = False
        mean, std = scale_fit(x[train])
        weights = fit((x[train] - mean) / std, y[train])
        logits = weights[0] + ((x[fold] - mean) / std) @ weights[1:]
        predictions[fold] = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
    return predictions


def threshold_table(scores, y, max_fpr):
    # Include the reject-all policy, including when a score is exactly one.
    candidates = sorted(set(scores.tolist() + [np.nextafter(scores.max(), np.inf)]))
    rows = []
    for threshold in candidates:
        kept = scores >= threshold
        rows.append((threshold, np.mean(kept), np.mean(kept[y == 1]), np.mean(kept[y == 0])))
    feasible = [row for row in rows if row[3] <= max_fpr]
    return rows, max(feasible, key=lambda row: (row[2], row[1], -row[0]))


def print_table(title, rows, selected):
    print(f"# {title} (out-of-fold; * selected)")
    print("# threshold          coverage  answerable_recall  FPR")
    for threshold, coverage, recall, fpr in rows:
        marker = "*" if threshold == selected[0] else " "
        print(f"# {marker} {threshold:.10g}  {coverage:.4f}  {recall:.4f}  {fpr:.4f}")


def load_pair(evaluation, dataset_path):
    dataset = json.loads(dev_path(dataset_path).read_text(encoding="utf-8-sig"))
    eval_path = Path(evaluation).resolve()
    if "corpus-c" in {p.lower() for p in eval_path.parts} or eval_path.name.lower() == "retrieval-holdout.json":
        raise ValueError("Frozen holdout files cannot be used for calibration")
    result = json.loads(eval_path.read_text(encoding="utf-8-sig"))
    expected = dataset.get("cases", []) if isinstance(dataset, dict) else dataset
    cases = result["cases"]
    if [c.get("query") for c in cases] != [c.get("query") for c in expected]:
        raise ValueError("Evaluation queries do not match the development dataset")
    if any(c.get("expected_references") != d.get("expected_references") for c, d in zip(cases, expected)):
        raise ValueError("Evaluation labels do not match the development dataset")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="Approved development dataset (legacy single input)")
    parser.add_argument("evaluation", nargs="?", help="JSON output from research-rag evaluate")
    parser.add_argument("--pair", action="append", default=[], metavar="EVALUATION.json:DATASET.json")
    parser.add_argument("--feature", action="append", choices=FEATURES, help="Feature to use; repeat to select several")
    parser.add_argument("--max-fpr", type=float, default=0.1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--emit-presets", type=Path, help="Write a reusable calibrated preset JSON")
    args = parser.parse_args()
    try:
        pairs = []
        if args.dataset or args.evaluation:
            if not (args.dataset and args.evaluation):
                raise ValueError("Both evaluation and --dataset are required")
            pairs.append((args.evaluation, args.dataset))
        for pair in args.pair:
            parts = re.split(r"(?i)(?<=\.json):", pair, maxsplit=1)
            if len(parts) != 2 or not all(parts):
                raise ValueError("Each --pair must be EVALUATION.json:DATASET.json")
            pairs.append(parts)
        if not pairs:
            raise ValueError("Provide at least one --pair or evaluation and --dataset")
        cases = [case for evaluation, dataset in pairs for case in load_pair(evaluation, dataset)]
        if not 0 <= args.max_fpr <= 1 or args.folds < 2 or args.folds > len(cases):
            raise ValueError("Invalid FPR or fold count")
        if any(not c.get("signals") for c in cases):
            raise ValueError("Each case must contain confidence signals")
        features = tuple(dict.fromkeys(args.feature or FEATURES))
        x = np.array([[float(c["signals"].get(f) or 0) for f in features] for c in cases])
        baseline = np.array([float(c["signals"].get("max_rerank_score") or 0) for c in cases])
        if not np.isfinite(x).all() or not np.isfinite(baseline).all():
            raise ValueError("Signals must be finite")
        y = np.array([bool(c["expected_references"]) for c in cases], dtype=float)
        if len(set(y)) != 2 or min(sum(y), sum(1-y)) < 2:
            raise ValueError("At least two examples of each class are required")
        predictions = out_of_fold(x, y, args.folds)
        rows, selected = threshold_table(predictions, y, args.max_fpr)
        print_table("Logistic model", rows, selected)
        baseline_rows, baseline_selected = threshold_table(baseline, y, args.max_fpr)
        print_table("max_rerank_score floor", baseline_rows, baseline_selected)
        mean, std = scale_fit(x)
        weights = fit((x - mean) / std, y)
        if args.emit_presets:
            if "max_rerank_score" not in features:
                raise ValueError("Preset models require max_rerank_score")
            presets = {}
            for level, ceiling in (("strict", 0.15), ("balanced", 0.20), ("lenient", 0.30)):
                _, row = threshold_table(predictions, y, ceiling)
                presets[level] = {"threshold": float(row[0]), "fpr": float(row[3]),
                                  "answerable_recall": float(row[2])}
            output = {"model": {"bias": float(weights[0]),
                                "weights": dict(zip(features, map(float, weights[1:]))),
                                "scale": {name: {"mean": float(center), "std": float(spread)}
                                          for name, center, spread in zip(features, mean, std)}},
                      "presets": presets, "provenance": {"datasets": [str(Path(d).as_posix()) for _, d in pairs],
                      "evaluations": [str(Path(e).as_posix()) for e, _ in pairs],
                      "n": len(y), "date": date.today().isoformat(), "folds": args.folds}}
            args.emit_presets.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(f"# n={len(y)}")
        print("[retrieval.abstain_model]")
        print(f"bias = {weights[0]:.17g}\nthreshold = {selected[0]:.17g}")
        print("[retrieval.abstain_model.weights]")
        for name, weight in zip(features, weights[1:]):
            print(f"{name} = {weight:.17g}")
        print("[retrieval.abstain_model.scale]")
        for name, center, spread in zip(features, mean, std):
            print(f"{name} = {{ mean = {center:.17g}, std = {spread:.17g} }}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
