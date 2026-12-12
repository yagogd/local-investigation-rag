# Retrieval benchmarks

`retrieval-dev.json` is the development set copied from the earlier working
benchmark. It has already influenced retrieval changes. Use it to diagnose and
tune behavior; do not report it as an independent score.

`retrieval-validation.json` contains the first new evaluation set. It was used
to diagnose and improve this implementation, so treat it as additional
development data.

`retrieval-validation3.json` is another development set used to check title
matching and source-type diversity. It is also tuning data after its first run.

`retrieval-validation4.json` was used to refine exact-number passages, per-source
acronym grounding and clause-specific source coverage. It is development data.

`retrieval-holdout.json` is the fresh evaluation set created after those
changes. It includes English and Spanish paraphrases, cross-source questions,
code and paper lookups, a related-work false-positive case, absent metrics and
invented entities. Do not adjust retrieval against its individual misses after
running it; record the score and create a new holdout for the next tuning cycle.

Each answerable case lists one or more valid source references. Set
`require_all_references` when every source is necessary. A case may list
`forbidden_references` to check known false positives. An empty expected list
means the system must abstain. The evaluator reports recall@limit, MRR,
unanswerable false-positive rate, and forbidden-source counts.

Run from the repository root:

```powershell
python -m research_rag evaluate benchmarks/retrieval-dev.json --lexical
python -m research_rag evaluate benchmarks/retrieval-dev.json
python -m research_rag evaluate benchmarks/retrieval-validation.json --lexical
python -m research_rag evaluate benchmarks/retrieval-validation.json
python -m research_rag evaluate benchmarks/retrieval-validation3.json --lexical
python -m research_rag evaluate benchmarks/retrieval-validation3.json
python -m research_rag evaluate benchmarks/retrieval-validation4.json --lexical
python -m research_rag evaluate benchmarks/retrieval-validation4.json
python -m research_rag evaluate benchmarks/retrieval-holdout.json --lexical
python -m research_rag evaluate benchmarks/retrieval-holdout.json
```

## Release evaluations

See the [0.2.0 report](../docs/release-0.2.0.md) for scores, limitations and
reproduction steps. [Corpus C](corpus-c/README.md) is the independent test
set for this release. Keep its questions and labels frozen.

## Corpus B (development and regression testing)

`corpus-b/` holds a second corpus on retrieval-augmented generation and dense
retrieval: 12 arXiv papers fetched by script, plus a student's notes, code
and thesis draft. It comes with a frozen labeled set of 53 questions. The set
was originally independent. It subsequently informed calibration and
development, so later runs are regression checks. See
`corpus-b/README.md` for its rules, checksums and run instructions.

## Public and synthetic benchmarks

Fetch and run the public benchmarks without writing labels:

```powershell
python -m research_rag benchmark scifact
python -m research_rag benchmark litqa2
```

SciFact is evaluated on its official development claims and abstract corpus. It
reports evidence retrieval recall and MRR, excluding claims without annotated
evidence. The dataset is licensed CC BY-NC 2.0. LitQA2 downloads the public
LAB-Bench split (pinned repository commit, CC BY-SA 4.0) and measures recall
only for questions whose source DOI exists in the configured local collection.
It reports collection coverage separately; missing papers do not count as
retrieval failures. Five public LitQA2 rows use `ideal: "null"` and have no
key passage; they are reported separately and excluded from retrieval recall.
This LitQA2 mode does not score answer correctness or abstention.
Downloaded artifacts and dataset provenance are cached under
`.research-rag/benchmarks/` and are not committed.

Generate a local synthetic QA set from the current Ollama index, then score
answer retrieval/citations with the existing evaluator:

```powershell
python -m research_rag benchmark generate-local --limit 100
python -m research_rag evaluate .research-rag/benchmarks/local-synthetic.json --answers
```

The generator stores each question with its answer, exact supporting quote,
source reference, and model name. It rejects cases whose quote is absent from
the indexed passage and requires the short answer to appear verbatim inside
the quote. These checks remove some bad generated examples, but do not replace human validation:
this is an **unreviewed synthetic diagnostic set**, not an independent holdout.
Keep it separate from `retrieval-holdout.json` and do not tune the product and
then report the synthetic score as an unbiased generalization result.

`evaluate --answers` now reports answer-phrase match, citation structure,
citation-to-source match, exact evidence-phrase support, and abstention
accuracy as separate metrics, alongside the per-question errors. Phrase and
evidence checks are exact normalized text checks; they do not judge semantic
equivalence or prove that a cited passage entails a claim. Read them as
diagnostics, not as a substitute for expert review.

Both public benchmark commands support `--json`, `--limit`, and `--refresh`.
The SciFact command currently measures the lexical BM25 baseline over its
official abstract corpus; LitQA2 uses the configured local search path and
therefore may use the hybrid local index when configured with Ollama.

SciFact can also run an end-to-end verdict-and-citation diagnostic with the
configured Ollama model:

```powershell
python -m research_rag benchmark scifact --answers --json
```

This runs all 300 development claims by default, using BM25 top-5 over the
5,183 official abstracts. `--max-cases N` and `--skip-cases N` choose a
deterministic, verdict-stratified slice; `--rerun-answers` ignores the saved
per-case cache. It reports retrieval evidence recall/MRR separately from
verdict accuracy, per-class precision/recall/F1, abstention, and citation
quality. This is a biomedical claim-verification stress test, not a measure of
open-ended answer quality across research fields. Keep model, prompt, and
dataset slices recorded together when comparing runs; do not treat a tuned
slice as an independent score.

## SciFact answer diagnostics (2026-12-10)

With `qwen2.5:7b`, BM25 top-5 over the 5,183 abstracts, and the original
whole-claim verdict prompt, a deterministic 270-case slice reached 42.6%
accuracy and 0.291 macro-F1. Gold evidence was present in the top five for
85.7% of answerable claims, but the model produced selectable evidence for
only 9.5% of them. A per-abstract relation prompt raised the same-slice score
to 50.7% accuracy and 0.467 macro-F1, and answerable citation recall to 48.2%;
however, it cited at least one paper on 52.0% of claims with no annotated
evidence. The increased coverage came with too many false citations to accept
as a safe default.

A stricter prompt was then tried on a separate, stratified 30-case development
slice: accuracy 60.0%, macro-F1 0.593, citation precision 100%, and false
citation rate 30.0% on its ten no-evidence claims. This is too small and was
used to adjust the prompt, so it is tuning data, not an independent result.
The stricter prompt is now the runner's default. Re-run the 270-case slice
with the current prompt before drawing a product-level conclusion. These are
SciFact verification diagnostics; the runner does not execute the product's
full answer and second-stage citation-audit pipeline.

For a stratified, smaller run through the product's actual `LocalResearch.ask`
path, including its similarity screen and second-stage citation audit, use:

```powershell
python -m research_rag benchmark scifact --product-answers --max-cases 30 --json
python -m research_rag benchmark scifact --split train --product-answers --max-cases 90 --json
```

On 2026-12-10, this run retrieved an annotated evidence paper in the top five
for all 20 answerable claims. Citation precision against the annotated source
was 100%, citation recall 45%, and the false-citation rate on the ten
no-evidence claims was 20%. The evaluator could assign a verdict in 63.3% of
cases; the model often answered in free-form Spanish instead of the requested
label. Therefore the 26.7% exact verdict accuracy and 0.184 macro-F1 are
diagnostic lower bounds, not a fair semantic answer-quality score. The result
does show that the full app's audit reduces false citations versus the direct
per-abstract QA run, but it still abstains too often and emits unsupported
citations on some unanswerable cases.

## First external baseline

On 2026-12-10, the prepared BM25 index over the official SciFact corpus of
5,183 abstracts reached recall@5 **164/188 (87.2%)** and MRR **0.774** on the
development claims with annotated evidence. The other 112 of 300 dev claims
have no evidence labels and are excluded from these retrieval metrics. This
baseline is for the benchmark's abstract retrieval task; it is not a score for
the configured personal library or generated answers. The downloaded archive
SHA-256 is recorded in `.research-rag/benchmarks/scifact-source.json`.

`--lexical` measures BM25-only retrieval. Without it, a configured local Ollama
index uses vector and lexical rank fusion.

## Independent holdout result

Run on 2026-12-10 with `--limit 3` against the configured research corpus:

| Retrieval mode | Cases passed | Recall@3 | MRR | Abstention false-positive rate | Forbidden sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 only | 15/15 | 1.0000 | 0.9028 | 0/3 | 0 |
| Vector + BM25 (RRF) | 15/15 | 1.0000 | 0.9444 | 0/3 | 0 |

The holdout contains 12 answerable cases and 3 unanswerable cases. It includes
English and Spanish prompts, code and paper lookups, two multi-reference cases
(one spanning source types), a related-work exclusion and invented
entities/metrics. Scores are one run on
this corpus and should not be read as a general benchmark across collections.

## Structured claim verification (2026-12-10)

The product recognizes prompts such as `Contrasta esta afirmación: ...` and
returns a structured verdict plus exact source passages labeled `SUPPORTS` or
`CONTRADICTS`. The verdict is derived only after a second audit accepts the
quoted passages; otherwise it returns `INSUFFICIENT_EVIDENCE`. Verification
uses the three highest-ranked passages to reduce noise from marginal results.

On one 30-case stratified slice with 13 SUPPORT, 4 CONTRADICT, and 13
NOT_ENOUGH_INFO claims, top-3 verification reached 73.3% accuracy and 0.715
macro-F1. BM25 evidence recall was 82.4%; abstention accuracy was 92.3%;
answerable citation recall 47.1%; citation precision 80.0%; and the false
citation rate on no-evidence claims was 7.7%. Top-5 on the same slice had
identical accuracy, 0.696 macro-F1, 15.4% false citations, and 75% citation
precision. This is a promising small-sample tradeoff, not a general result;
the slice contains only four contradiction cases.

Earlier product-mode benchmark runs reported an incorrect retrieval limit: the
product passed more passages to the model than the `--limit` value indicated.
Those measurements are discarded. The corrected runner caps context at three
and reports the effective retrieval limit. Use a fresh stratified slice for
the next evaluation:

```powershell
python -m research_rag benchmark scifact --product-answers --max-cases 30 --json
```

The benchmark uses a biomedical verification task; it does not establish
quality across other fields. Continue collecting independent claims and
inspect per-case citations before treating this feature as reliable.

On 90 labeled claims from SciFact's separate train split (30 per verdict), the
corrected top-3 product route reached 55.6% accuracy and 0.541 macro-F1.
Retrieval evidence recall was 88.3%; abstention accuracy 86.7%; citation recall
35.0%; citation precision 85.2%; and false citations on unanswerable claims
13.3%. Contradiction recall was 26.7% (8/30), even though BM25 retrieved a gold
paper for 27/30 contradictory claims. Thus answer-side relation judgment and
coverage remain the largest measured weaknesses. This split was not used in
prompt iteration, but it is the benchmark's training split, not a held-out test
set; treat it as a new development evaluation, not a final generalization score.

After requiring the cited passage to cover every material part of the claim and
to report outcomes rather than only methods, a later 90-case train-split sample
(again 30 per verdict) scored 55.6% accuracy, 0.534 macro-F1, 96.7% abstention
accuracy, and a 3.3% false-citation rate. Answerable citation recall was 30.0%
and contradiction recall 26.7%. Across two strict-prompt 90-case batches,
aggregate accuracy was 55.6%, macro-F1 0.533, abstention accuracy 96.7%,
answerable citation recall 33.3%, citation precision 87.0%, and false-citation
rate 3.3%. This favors cautious answers, but misses about two thirds of
answerable claims and contradictions.

On a further paired set of 90 claims, the strict prompt had 63.3% accuracy with
both top-3 and top-5. Top-5 increased retrieval evidence recall from 78.9% to
89.5%, with the same 45.6% answerable citation recall; citation precision was
86.7% at top-3 and 83.9% at top-5. Top-3 remains the default because it gave
slightly higher citation precision with less context. All these train-split
experiments are development evidence, not an independent test benchmark.

A separate disjoint 30-case slice from SciFact dev (`--skip-cases 30`) was run
through the current product route on 2026-12-10, with 10 cases per verdict.
It reached 70.0% accuracy and 0.680 macro-F1; evidence recall@3 was 85.0%,
abstention accuracy 100%, answerable citation recall 50.0%, citation precision
78.6%, and false citations on unanswerable claims 0%. Contradiction recall was
30.0% (3/10), so polarity judgments remain weak despite the perfect abstention
rate. This slice is separate from the train claims used for prompt iteration,
but it is still a small sample from one biomedical benchmark.

`--skip-cases` skips positions in a deterministic round-robin label ordering.
Once the smallest label group is exhausted, later slices can be imbalanced;
always inspect the reported `per_class.count` before describing a run as
balanced. For example, a train slice at offset 540 contained 15 SUPPORT, 15
NOT_ENOUGH_INFO, and no CONTRADICT cases, so it is excluded from balanced
comparison claims.


### Abstention calibration

`research-rag evaluate benchmarks/retrieval-dev.json > evaluation-dev.json` records
retrieval signals and selective-prediction metrics. AURC is the empirical mean
prefix risk, grouping equal confidence scores; risk counts an accepted query as
wrong when its labeled retrieval fails, including unanswerable queries. The
coverage table shows retained fraction, risk, and recall over answerable cases.
Risk at 80% and 90% uses the first attainable coverage at or above the target.
Only cases with a confidence score enter these curves; the scored and total counts
are reported. Without a fitted model, reranker score, then dense similarity,
is used as the available ranking signal. Abstention precision, recall and F1
use unanswerability as the positive class and the actual final retrieval decision.
For `--answers`, the same metrics use `no_evidence`, and citation false-positive
rate is the fraction of unanswerable cases with returned citations or evidence;
it does not assess semantic citation entailment.

Fit on development data only, pairing output with the original labeled file:

```sh
python scripts/calibrate_abstention.py --dataset benchmarks/retrieval-dev.json evaluation-dev.json --max-fpr 0.1
```

The script verifies the dataset path and labels, uses deterministic stratified
out-of-fold predictions to choose an empirical false-positive-rate threshold,
and prints TOML for the optional `[retrieval.abstain_model]` configuration.
It refuses frozen holdout paths. Keep the output and its source dataset together:
the script cannot authenticate the provenance of an arbitrary copied JSON file.
The out-of-fold FPR is an estimate, not a guarantee for the final refit or a new
corpus. The model uses zero for unavailable signals. With no model configured,
the legacy anchor filter and reranker floor remain active. With a model, fuzzy
anchor coverage is a feature and specific unmatched names/codes still reject.
Evaluate on frozen holdouts only after configuration is fixed; never tune on them.
