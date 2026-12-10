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

The product now recognizes prompts such as `Contrasta esta afirmación: ...` and
returns a structured verdict plus source passages labeled `SUPPORTS` or
`CONTRADICTS`. The verdict is derived only after a second audit accepts the
exact quoted passages; otherwise the result is `INSUFFICIENT_EVIDENCE`.

On the next 60 stratified claims, before adding polarity examples, Qwen2.5 7B
reached 60.0% accuracy and 0.562 macro-F1. Retrieval evidence recall was
87.5%, abstention accuracy 80%, answerable citation recall 50%, citation
precision 64.5%, and false citations on no-evidence claims 20%. A further
unseen 30-case slice with explicit polarity examples reached 56.7% accuracy
and 0.461 macro-F1; contradiction recall was 0/10. The extra examples did not
fix direction-of-effect reasoning, so the score was not an improvement.

An alternative run with the installed `deepseek-r1:14b` model on 30 further
claims abstained on all answerable cases (0% citation recall, 100% abstention
accuracy on no-evidence cases). It is not a suitable default for this task in
the current configuration. The 7B model remains configured.

Inspect per-case evidence with:

```powershell
python -m research_rag benchmark scifact --product-answers --skip-cases 30 --max-cases 30 --json
```

These are small, sequential development slices, not an independent final
benchmark. They show that structured evidence and the second audit help expose
failures, but neither answer correctness nor citation fidelity is solved yet.
