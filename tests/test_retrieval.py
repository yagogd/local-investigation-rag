from research_rag.evaluation import evaluate_answers, evaluate_retrieval
from research_rag.models import SourceType
from research_rag.normalize import build_document
from research_rag.retrieval import search_documents, search_index_passages


def test_search_returns_matching_passage_and_provenance():
    doc = build_document(
        source_type=SourceType.ZOTERO,
        source_key="PILOT001",
        title="Synthetic pilot study",
        body=("General background. " * 200) + "La evaluaci\u00f3n fij\u00f3 la semilla 2718.",
        metadata={"coverage": "full_text"},
    )
    match, = search_documents([doc], '\u00bfEvaluaci\u00f3n "2718"?')
    assert match["reference"] == "zotero:PILOT001"
    assert match["coverage"] == "full_text"
    assert match["word_offset"] > 1
    assert "semilla 2718" in match["excerpt"]
    assert search_documents([doc], "zqxv98152") == []
    assert search_documents([doc], "What seed did sample zqxv98152 use?") == []


def test_lexical_local_index_search_finds_exact_cross_source_artifacts():
    passages = [
        {"reference": "code:memoria.tex", "title": "Evaluation", "coverage": None,
         "word_offset": 1, "text": "The synthetic classifier achieved 80% accuracy."},
        {"reference": "zotero:paper", "title": "ADWIN paper", "coverage": "full_text",
         "word_offset": 1, "text": "ADWIN detects the rate of change in data streams."},
    ]

    matches = search_index_passages(passages, "synthetic classifier 80%", limit=2)

    assert matches[0]["reference"] == "code:memoria.tex"
    assert "80%" in matches[0]["excerpt"]
    assert search_index_passages(passages, "What is the result for sample zqxv98152?", limit=2) == []


def test_bm25_expands_cross_language_queries_and_uses_item_authors():
    papers = [
        build_document(
            source_type=SourceType.ZOTERO, source_key="ADWIN0001",
            title="Adaptive Parameter-free Learning from Evolving Data Streams",
            body="Our method requires no guess about how fast or how often the stream will change.",
            metadata={"authors": ["Albert Bifet", "Ricard Gavalda"], "coverage": "full_text"},
        ),
        build_document(
            source_type=SourceType.ZOTERO, source_key="SURVEY001",
            title="A survey on concept drift adaptation",
            body="Bifet and Gavalda are cited as related work on adaptive windows.",
            metadata={"coverage": "full_text"},
        ),
    ]

    matches = search_documents(
        papers,
        "Which article by Bifet and Gavalda says the stream change rate need not be known?",
        limit=3,
    )

    assert matches[0]["reference"] == "zotero:ADWIN0001"


def test_bm25_fuses_code_and_paper_clauses_without_losing_source_coverage():
    documents = [
        build_document(
            source_type=SourceType.CODE, source_key="memoria.tex", title="memoria.tex",
            body="The synthetic classifier achieved 80% accuracy. The seed was 2718.",
        ),
        build_document(
            source_type=SourceType.CODE, source_key="evaluacion.py", title="evaluacion.py",
            body="The evaluation script orders examples and calculates synthetic accuracy.",
        ),
        build_document(
            source_type=SourceType.ZOTERO, source_key="ADWIN0001",
            title="Adaptive Parameter-free Learning from Evolving Data Streams",
            body="Bifet and Gavalda introduce ADWIN, which detects stream change without knowing its rate.",
            metadata={"authors": ["Albert Bifet", "Ricard Gavalda"], "coverage": "full_text"},
        ),
    ]

    matches = search_documents(
        documents,
        "Relaciona el 80% del código con el resultado de ADWIN en el paper de Bifet y Gavalda",
        limit=3,
    )

    assert {match["reference"] for match in matches} == {
        "code:memoria.tex", "zotero:ADWIN0001",
    }


def test_bm25_abstains_when_named_metric_or_entity_is_missing():
    documents = [
        build_document(
            source_type=SourceType.NOTES, source_key="metrics.md", title="Metrics",
            body="The synthetic classifier reached 80% accuracy.",
        ),
    ]

    assert search_documents(
        documents, "What AUROC did the model obtain for dataset Ganymede?", limit=3,
    ) == []


def test_debug_trace_shows_scores_and_why_candidates_were_dropped():
    documents = [
        build_document(source_type=SourceType.CODE, source_key="report.py",
                       title="Evaluation report",
                       body="The synthetic classifier reached 80% accuracy."),
        build_document(source_type=SourceType.NOTES, source_key="background.md",
                       title="Background", body="General notes about evaluation and accuracy."),
    ]
    report = search_documents(documents, "Which Python file reports synthetic accuracy?",
                              limit=1, debug=True)
    assert report["results"][0]["reference"] == "code:report.py"
    assert report["trace"][0]["bm25_score"] > 0
    assert report["trace"][0]["selected"] is True
    assert all("reason" in item for item in report["trace"])


def test_compound_query_reserves_results_for_each_requested_source_type():
    documents = [
        build_document(source_type=SourceType.CODE, source_key="run.py", title="run.py",
                       body="The script computes synthetic accuracy."),
        build_document(source_type=SourceType.ZOTERO, source_key="LIMITS01",
                       title="Limitations of Basic Drift Tests",
                       body="The webpage describes limitations of statistical tests."),
    ]
    matches = search_documents(
        documents,
        "Find the webpage about test limitations and the script that computes accuracy.",
        limit=2,
    )
    assert {row["reference"] for row in matches} == {"code:run.py", "zotero:LIMITS01"}


def test_named_metric_and_entity_anchors_prevent_lexical_false_positives():
    passages = [{
        "reference": "zotero:GUIDE0001", "title": "Evaluation guide", "coverage": "full_text",
        "word_offset": 1, "text": "The guide reports accuracy and F1 for the model.",
    }]
    assert search_index_passages(
        passages, "What AUROC did the model get on Ganymede?", limit=3,
    ) == []
    assert search_index_passages(
        passages, "What F1 did the model get?", limit=3,
    )[0]["reference"] == "zotero:GUIDE0001"


def test_exact_numeric_evidence_outranks_related_documents():
    passages = [
        {"reference": "notes:aging.md", "title": "Model aging", "coverage": None,
         "word_offset": 1, "text": "91% of models degrade over time."},
        {"reference": "notes:drift.md", "title": "Data drift", "coverage": None,
         "word_offset": 1, "text": "Models may degrade over time after data drift."},
    ]
    result = search_index_passages(passages, "Which note reports that 91% of models degrade over time?", limit=2)
    assert result[0]["reference"] == "notes:aging.md"
    assert result[0]["numeric_overlap"] == 1.0


def test_named_method_must_be_present_in_each_returned_source():
    documents = [
        build_document(source_type=SourceType.ZOTERO, source_key="METHOD01",
                       title="Drift Detection Strategies",
                       body="DDM monitors the binomial error rate."),
        build_document(source_type=SourceType.ZOTERO, source_key="RELATED01",
                       title="A survey on concept drift adaptation",
                       body="This paper discusses adaptation methods and stream changes."),
    ]
    result = search_documents(documents, "Which paper presents DDM as a drift detector?", limit=5)
    assert [row["reference"] for row in result] == ["zotero:METHOD01"]


def test_evaluation_counts_reference_hits_and_false_matches():
    doc = build_document(
        source_type=SourceType.NOTES,
        source_key="protocol.md",
        title="Protocol",
        body="Use seed 2718.",
    )
    cases = [
        {"query": "seed 2718", "expected_references": ["notes:protocol.md"]},
        {"query": "invented seed zqxv98152", "expected_references": []},
    ]
    report = evaluate_retrieval(lambda query: search_documents([doc], query, limit=3), cases, limit=3)
    assert report["hits"] == 1
    assert report["false_matches"] == 0
    assert report["cases"][0]["first_relevant_rank"] == 1


def test_retrieval_evaluation_can_require_all_cross_source_references():
    cases = [{
        "query": "relate code and paper",
        "expected_references": ["code:experiment.py", "zotero:paper"],
        "require_all_references": True,
    }]
    partial = [{"reference": "code:experiment.py"}]
    report = evaluate_retrieval(lambda _: partial, cases, limit=5)
    assert report["hits"] == 0
    assert report["cases"][0]["missing_references"] == ["zotero:paper"]
    complete = partial + [{"reference": "zotero:paper"}]
    assert evaluate_retrieval(lambda _: complete, cases, limit=5)["hits"] == 1


def test_evaluations_can_fail_when_irrelevant_sources_are_returned():
    retrieval_case = [{
        "query": "data drift",
        "expected_references": ["zotero:data-drift"],
        "forbidden_references": ["zotero:concept-drift"],
    }]
    retrieval = evaluate_retrieval(
        lambda _: [{"reference": "zotero:data-drift"}, {"reference": "zotero:concept-drift"}],
        retrieval_case, limit=5,
    )
    assert retrieval["cases"][0]["passed"] is False
    assert retrieval["cases"][0]["unexpected_references"] == ["zotero:concept-drift"]

    answer_case = [{
        "query": "data drift",
        "expected_references": ["zotero:data-drift"],
        "forbidden_references": ["zotero:concept-drift"],
        "expected_phrases": ["supported"],
    }]
    answer = {
        "status": "retrieved", "answer": "supported",
        "evidence": [
            {"reference": "zotero:data-drift"},
            {"reference": "zotero:concept-drift"},
        ],
        "claims": [],
    }
    report = evaluate_answers(lambda _: answer, answer_case)
    assert report["cases"][0]["passed"] is False
    assert report["cases"][0]["unexpected_references"] == ["zotero:concept-drift"]


def test_answer_evaluation_checks_content_citation_and_abstention():
    cases = [
        {"query": "accuracy", "expected_references": ["code:report.tex"], "expected_phrases": ["80%"]},
        {"query": "AUROC", "expected_references": []},
    ]
    valid = {"answer": r"The accuracy was 80\%.", "status": "retrieved",
             "evidence": [{"reference": "code:report.tex"}],
             "claims": [{"kind": "fact", "citation": 1}]}
    withheld = {"answer": None, "status": "no_evidence", "evidence": []}
    report = evaluate_answers(lambda question: valid if question == "accuracy" else withheld, cases)
    assert report["passed"] == 2
    assert report["metrics"]["answer_phrase_match_rate"] == 1.0
    assert report["metrics"]["citation_structure_validity"] == 1.0
    assert report["metrics"]["abstention_accuracy"] == 1.0
    invalid = {**valid, "evidence": [{"reference": "notes:unrelated.md"}]}
    report = evaluate_answers(lambda question: invalid, cases)
    assert report["passed"] == 0
    assert report["metrics"]["citation_source_match"] == 0.0


def test_answer_evaluation_checks_that_source_excerpts_support_required_terms():
    cases = [{
        "query": "Which five methods?",
        "expected_references": ["zotero:RL7G284K"],
        "require_all_references": True,
        "expected_phrases": ["Kolmogorov-Smirnov", "Wasserstein"],
        "expected_evidence_phrases": {
            "zotero:RL7G284K": ["Kolmogorov-Smirnov", "Wasserstein"],
        },
    }]
    answer = {
        "status": "retrieved",
        "answer": "The article compares Kolmogorov-Smirnov and Wasserstein.",
        "evidence": [{
            "reference": "zotero:RL7G284K",
            "excerpt": "Kolmogorov-Smirnov is compared.",
        }],
        "claims": [{"kind": "fact", "citation": 1}],
    }

    report = evaluate_answers(lambda _: answer, cases)

    assert report["cases"][0]["passed"] is False
    assert report["cases"][0]["missing_evidence_phrases"] == [
        "zotero:RL7G284K: Wasserstein",
    ]


def test_answer_evaluation_treats_typographic_dashes_as_equivalent():
    case = {
        "query": "What is named?",
        "expected_references": ["zotero:guide"],
        "expected_phrases": ["Jensen-Shannon"],
    }
    answer = {
        "status": "retrieved",
        "answer": "Jensen–Shannon is named.",
        "evidence": [{"reference": "zotero:guide", "excerpt": "Jensen Shannon"}],
        "claims": [{"kind": "fact", "citation": 1}],
    }

    report = evaluate_answers(lambda _: answer, [case])

    assert report["cases"][0]["passed"]


def test_answer_evaluation_checks_each_claim_cites_its_expected_source():
    cases = [{
        "query": "Which source supports Wasserstein?",
        "expected_references": ["notes:drift.md", "zotero:guide"],
        "expected_phrases": ["Wasserstein"],
        "expected_claim_citations": {"Wasserstein": "zotero:guide"},
    }]
    evidence = [
        {"reference": "notes:drift.md", "excerpt": "Wasserstein detects drift."},
        {"reference": "zotero:guide", "excerpt": "Wasserstein distance is used."},
    ]
    answer = {
        "status": "retrieved", "answer": "Wasserstein detects drift. [1]",
        "evidence": evidence,
        "claims": [{"kind": "fact", "statement": "Wasserstein detects drift.", "citation": 1}],
    }

    report = evaluate_answers(lambda _: answer, cases)

    assert report["cases"][0]["passed"] is False
    assert report["cases"][0]["missing_claim_citations"] == ["Wasserstein -> zotero:guide"]

    answer["claims"][0]["citation"] = 2
    report = evaluate_answers(lambda _: answer, cases)
    assert report["cases"][0]["passed"] is True


def test_answer_evaluation_marks_malformed_claims_as_failure_without_crashing():
    cases = [{"query": "accuracy", "expected_references": ["code:report.tex"],
              "expected_phrases": ["80%"]}]
    malformed = {
        "status": "retrieved", "answer": "The accuracy was 80%.",
        "evidence": {"reference": "code:report.tex"}, "claims": "no citations",
    }

    report = evaluate_answers(lambda _: malformed, cases)

    assert report["cases"][0]["passed"] is False


def test_answer_evaluation_can_require_cross_source_citations_and_proposal_kind():
    cases = [{
        "query": "Propose code based on the paper and current experiment.",
        "expected_references": ["code:evaluacion.py", "zotero:paper"],
        "require_all_references": True,
        "requires_code": True,
        "expected_phrases": ["ADWIN", "propuesta"],
        "required_claim_kinds": ["proposal"],
    }]
    valid = {
        "status": "retrieved",
        "answer": "Propuesta: integrar ADWIN.",
        "evidence": [
            {"reference": "code:evaluacion.py"},
            {"reference": "zotero:paper"},
        ],
        "claims": [
            {"kind": "proposal", "citation": 1, "code": "detector = ADWIN()"},
            {"kind": "proposal", "citation": 2, "code": "detector.update(error)"},
        ],
    }

    assert evaluate_answers(lambda _: valid, cases)["passed"] == 1
    missing_paper = {**valid, "evidence": valid["evidence"][:1], "claims": valid["claims"][:1]}
    report = evaluate_answers(lambda _: missing_paper, cases)
    assert report["passed"] == 0
    assert report["cases"][0]["missing_references"] == ["zotero:paper"]
    no_code = {**valid, "claims": [{"kind": "proposal", "citation": 1}]}
    report = evaluate_answers(lambda _: no_code, cases)
    assert report["passed"] == 0
    assert report["cases"][0]["missing_code"] is True


def test_requested_types_detects_the_users_own_project_artifacts():
    from research_rag.retrieval import _requested_types

    assert "code" in _requested_types("Mi función make_pairs recorta texto, ¿de qué artículo sale?")
    assert {"code", "notes"} <= _requested_types("Where in my project is the learning rate set?")
    assert "code" in _requested_types("¿Coincide la nota con el fichero results.json?")
    assert {"code", "notes"} <= _requested_types("My thesis draft says X. Does the paper agree?")
    # A theory question that merely uses the word "function" is not about the user's code.
    assert "code" not in _requested_types("¿Qué función de pérdida usa el recuperador denso?")
    assert "code" not in _requested_types("Which loss function does the paper optimize?")
