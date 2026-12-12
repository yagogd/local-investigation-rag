"""Bounded multi-paper research using the existing retrieval and answer audit."""
from __future__ import annotations

import copy
import hashlib
import json
import re

from research_rag.backends.base import BackendError
from research_rag.retrieval import PAPER_SOURCE_TYPES
from research_rag.text import quote_in
from research_rag.nli import NullNliScorer
from research_rag.thesis import _split_sentences

_RESULTS_ASPECT = re.compile(
    r"\b(?:results?|performance|accuracy|effectiveness|efficiency|latency|metrics?|evaluat\w*|"
    r"resultados?|rendimiento|precisi[oó]n|eficacia|eficiencia|latencia|m[eé]tricas?)\b", re.I,
)
_LIMITS_ASPECT = re.compile(r"\b(?:limitations?|weakness\w*|drawbacks?|limitaci[oó]n\w*|debilidad\w*)\b", re.I)
# Only sentences where authors speak about their own shortcomings.
_STATED_LIMITATION = re.compile(
    r"\b(?:limitations? of (?:our|this)|(?:one|a|the main) limitation|our (?:approach|method|model|study|work)"
    r" (?:is limited|cannot|does not|fails)|we (?:did not|do not (?:evaluate|study|consider|address))|"
    r"we only (?:evaluate\w*|consider\w*|stud\w*)|(?:left|leave\b[^.]{0,60}?) (?:for|to|as) future work|"
    r"limitaci[oó]n(?:es)? de (?:este|nuestro)|queda como trabajo futuro)", re.I,
)
_DISAGREEMENT_SCHEMA = {"type": "object", "properties": {"pairs": {"type": "array", "maxItems": 4, "items": {
    "type": "object", "properties": {"first": {"type": "integer"}, "second": {"type": "integer"},
    "about": {"type": "string"}}, "required": ["first", "second", "about"]}}}, "required": ["pairs"]}

_PLAN = {"type": "object", "properties": {
    "entities": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "object", "properties": {"name": {"type": "string"}, "aliases": {"type": "array", "items": {"type": "string"}}}, "required": ["name", "aliases"]}]}},
    "aspects": {"type": "array", "minItems": 2, "maxItems": 5,
        "items": {"type": "object", "properties": {"name": {"type": "string"},
        "question": {"type": "string"}}, "required": ["name", "question"]}}},
    "required": ["entities", "aspects"]}


def _mentions(text, entity):
    return bool(re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", text or "", re.I))


def _own_paper(hit, entity):
    aliases = hit.get("aliases") or []
    if isinstance(aliases, str):
        aliases = [aliases]
    if any(_mentions(value, entity) for value in [hit.get("title", ""), *aliases]):
        return True
    title_words = re.findall(r"\b[A-Za-z]+\b", hit.get("title") or "")
    if len(entity) >= 2 and entity.isupper() and any(
        "".join(word[0] for word in title_words[i:i + len(entity)]).upper() == entity
        for i in range(len(title_words) - len(entity) + 1)
    ):
        return True
    text = " ".join(str(hit.get(key) or "") for key in ("abstract", "excerpt", "text"))
    return bool(re.search(r"\b(?:we|this paper)\s+(?:propose|introduce|present|develop)\s+(?:a\s+|the\s+)?" + re.escape(entity) + r"(?!\w)|(?<!\w)" + re.escape(entity) + r"\s*,\s*(?:a|an|our)\s+", text, re.I))



def _aspect_queries(entity, name, question):
    """Keep the planner query and add bounded lexical variants for known aspects."""
    base = f"{entity} {name} {question}" if entity else question
    queries = [base]
    if re.search(r"\bsupervis(?:ion|ed|ing)\b", f"{name} {question}", re.I):
        queries.extend(("training data", "trained on", "labeled pairs", "unsupervised", "annotated", "training triples"))
    if re.search(r"\b(?:scor\w*|similarity|architecture)\b", f"{name} {question}", re.I):
        queries.extend(("relevance score similarity", "late interaction maximum similarity", "dot product similarity"))
    if re.search(r"\bnegativ(?:e|es)\b", f"{name} {question}", re.I):
        queries.extend(("negative examples", "hard negatives", "in-batch", "contrastive"))
    if _RESULTS_ASPECT.search(f"{name} {question}"):
        queries.extend(("Table results comparison", "experiments results improvement over baselines"))
    if _LIMITS_ASPECT.search(f"{name} {question}"):
        queries.extend(("limitations of our approach", "future work we did not evaluate"))
    return list(dict.fromkeys(queries))

def _substantive_quote(quote, hit):
    words = re.findall(r"\b[\w]+(?:['?-][\w]+)?\b", quote)
    normalized = lambda value: " ".join(re.findall(r"\w+", str(value or "").casefold()))
    if normalized(quote) in {normalized(hit.get("title")), normalized(hit.get("section"))}:
        return False
    # Table rows carry the experimental results but have no verb.
    if len(words) >= 4 and len(re.findall(r"(?<![\w.])\d+\.\d+|(?<![\w.])\d{2,}", quote)) >= 3:
        return True
    return len(words) >= 8 or any(re.search(r"(?:ed|ize|ise|ates|ifies)$", word, re.I) or
               word.casefold() in {"is", "are", "was", "were", "be", "been", "has", "have", "had", "do", "does", "did", "use", "uses", "train", "trains", "learn", "learns", "score", "scores", "compute", "computes", "provide", "provides", "propose", "proposes", "show", "shows"}
               for word in words)



def _label(value):
    return " ".join(re.findall(r"\w+", str(value or "").casefold()))



def _entity_label(value):
    return "".join(re.findall(r"\w+", str(value or "").casefold()))


def _section_rank(hit, aspect):
    if _RESULTS_ASPECT.search(aspect):
        section = str(hit.get("section") or "").casefold()
        found = re.search(r"\b(experiment\w*|evaluation|results|ablation)\b", section)
        return 0 if found or re.search(r"\btable\s+\d", str(hit.get("excerpt", "")), re.I) else 1
    if not re.search(r"\b(?:supervis\w*|scor\w*|similarity|architecture)\b", aspect, re.I):
        return 0
    section = str(hit.get("section") or "").casefold()
    if re.search(r"\b(experiment\w*|evaluation|implementation|results|ablation)\b", section):
        return 2
    if re.search(r"\b(method\w*|model|training|architecture|approach|retriever)\b", section):
        return 0
    return 1


def _context_hits(hits, aspects, cap):
    # Allocate space across aspects before taking more passages for any one.
    queues = [sorted((h for h in hits if question in h["sub_questions"]),
                     key=lambda h: _section_rank(h, name + " " + question))
              for name, question in aspects]
    selected = []
    while queues and len(selected) < cap:
        next_queues = []
        for queue in queues:
            while queue and queue[0] in selected:
                queue.pop(0)
            if queue and len(selected) < cap:
                selected.append(queue.pop(0))
            if queue:
                next_queues.append(queue)
        queues = next_queues
    return selected

def _source_quote(quote, source):
    """Return the actual source span, allowing PDF extraction artifacts."""
    if quote in source:
        return quote
    if not quote_in(quote, source):
        return None
    starts = [m.start() for m in re.finditer(r"\S+", source)]
    ends = [m.end() for m in re.finditer(r"\S+", source)]
    for start in reversed(starts):
        for end in ends:
            if end <= start:
                continue
            if end - start > len(quote) * 2 + 40:
                break
            if quote_in(quote, source[start:end]):
                return source[start:end]
    return None


def _extend_sentence(quote, source):
    """Expand a lowercase-initial fragment to available sentence boundaries."""
    if not quote or not quote[0].islower():
        return quote
    start = source.find(quote)
    if start < 0:
        return quote
    end = start + len(quote)
    before = list(re.finditer(r"[.!?](?=\s|$)", source[:start]))
    start = before[-1].end() if before else 0
    after = re.search(r"[.!?](?=\s|$)", source[end:])
    end = end + after.end() if after else len(source)
    return source[start:end].strip()


def _locate_quote(quote, preferred, hits, corpus):
    """Find a literal source span in retrieved hits or adjacent source chunks."""
    ordered = [preferred] + [h for h in hits if h is not preferred]
    for hit in ordered:
        source = hit.get("excerpt", "")
        exact = _source_quote(quote, source)
        if exact is not None:
            return hit, _extend_sentence(exact, source)
    by_ref = {}
    for hit in hits:
        offset = hit.get("word_offset")
        if isinstance(offset, int) and offset >= 0:
            by_ref.setdefault(hit["reference"], []).append(hit)
    for ref, rows in by_ref.items():
        rows.sort(key=lambda h: h["word_offset"])
        known = sorted({r.get("word_offset") for r in corpus
                        if r.get("reference") == ref and isinstance(r.get("word_offset"), int)})
        for left, right in zip(rows, rows[1:]):
            a, b = left["word_offset"], right["word_offset"]
            if b <= a or any(a < x < b for x in known):
                continue
            first, second = left.get("excerpt", ""), right.get("excerpt", "")
            words = list(re.finditer(r"\S+", first))
            distance = b - a
            if distance > len(words):
                continue
            # Offsets identify overlap; require overlapping text to agree before joining.
            overlap = first[words[distance].start():] if distance < len(words) else ""
            if overlap and not second.startswith(overlap):
                continue
            joined = first + (second[len(overlap):] if overlap else " " + second)
            exact = _source_quote(quote, joined)
            if exact is not None and exact not in first and exact not in second:
                return {**left, "excerpt": joined, "end_word_offset": b}, _extend_sentence(exact, joined)
    return None, None


def _response(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
        try:
            return json.loads(text)
        except ValueError:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start:end + 1])
    return {}


class _BudgetExceeded(Exception):
    pass


class _BudgetClient:
    def __init__(self, client, limit):
        self.client, self.limit, self.calls = client, limit, 0

    def chat(self, *args, **kwargs):
        if self.calls >= self.limit:
            raise _BudgetExceeded
        self.calls += 1
        return self.client.chat(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.client, name)


def _stated_limitations(corpus, own_by_entity, per_entity=2):
    """Literal self-reported limitations of each entity's own paper.

    Found by wording, not by a model, so the list is the same on every run.
    """
    found = []
    for entity, reference in own_by_entity.items():
        rows = sorted((r for r in corpus if r.get("reference") == reference),
                      key=lambda r: r.get("word_offset") or 0)
        quotes = []
        for row in rows:
            text = row.get("text") or row.get("excerpt") or ""
            for start, end in _split_sentences(text):
                sentence = text[start:end].strip()
                # Short ones only point back ("we leave this for future work").
                if len(quotes) < per_entity and _STATED_LIMITATION.search(sentence) \
                        and 9 <= len(sentence.split()) <= 90 and sentence not in [q for q, _ in quotes]:
                    quotes.append((sentence, row))
        found.extend({**{k: row.get(k) for k in ("title", "page", "section", "locator")},
                      "entity": entity, "reference": reference, "excerpt": sentence}
                     for sentence, row in quotes)
    return found


def _disagreements(research, budget, question, cells, evidence, shown):
    """Pairs of verified quotes from different papers that may be incompatible."""
    aspects = {n: aspect for (_, aspect), entries in cells.items() for n, _ in entries if n in shown}
    papers = {}
    for n, aspect in aspects.items():
        papers.setdefault(aspect, set()).add(evidence[n - 1]["reference"])
    # Only aspects that two or more papers speak about can disagree.
    numbers = sorted(n for n, aspect in aspects.items() if len(papers[aspect]) > 1)
    if not numbers or budget.calls >= budget.limit:
        return []
    try:
        response = _response(budget.chat(
            getattr(research.config, "generation_audit_model", None) or research.config.generation_model or research.config.chat_model,
            "List pairs of quotes from different papers that report incompatible findings about the same "
            "quantity or property under comparable conditions. Differences in method, dataset or setting "
            "are not disagreements. Usually there are none: return an empty list.",
            json.dumps({"question": question, "quotes": [
                {"id": n, "paper": evidence[n - 1].get("title"), "aspect": aspects[n],
                 "quote": evidence[n - 1]["excerpt"]} for n in numbers]}, ensure_ascii=False),
            _DISAGREEMENT_SCHEMA))
        pairs = response.get("pairs") if isinstance(response, dict) else None
    except (BackendError, ValueError, TypeError, _BudgetExceeded):
        return []
    found, seen = [], set()
    for pair in pairs if isinstance(pairs, list) else []:
        if not isinstance(pair, dict):
            continue
        first, second = pair.get("first"), pair.get("second")
        if type(first) is not int or type(second) is not int or first not in numbers or second not in numbers:
            continue
        key = frozenset((first, second))
        if key in seen or evidence[first - 1]["reference"] == evidence[second - 1]["reference"]:
            continue
        seen.add(key)
        found.append({"citations": [shown[first], shown[second]], "about": str(pair.get("about", ""))[:200]})
    return found


def deep_research(research, question: str) -> dict:
    """Return a paper-by-aspect matrix with exclusively audited literal quotations."""
    worker = copy.copy(research)
    budget = _BudgetClient(research.client, min(12, max(1, research.config.deep_max_llm_calls)))
    worker.client = budget
    entities, aspects, entity_aliases = [], [], {}
    skipped_entities, warnings = [], []
    trace = {"entities": {}, "extractions": [], "audit": {"decisions": []}}
    try:
        model = research.config.generation_model or research.config.chat_model
        prompt = ("Identify all entities explicitly compared (or an empty list), and 2 to 5 aspects "
                  "with a short name and an answerable question. Return JSON.")
        # The same question gets the same entities and aspects on every run, so
        # repeated comparisons differ only in what the evidence supports.
        key = "deep-plan:" + hashlib.sha256(f"{model}\n{prompt}\n{question}".encode()).hexdigest()
        lookup = getattr(research, "_cached_rewrites", None)
        stored = lookup(key) if lookup else None
        plan = _response(stored[0] if stored else budget.chat(model, prompt, question, _PLAN))
        if lookup and not stored and isinstance(plan, dict) and len(plan.get("aspects") or []) > 1:
            research._cache_rewrites(key, [json.dumps(plan, ensure_ascii=False)])
        if isinstance(plan, dict):
            raw_entities = plan.get("entities", [])
            if isinstance(raw_entities, list):
                for item in raw_entities:
                    name = item if isinstance(item, str) else item.get("name") if isinstance(item, dict) else None
                    if not isinstance(name, str) or not name.strip() or not _mentions(question, name.strip()):
                        continue
                    name = name.strip()
                    if name not in entities and name not in skipped_entities:
                        if len(entities) >= 6:
                            skipped_entities.append(name)
                            continue
                        entities.append(name)
                        aliases = item.get("aliases", []) if isinstance(item, dict) else []
                        entity_aliases[name] = [a for a in aliases if isinstance(a, str) and a.strip()] if isinstance(aliases, list) else []
            raw_aspects = plan.get("aspects")
            if isinstance(raw_aspects, list):
                aspects = [(x["name"].strip(), x["question"].strip()) for x in raw_aspects[:5]
                           if isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("question"), str) and x["name"].strip() and x["question"].strip()]
            if not aspects and isinstance(plan.get("questions"), list):
                aspects = [(q.strip(), q.strip()) for q in plan["questions"] if isinstance(q, str) and q.strip()][:5]
    except (BackendError, ValueError, TypeError, _BudgetExceeded):
        warnings.append("Planning failed. Comparison coverage may be incomplete.")
    if skipped_entities:
        warnings.append("Six-entity limit reached. Skipped " + ", ".join(skipped_entities))
    if len(aspects) < 2:
        if not warnings:
            warnings.append("Incomplete comparison plan. Using the original question.")
        aspects = [(question, question)]
    aspects = list(dict.fromkeys(aspects))
    questions = [q for _, q in aspects]

    hits_by_key, refs = {}, {}
    # Resolve against the index before searching, including first-page abstracts.
    scope = getattr(worker, "_scoped_passages", None)
    corpus = scope(question, PAPER_SOURCE_TYPES)[0] if scope else []
    own_by_entity = {}
    for entity in entities:
        ranked_refs = {}
        for row in corpus:
            ref = row.get("reference")
            if not ref:
                continue
            title_match = _mentions(row.get("title", ""), entity)
            title_only = {**row, "text": "", "excerpt": "", "abstract": ""}
            early = row.get("page") is None or row.get("page") <= 3
            strength = 3 if title_match else 2 if _own_paper(title_only, entity) else 1 if early and _own_paper(row, entity) else 0
            if strength:
                ranked_refs[ref] = max(strength, ranked_refs.get(ref, 0))
        if ranked_refs:
            own_by_entity[entity] = sorted(ranked_refs, key=lambda ref: (-ranked_refs[ref], ref))[0]
        ref = own_by_entity.get(entity)
        strength = ranked_refs.get(ref)
        row = next((r for r in corpus if r.get("reference") == ref), {}) if ref else {}
        trace["entities"][entity] = {"own_paper": {"reference": ref, "title": row.get("title") or ref,
            "rule": {3: "title mention", 2: "title alias or acronym", 1: "early passage introduction"}.get(strength, "unresolved")}, "aspects": {}}

    def retrieve(aspect, query, reference=None):
        # Instance-local override restricts hybrid retrieval and reranking together.
        if reference and scope:
            worker._scoped_passages = lambda q, source_type: (
                [row for row in scope(q, source_type)[0] if row.get("reference") == reference], set())
        try:
            hits = worker.retrieve_passages(aspect, limit=3 if reference else 20,
                                           per_reference=3, source_type=PAPER_SOURCE_TYPES,
                                           retrieval_query=query)
        finally:
            if reference and scope:
                del worker._scoped_passages
        selected = []
        for hit in hits:
            ref = hit["reference"]
            key = (ref, hit.get("word_offset"), hit.get("excerpt"))
            if key not in hits_by_key:
                hits_by_key[key] = {**hit, "sub_questions": []}
                refs.setdefault(ref, hit.get("title") or ref)
            stored = hits_by_key[key]
            if aspect not in stored["sub_questions"]:
                stored["sub_questions"].append(aspect)
            selected.append(stored)
        return selected

    grouped, empty_searches = {}, set()
    for entity in entities or [None]:
        merged = []
        for name, aspect in aspects:
            aspect_trace = {"queries": []}
            if entity is not None:
                trace["entities"][entity]["aspects"][name] = aspect_trace
            queries = _aspect_queries(entity, name, aspect)
            own_ref = own_by_entity.get(entity)
            hits = []
            if own_ref:
                for query in queries:
                    found = retrieve(aspect, query, own_ref)
                    hits.extend(found)
                    aspect_trace["queries"].append({"query": query, "scope": "scoped", "reference": own_ref,
                        "passages": [{"id": h.get("id", h.get("passage_id")), "reference": h.get("reference"), "word_offset": h.get("word_offset"), "section": h.get("section")} for h in found]})
            if not hits:
                hits = retrieve(aspect, queries[0])
                aspect_trace["queries"].append({"query": queries[0], "scope": "unscoped", "reference": None,
                    "passages": [{"id": h.get("id", h.get("passage_id")), "reference": h.get("reference"), "word_offset": h.get("word_offset"), "section": h.get("section")} for h in hits]})
            if not hits:
                empty_searches.add((entity, aspect))
            for hit in hits:
                if hit not in merged:
                    merged.append(hit)
        grouped[entity] = merged

    # Without explicit entities, treat each paper as a row and extraction unit.
    if not entities:
        grouped = {ref: [h for h in hits_by_key.values() if h["reference"] == ref]
                   for ref in list(refs)[:6]}
    evidence, cells, pending = [], {}, []
    per_entity_calls = {entity: 0 for entity in grouped}
    remaining = budget.limit - budget.calls
    # Reserve one shared audit call. If all entities cannot receive an extraction,
    # use a single combined extraction containing every entity.
    units = [(entity, hits) for entity, hits in grouped.items() if hits]
    extraction_groups = [[unit] for unit in units] if remaining >= len(units) + 1 else ([units] if units and remaining >= 2 else [])
    extraction_schema = {"type": "object", "properties": {"quotes": {"type": "array", "items": {
        "type": "object", "properties": {"entity": {"type": "string"}, "aspect": {"type": "string"},
        "passage_id": {"type": "integer"}, "quote": {"type": "string"}, "aspect_statement": {"type": "string"}},
        "required": ["entity", "aspect", "passage_id", "quote"]}}}, "required": ["quotes"]}
    for entity, hits in units:
        if not any(entity == e for group in extraction_groups for e, _ in group):
            trace["extractions"].append({"entities": [entity], "fate": "budget"})
    for position, group in enumerate(extraction_groups, 1):
        passage_map, payload = {}, []
        # Bound context fairly across entities in a combined call.
        cap = max(1, 20 // len(group))
        for entity, hits in group:
            own_refs = {own_by_entity[entity]} if entity in own_by_entity else set()
            eligible = [h for h in hits if not entities or h["reference"] in own_refs or _mentions(h.get("excerpt", ""), entity)]
            eligible.sort(key=lambda h: h["reference"] not in own_refs)
            for hit in _context_hits(eligible, aspects, cap):
                pid = len(passage_map) + 1
                passage_map[pid] = (entity, hit, own_refs)
                payload.append({"id": pid, "entity": entity, "title": hit.get("title"), "text": hit.get("excerpt", ""), "aspects": hit.get("sub_questions", [])})
        entry = {"entities": [e for e, _ in group], "passages": [{"id": p["id"], "entity": p["entity"], "title": p["title"], "section": passage_map[p["id"]][1].get("section")} for p in payload], "candidates": []}
        trace["extractions"].append(entry)
        if not payload:
            entry["fate"] = "no eligible passages"
            continue
        try:
            for entity, _ in group:
                per_entity_calls[entity] += 1
            request = (research.config.generation_model or research.config.chat_model,
                "Extract literal quotes answering each aspect for each entity. Use any listed aspect for the entity. Return passage IDs and exact substrings; optionally give an aspect_statement as a concise factual predicate about the entity; omit unsupported aspects.",
                json.dumps({"question": question, "aspects": [{"name": n, "question": q} for n, q in aspects], "passages": payload}, ensure_ascii=False), extraction_schema)
            try:
                response = budget.chat(*request)
            except (BackendError, ValueError):
                # Keep one call for every later entity and one for the audit.
                if budget.limit - budget.calls < len(extraction_groups) - position + 2:
                    raise
                response = budget.chat(*request)
            entry["raw_output"] = (response if isinstance(response, str) else json.dumps(response, ensure_ascii=False, default=str))[:12000]
            response = _response(response)
            candidates = response.get("quotes") if isinstance(response, dict) else None
            if not isinstance(candidates, list):
                raise ValueError("Invalid extraction response")
            entry["parsed_candidates"] = candidates
            if not candidates:
                entry["fate"] = "no parsed candidates"
            for candidate in candidates:
                decision = {"candidate": candidate, "fate": None}
                entry["candidates"].append(decision)
                if not isinstance(candidate, dict):
                    decision["fate"] = "invalid candidate"
                    continue
                pid, quote = candidate.get("passage_id"), candidate.get("quote")
                if isinstance(pid, str) and pid.isdigit():
                    pid = int(pid)
                if type(pid) is not int or pid not in passage_map or not isinstance(quote, str) or not quote.strip():
                    decision["fate"] = "invalid passage id or quote"
                    continue
                entity, hit, own_refs = passage_map[pid]
                aspect = next((q for n, q in aspects if _label(candidate.get("aspect")) in (_label(n), _label(q)) and _label(candidate.get("aspect"))), None)
                labels = {_entity_label(entity), *(_entity_label(alias) for alias in entity_aliases.get(entity, []))}
                matches_entity = bool(_entity_label(candidate.get("entity"))) and _entity_label(candidate.get("entity")) in labels
                if not matches_entity or aspect is None:
                    decision["fate"] = "aspect mismatch" if matches_entity else "entity mismatch"
                    continue
                hit, exact = _locate_quote(quote, hit, grouped[entity], corpus)
                if exact is None:
                    decision["fate"] = "not literal substring"
                    continue
                if not _substantive_quote(exact, hit):
                    decision["fate"] = "heading-like filter"
                    continue
                if any(c["entity"] == entity and c["aspect"] == aspect and c["quote"] == exact and c["hit"]["reference"] == hit["reference"] for c in pending):
                    decision["fate"] = "duplicate"
                    continue
                decision["fate"] = "pending audit"
                pending.append({"entity": entity, "aspect": aspect, "quote": exact, "hit": hit, "own_refs": own_refs, "decision": decision, "aspect_statement": candidate.get("aspect_statement")})
        except (BackendError, ValueError, TypeError, _BudgetExceeded) as exc:
            entry["fate"] = "budget" if isinstance(exc, _BudgetExceeded) else "extraction error"
            entry["error"] = str(exc)
            continue
    if pending and budget.calls < budget.limit:
        try:
            nli_accepted = set()
            scorer = getattr(research, "nli_scorer", None)
            nli_candidates = [(i, c) for i, c in enumerate(pending, 1)
                              if isinstance(c.get("aspect_statement"), str) and c["aspect_statement"].strip()]
            if scorer is not None and not isinstance(scorer, NullNliScorer) and nli_candidates:
                try:
                    scores = scorer.score([(c["quote"], c["entity"] + " " + c["aspect_statement"].strip()) for _, c in nli_candidates])
                    nli_accepted = {i for (i, _), score in zip(nli_candidates, scores)
                                    if score.get("entailment", 0) >= getattr(research.config, "borderline_high", 0.8)}
                except Exception as exc:
                    trace["audit"]["nli_error"] = str(exc)
            audit = budget.chat(getattr(research.config, "generation_audit_model", None) or research.config.generation_model or research.config.chat_model,
                "For each candidate, decide whether its quote states something about the entity's specified aspect, in the context of the question. Accept partial but relevant evidence, including implicit references to the entity in its own paper. Reject unrelated or unsupported quotes. Return JSON with an accepted array of candidate IDs.",
                json.dumps({"question": question, "candidates": [{"id": i, "entity": c["entity"], "aspect": c["aspect"], "quote": c["quote"]} for i, c in enumerate(pending, 1)]}, ensure_ascii=False),
                {"type": "object", "properties": {"accepted": {"type": "array", "items": {"type": "integer"}}}, "required": ["accepted"]})
            trace["audit"]["raw_output"] = (audit if isinstance(audit, str) else json.dumps(audit, ensure_ascii=False, default=str))[:12000]
            audit = _response(audit)
            accepted = audit.get("accepted") if isinstance(audit, dict) else None
            if not isinstance(accepted, list):
                raise ValueError("Invalid audit response")
            accepted_ids = {n for n in accepted if type(n) is int}
            for i, candidate in enumerate(pending, 1):
                accepted_candidate = i in accepted_ids or i in nli_accepted
                candidate["decision"]["fate"] = "accepted" if accepted_candidate else "audit rejected"
                trace["audit"]["decisions"].append({"id": i, "entity": candidate["entity"], "aspect": candidate["aspect"], "accepted": accepted_candidate})
                if not accepted_candidate:
                    continue
                hit, entity = candidate["hit"], candidate["entity"]
                item = {**hit, "excerpt": candidate["quote"]}
                evidence.append(item)
                cells.setdefault((entity, candidate["aspect"]), []).append((len(evidence), bool(entities and candidate["own_refs"] and hit["reference"] not in candidate["own_refs"])))
        except (BackendError, ValueError, TypeError, _BudgetExceeded) as exc:
            trace["audit"]["error"] = str(exc)
            for i, candidate in enumerate(pending, 1):
                accepted_candidate = i in nli_accepted
                candidate["decision"]["fate"] = "accepted" if accepted_candidate else ("budget" if isinstance(exc, _BudgetExceeded) else "audit error")
                if accepted_candidate:
                    hit, entity = candidate["hit"], candidate["entity"]
                    evidence.append({**hit, "excerpt": candidate["quote"]})
                    cells.setdefault((entity, candidate["aspect"]), []).append((len(evidence), bool(entities and candidate["own_refs"] and hit["reference"] not in candidate["own_refs"])))
    elif pending:
        for candidate in pending:
            candidate["decision"]["fate"] = "budget"
    # Prefer an entity's own source when both own and third-party evidence exists.
    for key, entries in cells.items():
        if any(not third for _, third in entries):
            cells[key] = [(n, third) for n, third in entries if not third]
    # Remove nested quotations only after the audit, so rejected longer spans
    # cannot suppress accepted evidence. Compare within the same source.
    for key, entries in cells.items():
        cells[key] = [(n, third) for n, third in entries if not any(
            n != other and evidence[n - 1]["reference"] == evidence[other - 1]["reference"]
            and evidence[n - 1]["excerpt"] in evidence[other - 1]["excerpt"]
            and (len(evidence[n - 1]["excerpt"]) < len(evidence[other - 1]["excerpt"]) or n > other)
            for other, _ in entries)]
    # Number only citations that survive source selection, deduplication
    # and the row cap. Exports must never cite a discarded candidate.
    visible_evidence = []

    def safe(value):
        return " ".join(str(value).split()).replace("|", r"\|")

    # Attribute audit failures only to the candidates actually sent for review.
    extraction_fates = {entity: entry.get("fate") for entry in trace["extractions"]
                        for entity in entry["entities"]}
    audit_fates = {(c["entity"], c["aspect"]): c["decision"]["fate"] for c in pending}
    rows, entity_gaps, shown = [], [], {}
    for ref, title in ([(entity, entity) for entity in entities] if entities else refs.items()):
        row_cells = []
        for name, aspect in aspects:
            entries = cells.get((ref, aspect), [])
            parts, numbers = [], []
            for number, third_party in entries:
                item = evidence[number - 1]
                visible_evidence.append(item)
                numbers.append(len(visible_evidence))
                shown[number] = len(visible_evidence)
                label = f" (as described in {item.get('title') or refs.get(item.get('reference'), item.get('reference'))})" if third_party else ""
                parts.append(f'"{item["excerpt"]}" [{numbers[-1]}]{label}')
            text = " ".join(parts)
            if not numbers:
                reason = audit_fates.get((ref, aspect)) or extraction_fates.get(ref)
                if reason in ("budget", "extraction error", "audit error"):
                    text = "not evaluated (" + reason + ")"
                else:
                    text = ("not found in " + str(trace["entities"][ref]["own_paper"]["title"])
                            if ref in own_by_entity else "not reported")
                if entities:
                    if (ref, aspect) in empty_searches and reason in (None, "no parsed candidates", "no eligible passages"):
                        reason = "no retrieved passages"
                    entity_gaps.append({"entity": ref, "aspect": aspect,
                                        "reason": reason or "no verified evidence"})
            row_cells.append({"aspect": aspect, "citations": numbers, "text": text})
        if any(cell["citations"] for cell in row_cells) or ref in own_by_entity:
            rows.append({"reference": ref, "title": title, "cells": row_cells})
        if len(rows) >= 6:
            break
    table = ["| " + ("Entity" if entities else "Paper") + " | " + " | ".join(safe(name[:1].upper() + name[1:]) for name, _ in aspects) + " |",
             "| --- | " + " | ".join("---" for _ in aspects) + " |"]
    for row in rows:
        table.append("| " + safe(row["title"]) + " | " + " | ".join(safe(c["text"]) for c in row["cells"]) + " |")
    missing = [q for q in questions if not any(cell["aspect"] == q and cell["citations"] for row in rows for cell in row["cells"])]
    if entity_gaps:
        table.append("")
        for entity in entities:
            gaps = [f'{safe(g["aspect"])} ({g["reason"]})' for g in entity_gaps if g["entity"] == entity]
            if gaps:
                table.append(f"- {safe(entity)} gaps: " + "; ".join(gaps))
    table.extend(safe(warning) for warning in warnings)
    limitations = _stated_limitations(corpus, own_by_entity) if visible_evidence else []
    if limitations:
        table += ["", "Limitaciones declaradas por los autores:"]
        for item in limitations:
            visible_evidence.append({k: v for k, v in item.items() if k != "entity"})
            item["citation"] = len(visible_evidence)
            table.append(f'- {safe(item["entity"])}: "{safe(item["excerpt"])}" [{item["citation"]}]')
    disagreements = _disagreements(research, budget, question, cells, evidence, shown)
    if disagreements:
        table += ["", "Posibles desacuerdos (comprueba las condiciones de cada estudio):"]
        table.extend("- " + " frente a ".join(f"[{n}]" for n in d["citations"])
                     for d in disagreements)
    table += ["", "Gaps: " + ("; ".join(map(safe, missing)) if missing else "None identified in this matrix."),
              f"LLM calls: {budget.calls} / {budget.limit}",
              "Entity extraction calls: " + "; ".join(f"{safe(k)}: {v}" for k, v in per_entity_calls.items())]
    return {"status": "retrieved" if visible_evidence else "no_evidence", "answer": "\n".join(table) if rows or entities else None,
            "entity_gaps": entity_gaps, "limitations": limitations, "disagreements": disagreements, "skipped_entities": skipped_entities, "warnings": warnings,
            "questions": questions, "entities": entities, "rows": rows, "evidence": visible_evidence, "claims": [],
            "passages": list(hits_by_key.values()), "gaps": missing,
            "llm_calls": budget.calls, "max_llm_calls": budget.limit, "entity_llm_calls": per_entity_calls, "trace": trace}
