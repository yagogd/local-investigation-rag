import json
from types import SimpleNamespace

from research_rag.deep import deep_research


class Client:
    def __init__(self, plan):
        self.plan = plan
        self.calls = 0

    def chat(self, *args):
        self.calls += 1
        if self.calls == 1:
            return self.plan
        prompt = json.loads(args[2])
        if "passages" in prompt:
            return {"quotes": [{"entity": passage["entity"], "aspect": aspect["question"],
                                "passage_id": passage["id"], "quote": passage["text"]}
                               for passage in prompt["passages"] for aspect in prompt["aspects"]
                               if aspect["question"] in passage["aspects"] and passage["text"] and not passage["text"].startswith("unsupported")]}
        if "quotes" in prompt:  # disagreement check across papers
            return {"pairs": []}
        return {"accepted": [c["id"] for c in prompt["candidates"]]}


class Research:
    def __init__(self, plan, hits, limit=12):
        self.config = SimpleNamespace(deep_max_llm_calls=limit, generation_model='', chat_model='fake')
        self.client = Client(plan)
        self.hits = hits
        self.queries = []

    def _scoped_passages(self, query, source_type):
        return [h for hits in self.hits.values() for h in hits], set()

    def retrieve_passages(self, aspect, **kwargs):
        rows, _ = self._scoped_passages(aspect, kwargs.get('source_type'))
        allowed = {h['reference'] for h in rows}
        self.queries.append((aspect, kwargs['retrieval_query'], allowed))
        return [h for h in self.hits.get(aspect, []) if h['reference'] in allowed]

    def _answer(self, aspect, hits):
        self.client.chat('fake', '', '', {})
        self.client.chat('fake', '', '', {})
        return {'evidence': [dict(reference=h['reference'], title=h['title'], excerpt=h['excerpt'])
                             for h in hits if h.get('supported')]}


def hit(ref, text, supported=True, offset=0):
    return {'reference': ref, 'title': ref, 'excerpt': text + ' uses a model that learns useful representations from training data.', 'word_offset': offset, 'supported': supported}


def test_fallback_and_abstention():
    research = Research({'questions': []}, {})
    result = deep_research(research, 'original')
    assert result['questions'] == ['original']
    assert result['status'] == 'no_evidence'
    assert len(research.queries) == 1
    assert result['llm_calls'] == 1


def test_merge_quotes_and_not_reported():
    a = hit('papers:a', 'literal quote')
    b = hit('papers:b', 'unsupported quote', False)
    research = Research({'questions': ['first', 'second']}, {'first': [a, b], 'second': [a]})
    result = deep_research(research, 'compare')
    assert len(result['passages']) == 2
    assert result['passages'][0]['sub_questions'] == ['first', 'second']
    assert [row['title'] for row in result['rows']] == ['papers:a']
    for row in result['rows']:
        for cell in row['cells']:
            if cell['citations']:
                for number in cell['citations']:
                    assert result['evidence'][number-1]['excerpt'] in cell['text']
            else:
                assert cell['text'] == 'not reported'


def test_budget_is_hard_even_during_audit():
    research = Research({'questions': ['a', 'b', 'c']},
                        {q: [hit('papers:a', 'quote')] for q in ['a', 'b', 'c']}, limit=4)
    result = deep_research(research, 'compare')
    assert result['llm_calls'] == research.client.calls == 3
    assert result['rows'][0]['cells'][1]['citations']


def test_entity_rows_prefer_own_paper_and_label_other_sources():
    plan = {'entities': ['Alpha', 'Beta'], 'aspects': [
        {'name': 'Supervision', 'question': 'How trained?'},
        {'name': 'Scoring', 'question': 'How scored?'}]}
    own = {**hit('papers:own', 'Alpha training'), 'title': 'Alpha: a method'}
    other = {**hit('papers:other', 'Alpha and Beta training'), 'title': 'Survey'}
    research = Research(plan, {'How trained?': [other, own], 'How scored?': []})
    result = deep_research(research, 'Compare Alpha and Beta')
    assert [row['title'] for row in result['rows']] == ['Alpha', 'Beta']
    assert 'Alpha training' in result['rows'][0]['cells'][0]['text']
    assert 'Survey' not in result['rows'][0]['cells'][0]['text']
    assert '(as described in Survey)' not in result['rows'][1]['cells'][0]['text']  # unresolved own paper
    assert result['answer'].startswith('| Entity | Supervision | Scoring |')
    assert any(query.startswith('Alpha ') for _, query, _ in research.queries)
    assert any(query.startswith('Beta ') for _, query, _ in research.queries)


def test_own_paper_detected_by_abstract_and_empty_rows_pruned():
    plan = {'entities': ['Alpha', 'Beta'], 'aspects': [
        {'name': 'Training', 'question': 'Training?'}, {'name': 'Score', 'question': 'Score?'}]}
    own = {**hit('papers:own', 'A training quote'), 'title': 'A new method',
           'abstract': 'In this work we propose Alpha for retrieval.'}
    result = deep_research(Research(plan, {'Training?': [own]}), 'Compare Alpha and Beta')
    assert [row['title'] for row in result['rows']] == ['Alpha']
    assert 'as described' not in result['rows'][0]['cells'][0]['text']


def test_paper_rows_are_capped():
    hits = [hit(f'papers:{i}', f'quote {i}') for i in range(8)]
    result = deep_research(Research({'questions': ['a', 'b']}, {'a': hits}), 'compare')
    assert len(result['rows']) == 6
    assert len(result['evidence']) == 6
    assert [row['cells'][0]['citations'] for row in result['rows']] == [[i] for i in range(1, 7)]
    assert 'Contradictions:' not in result['answer']


def test_three_entities_fair_budget_and_ascii_format():
    plan = {'entities': ['DPR', 'ColBERT', 'Contriever'], 'aspects': [
        {'name': 'supervision', 'question': 'training'},
        {'name': 'negatives', 'question': 'negative examples'},
        {'name': 'scoring function', 'question': 'scoring'}]}
    hits = [
        {**hit('dpr', 'DPR quote'), 'title': 'Dense Passage Retrieval for Open Questions'},
        {**hit('colbert', 'ColBERT quote'), 'title': 'ColBERT: Search'},
        {**hit('contriever', 'Contriever quote'), 'title': 'Unsupervised Dense Information Retrieval',
         'abstract': 'We propose Contriever for retrieval.'},
    ]
    research = Research(plan, {q: hits for q in ['training', 'negative examples', 'scoring']})
    result = deep_research(research, 'Compare DPR, ColBERT and Contriever')
    assert result['llm_calls'] == 6  # plan, 3 extractions, audit, disagreements
    assert result['entity_llm_calls'] == {'DPR': 1, 'ColBERT': 1, 'Contriever': 1}
    assert len(result['rows']) == 3
    assert all(all(cell['citations'] for cell in row['cells']) for row in result['rows'])
    assert result['answer'].startswith('| Entity | Supervision | Negatives | Scoring function |')
    assert 'DPR quote uses a model' in result['answer']
    assert 'as described' not in result['answer']


def test_short_budget_batches_extraction_for_all_entities():
    plan = {'entities': ['Alpha', 'Beta', 'Gamma'], 'aspects': [
        {'name': 'training', 'question': 'training'}, {'name': 'score', 'question': 'score'}]}
    hits = [{**hit(e, e + ' quote'), 'title': e} for e in plan['entities']]
    result = deep_research(Research(plan, {'training': hits, 'score': hits}, limit=3),
                           'Compare Alpha Beta Gamma')
    assert result['llm_calls'] == 3
    assert len(result['rows']) == 3
    assert all(result['entity_llm_calls'][e] == 1 for e in plan['entities'])


def test_scoped_retrieval_and_empty_aspect_fallback():
    plan = {'entities': ['Alpha', 'BETA', 'Gamma'], 'aspects': [
        {'name': 'training', 'question': 'How is it trained?'},
        {'name': 'scoring', 'question': 'How does it score?'}]}
    alpha = {**hit('a', 'Alpha training'), 'title': 'Alpha method'}
    beta = {**hit('b', 'BETA training'), 'title': 'Better Efficient Text Analysis'}
    gamma = {**hit('c', 'Gamma training'), 'title': 'Unrelated title',
             'abstract': 'We propose Gamma for this task.', 'page': 1}
    survey = {**hit('survey', 'Alpha scoring'), 'title': 'Survey'}
    research = Research(plan, {'How is it trained?': [alpha, beta, gamma],
                               'How does it score?': [survey]})
    result = deep_research(research, 'Compare Alpha BETA Gamma')
    assert len(result['rows']) == 3
    for entity, ref in [('Alpha', 'a'), ('BETA', 'b'), ('Gamma', 'c')]:
        calls = [(aspect, scope) for aspect, query, scope in research.queries if query.startswith(entity + ' ')]
        assert calls[0][1] == {ref}
        assert calls[1][1] == {ref}
        assert len(calls) == 3  # only the empty scoring aspect falls back
    assert '(as described in Survey)' in result['rows'][0]['cells'][1]['text']


def test_heading_quotes_rejected_before_audit():
    from research_rag.deep import _substantive_quote
    title = 'A Long Title About Training Models With Many Different Examples'
    row = {'title': title, 'section': 'Our Extensive Training Procedure For Learning Dense Representations'}
    assert not _substantive_quote(title, row)
    assert not _substantive_quote(row['section'], row)
    assert _substantive_quote('We train models.', row)
    assert _substantive_quote('An overview of the neural model architecture and training data', row)
    assert _substantive_quote('We train the model using examples from a large collection.', row)


def test_heading_never_reaches_audit():
    plan = {'entities': ['Alpha'], 'aspects': [
        {'name': 'training', 'question': 'training'}, {'name': 'score', 'question': 'score'}]}
    heading = 'Alpha Training Methods For Many Different Models And Examples'
    paper = {**hit('a', ''), 'title': heading, 'excerpt': heading}
    research = Research(plan, {'training': [paper], 'score': [paper]})
    result = deep_research(research, 'Compare Alpha')
    assert result['status'] == 'no_evidence'
    assert research.client.calls == 2  # planning and extraction; no audit


def test_real_excerpt_own_paper_signals_and_punctuation():
    from research_rag.deep import _own_paper
    assert _own_paper({'title': 'ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT'}, 'ColBERT')
    assert _own_paper({'title': 'Unsupervised Dense Information Retrieval with Contrastive Learning',
                       'text': 'This improves performance when combining the resulting dense retriever with Contriever, our model pre-trained with contrastive learning.'}, 'Contriever')
    assert not _own_paper({'title': 'Survey', 'text': 'We compare Contriever, a model proposed elsewhere.'}, 'Other')


def test_negative_variants_union_scoped_results():
    plan = {'entities': ['Alpha'], 'aspects': [
        {'name': 'Negatives', 'question': 'How are negatives handled?'},
        {'name': 'Scoring', 'question': 'How scored?'}]}
    paper = {**hit('own', 'Alpha training'), 'title': 'Alpha: retrieval'}
    batch = {**hit('own', 'We use in-batch negative passages for training'), 'title': 'Alpha: retrieval', 'word_offset': 10}
    class VariantResearch(Research):
        def retrieve_passages(self, aspect, **kwargs):
            rows, _ = self._scoped_passages(aspect, kwargs['source_type'])
            self.queries.append((aspect, kwargs['retrieval_query'], {r['reference'] for r in rows}))
            if kwargs['retrieval_query'] == 'in-batch':
                return [batch]
            return [paper] if aspect == 'How are negatives handled?' else []
    research = VariantResearch(plan, {'How are negatives handled?': [paper]})
    result = deep_research(research, 'Compare Alpha')
    assert any('in-batch negative passages' in h['excerpt'] for h in result['passages'])
    assert any(query == 'in-batch' and scope == {'own'} for _, query, scope in research.queries)


def test_normalized_extraction_and_source_span_with_diagnostics():
    plan = {'entities': ['Alpha'], 'aspects': [
        {'name': 'Training Method', 'question': 'How trained?'},
        {'name': 'Score', 'question': 'How scored?'}]}
    source = 'We train the model using in-\nbatch negative passages for learning.'
    paper = {**hit('a', ''), 'title': 'Alpha paper', 'excerpt': source, 'section': 'Training'}
    research = Research(plan, {'How trained?': [paper], 'How scored?': [paper]})
    class NoisyClient(Client):
        def chat(self, *args):
            self.calls += 1
            if self.calls == 1:
                return self.plan
            prompt = json.loads(args[2])
            if 'passages' in prompt:
                return '```json\n' + json.dumps({'quotes': [
                    {'entity': 'alpha', 'aspect': 'training method', 'passage_id': '1',
                     'quote': 'We train the model using inbatch negative passages for learning.'},
                    {'entity': 'Alpha', 'aspect': 'unknown', 'passage_id': 1, 'quote': source},
                    {'entity': 'Alpha', 'aspect': 'Score', 'passage_id': 1, 'quote': 'fabricated text'}]}) + '\n```'
            return {'accepted': [1]}
    research.client = NoisyClient(plan)
    result = deep_research(research, 'Compare Alpha')
    assert result['evidence'][0]['excerpt'] == source
    entry = result['trace']['extractions'][0]
    assert entry['raw_output'].startswith('```json')
    assert [c['fate'] for c in entry['candidates']] == ['accepted', 'aspect mismatch', 'not literal substring']
    assert result['trace']['entities']['Alpha']['own_paper']['rule'] == 'title mention'
    assert result['trace']['entities']['Alpha']['aspects']['Training Method']['queries'][0]['passages'][0]['section'] == 'Training'
    assert result['trace']['audit']['decisions'][0]['accepted']


def test_empty_resolved_entity_remains_visible_and_audit_rejection_traced():
    plan = {'entities': ['Alpha'], 'aspects': [
        {'name': 'Training', 'question': 'train'}, {'name': 'Score', 'question': 'score'}]}
    paper = {**hit('a', 'Alpha training'), 'title': 'Alpha paper'}
    research = Research(plan, {'train': [paper]})
    class RejectClient(Client):
        def chat(self, *args):
            if self.calls >= 2:
                self.calls += 1
                return {'accepted': []}
            return super().chat(*args)
    research.client = RejectClient(plan)
    result = deep_research(research, 'Compare Alpha')
    assert result['status'] == 'no_evidence'
    assert len(result['rows']) == 1
    assert all(c['text'] == 'not found in Alpha paper' for c in result['rows'][0]['cells'])
    assert 'not found in Alpha paper' in result['answer']
    assert result['trace']['extractions'][0]['candidates'][0]['fate'] == 'audit rejected'


def test_trace_quote_reassignment_punctuation_and_boundary():
    from research_rag.deep import _locate_quote
    first = {'reference': 'dpr', 'word_offset': 0, 'excerpt': "We consider three different types of negatives: BM25 passages which don't contain the answer", 'title': 'DPR'}
    second = {'reference': 'dpr', 'word_offset': len(first['excerpt'].split()), 'excerpt': 'but match most question tokens; Gold passages appear in the training set.', 'title': 'DPR'}
    wrong = {'reference': 'dpr', 'word_offset': 100, 'excerpt': 'Another passage.', 'title': 'DPR'}
    quote = "We consider three different types of negatives: BM25 passages which don\u2019t contain the answer but match most question tokens; Gold passages appear in the training set."
    found, exact = _locate_quote(quote, wrong, [wrong, first, second], [first, second, wrong])
    assert found['word_offset'] == 0
    assert exact == first['excerpt'] + ' ' + second['excerpt']
    assert _locate_quote(quote, wrong, [wrong, first, second], [first, second, wrong, {'reference': 'dpr', 'word_offset': 1}]) == (None, None)
    found, exact = _locate_quote("BM25 passages which don\u2019t contain the answer", wrong, [wrong, first], [first, wrong])
    assert found is first and exact == "BM25 passages which don't contain the answer"


def test_trace_fragment_extended_to_sentence():
    from research_rag.deep import _locate_quote, _substantive_quote
    source = 'We show that our strategy of training a strong retriever and reader in isolation can leverage effectively available supervision. Another sentence follows.'
    row = {'reference': 'dpr', 'word_offset': 0, 'excerpt': source, 'title': 'DPR'}
    _, exact = _locate_quote('our strategy of training a strong retriever and reader in isolation can leverage effectively available supervision', row, [row], [row])
    assert exact == source.split(' Another')[0]
    assert _substantive_quote(exact, row)
    assert not _substantive_quote('Training procedure overview', row)


def test_aspect_overlap_and_nli_acceptance():
    plan = {'entities': ['DPR'], 'aspects': [{'name': 'negatives', 'question': 'How are negatives handled?'}, {'name': 'scoring', 'question': 'What scoring function is used?'}]}
    source = 'Training the encoders so that the dot-product similarity becomes a good ranking function for retrieval is essentially a metric learning problem.'
    paper = {'reference': 'dpr', 'title': 'DPR paper', 'excerpt': source, 'word_offset': 0}
    research = Research(plan, {'How are negatives handled?': [paper]})
    class Extract(Client):
        def chat(self, *args):
            self.calls += 1
            if self.calls == 1: return self.plan
            data = json.loads(args[2])
            if 'passages' in data:
                return {'quotes': [{'entity': 'DPR', 'aspect': 'scoring', 'passage_id': 1, 'quote': source, 'aspect_statement': 'uses dot-product similarity as a ranking function.'}]}
            assert data['candidates'][0]['entity'] == 'DPR'
            assert data['candidates'][0]['aspect'] == 'What scoring function is used?'
            return {'accepted': []}
    class Nli:
        def score(self, pairs):
            assert pairs == [(source, 'DPR uses dot-product similarity as a ranking function.')]
            return [{'entailment': 0.95}]
    research.client = Extract(plan)
    research.nli_scorer = Nli()
    result = deep_research(research, 'Compare DPR')
    assert result['rows'][0]['cells'][1]['citations']
    assert result['trace']['extractions'][0]['candidates'][0]['fate'] == 'accepted'


def test_definition_context_prioritizes_methods_and_shares_space():
    from research_rag.deep import _context_hits
    aspects = [('Supervision', 'How trained?'), ('Scoring function', 'How scored?')]
    experiments = [{**hit('a', str(i), offset=i), 'section': '4 Experiments > Implementation',
                    'sub_questions': ['How trained?']} for i in range(25)]
    training = {**hit('a', 'trained on pairs', offset=30), 'section': '3 Method > Training',
                'sub_questions': ['How trained?']}
    scoring = {**hit('a', 'sum of maximum similarities', offset=31), 'section': '3 Method',
               'sub_questions': ['How scored?']}
    selected = _context_hits(experiments + [training, scoring], aspects, 4)
    assert selected[:2] == [training, scoring]


def test_aliases_and_nested_quotes_after_audit():
    plan = {'entities': [{'name': 'Alpha-Net', 'aliases': ['Alpha Network']}], 'aspects': [
        {'name': 'Supervision', 'question': 'How trained?'}, {'name': 'Score', 'question': 'How scored?'}]}
    source = 'We train the model on labeled pairs of questions and passages.'
    paper = {**hit('a', ''), 'title': 'Alpha-Net', 'excerpt': source}
    research = Research(plan, {'How trained?': [paper]})
    class Extract(Client):
        def chat(self, *args):
            self.calls += 1
            if self.calls == 1: return self.plan
            data = json.loads(args[2])
            if 'passages' in data:
                return {'quotes': [
                    {'entity': 'alpha net', 'aspect': 'Supervision', 'passage_id': 1, 'quote': 'We train the model on labeled pairs'},
                    {'entity': 'Alpha Network', 'aspect': 'Supervision', 'passage_id': 1, 'quote': source},
                    {'entity': 'Other', 'aspect': 'Supervision', 'passage_id': 1, 'quote': source}]}
            return {'accepted': [1, 2]}
    research.client = Extract(plan)
    result = deep_research(research, 'Compare Alpha-Net')
    cell = result['rows'][0]['cells'][0]
    assert len(cell['citations']) == 1
    assert source in cell['text']
    assert [c['fate'] for c in result['trace']['extractions'][0]['candidates']] == ['accepted', 'accepted', 'entity mismatch']
