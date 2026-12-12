"""Synthetic sentence audit cases. No index, model or external documents."""

import json
from types import SimpleNamespace

import pytest

from research_rag.thesis import ThesisChecker, _numbers, _opposite_cue


@pytest.mark.parametrize("claim, quote", [
    ("La tasa fue del 12,5 %.", "La tasa fue del 15 por ciento."),
    ("The effect was −0.125.", "The effect was 0.125."),
    ("The trial included 1,200 patients.", "The trial included 1,300 patients."),
    ("The filter is fast.", "The filter isn’t fast."),
    ("The filter can fail.", "The filter cannot fail."),
    ("La muestra es azul.", "La muestra no es azul."),
    ("Existe evidencia de sesgo.", "No existe ninguna evidencia de sesgo."),
])
def test_cues_are_symmetric(claim, quote):
    assert _opposite_cue(claim, quote)
    assert _opposite_cue(quote, claim)


@pytest.mark.parametrize("claim, quote", [
    ("La tasa fue del 12,50 %.", "La tasa fue del 12.5 por ciento."),
    ("The effect was −0,125.", "The effect was -0.125."),
    ("The effect was 1.250.", "The effect was 1,25."),
    ("The sample had 1.250 entries.", "The sample had 1250 entries."),
    ("The test took 1 second.", "The test took 1000 milliseconds."),
    ("The sample had 32 entries.", "The control had 64 entries."),
    ("The sample had 32 entries.", "The sample had at least 30 entries."),
    ("The sample had 32 entries.", "The sample had 25 to 40 entries."),
    ("El proceso funciona.", "Sin embargo, el proceso funciona."),
    ("El proceso funciona.", "No obstante, el proceso funciona."),
    ("El proceso funciona.", "El proceso no solo funciona, también escala."),
    ("The process works.", "The process not only works but scales."),
    ("The process works.", "The control doesn't respond."),
])
def test_no_spurious_cue(claim, quote):
    assert not _opposite_cue(claim, quote)


def test_numbers_distinguish_columns_and_grouping():
    assert _numbers("12 34 56") == {"12", "34", "56"}
    assert _numbers("1 234,50") == _numbers("1,234.50") == {"1234.5"}
    assert _numbers("−0,000") == _numbers("0")


@pytest.mark.parametrize("accepted, expected", [([], False), ([True, 2, "1"], False), ([1], True)])
def test_numeric_disagreement_needs_audited_literal_sentence(accepted, expected):
    claim = "The sample size was 4."
    quote = "The sample size was 5."
    hit = {"reference": "synthetic", "excerpt": "The control size was 2. " + quote + " More context."}

    def chat(model, system, prompt, schema):
        assert json.loads(prompt)["candidates"] == [
            {"id": 1, "quote": quote, "passage_context": hit["excerpt"]}]
        return {"accepted": accepted}

    checker = ThesisChecker(SimpleNamespace(
        config=SimpleNamespace(chat_model="fake"), client=SimpleNamespace(chat=chat),
        _checked_index=lambda: {"passages": []},
    ))
    result = checker._sentence_contradictions(claim, [hit])
    assert result == ([{**hit, "excerpt": quote, "relation": "CONTRADICTS"}] if expected else [])
