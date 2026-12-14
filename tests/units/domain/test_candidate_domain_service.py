"""Unit tests for candidate selection, filtering, and top-N selection."""

import logging

import pytest

from perke.domain.candidate_domain_service import (
    add_candidate_occurrence,
    filter_candidates,
    filter_candidates_by_maximum_length,
    is_alphanumeric,
    is_redundant,
    select_candidates_from_spans,
    select_candidates_with_longest_keyword_sequences,
    select_candidates_with_longest_pos_sequences,
    select_n_best,
)
from perke.domain.exceptions import InvalidParameterError
from perke.domain.models import Candidate, Sentence


def test_is_alphanumeric_allows_configured_punctuation_marks() -> None:
    """Verify alphanumeric check strips permitted punctuation marks."""
    assert is_alphanumeric("پردازش-زبان", valid_punctuation_marks="-") is True
    assert is_alphanumeric("پردازش_زبان", valid_punctuation_marks="-") is False
    assert is_alphanumeric("پردازش_زبان", valid_punctuation_marks="- _") is True


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("کتاب\u200cها", True),
        ("زبان\u200cهای", True),
        ("می\u200cپردازد", True),
        ("\u200cکتاب", False),
        ("کتاب\u200c", False),
        ("کتاب\u200c\u200cها", False),
        ("کتاب\u200c-ها", False),
        ("12\u200c34", False),
    ],
)
def test_is_alphanumeric_allows_zwnj_only_between_letters(
    word: str, expected: bool
) -> None:
    """Verify half-spaces count as part of a word only between letters."""
    assert is_alphanumeric(word) is expected


def test_select_candidates_with_longest_pos_and_keyword_sequences(
    sample_sentences: list[Sentence],
) -> None:
    """Verify longest POS and keyword runs extract expected token spans."""
    pos_candidates = select_candidates_with_longest_pos_sequences(
        sentences=sample_sentences,
        valid_pos_tags={"NOUN", "ADJ"},
    )
    keyword_candidates = select_candidates_with_longest_keyword_sequences(
        sentences=sample_sentences,
        keywords={"پردازش", "زبان", "هوش", "مصنوعی"},
    )

    assert "پردازش زبان طبیعی شاخه هوش مصنوعی" in pos_candidates
    assert "هوش مصنوعی" in keyword_candidates
    assert keyword_candidates["هوش مصنوعی"].frequency == 2
    assert "پردازش زبان" in keyword_candidates
    assert keyword_candidates["پردازش زبان"].offsets == [0, 11]


def test_select_candidates_handles_sequence_ending_at_sentence_boundary() -> None:
    """Verify a valid sequence ending on the last token is kept."""
    sentence = Sentence(
        words=["هوش", "مصنوعی"],
        pos_tags=["NOUN", "ADJ"],
        normalized_words=["هوش", "مصنوعی"],
    )

    candidates = select_candidates_with_longest_pos_sequences(
        [sentence], {"NOUN", "ADJ"}
    )

    assert list(candidates.keys()) == ["هوش مصنوعی"]
    assert candidates["هوش مصنوعی"].offsets == [0]


def test_select_candidates_from_spans_maps_document_offsets(
    sample_sentences: list[Sentence],
) -> None:
    """Verify span-based candidate selection accumulates document offsets."""
    spans = [
        [(0, 2), (4, 5)],
        [(0, 1)],
        [],
    ]

    candidates = select_candidates_from_spans(sample_sentences, spans)

    assert set(candidates.keys()) == {
        "پردازش زبان طبیعی",
        "هوش مصنوعی",
        "استخراج کلیدواژه",
    }
    assert candidates["استخراج کلیدواژه"].offsets == [8]


def test_filter_candidates_enforces_every_lexical_and_pos_rule() -> None:
    """Verify each candidate filter rule rejects matching noise candidates."""
    candidates: dict[str, Candidate] = {}
    cases = [
        (["یک", "متن"], 0, ["NOUN", "NOUN"], ["یک", "متن"]),
        (["تست", "فعل"], 2, ["NOUN", "VERB"], ["تست", "فعل"]),
        (["؟", "متن"], 4, ["NOUN", "NOUN"], ["؟", "متن"]),
        (["اب"], 6, ["NOUN"], ["اب"]),
        (["ا", "پردازش"], 7, ["NOUN", "NOUN"], ["ا", "پردازش"]),
        (
            ["یک", "دو", "سه", "چهار", "پنج", "شش"],
            9,
            ["NOUN"] * 6,
            ["یک", "دو", "سه", "چهار", "پنج", "شش"],
        ),
        (["متن$بد"], 15, ["NOUN"], ["متن$بد"]),
        (["پردازش", "زبان"], 16, ["NOUN", "NOUN"], ["پردازش", "زبان"]),
    ]
    for words, offset, tags, norm in cases:
        add_candidate_occurrence(candidates, words, offset, tags, norm)

    filtered = filter_candidates(
        candidates=candidates,
        stopwords={"یک"},
        minimum_characters=3,
        minimum_word_characters=2,
        valid_punctuation_marks="-",
        maximum_length=5,
        alphanumeric_only=True,
        invalid_pos_tags={"VERB"},
    )

    assert list(filtered.keys()) == ["پردازش زبان"]


def test_filter_candidates_keeps_half_space_words() -> None:
    """Verify candidates containing ZWNJ-joined words survive filtering."""
    candidates: dict[str, Candidate] = {}
    add_candidate_occurrence(
        candidates,
        ["پردازش", "زبان\u200cهای", "طبیعی"],
        0,
        ["NOUN", "NOUN", "ADJ"],
        ["پردازش", "زبان", "طبیع"],
    )

    filtered = filter_candidates(candidates=candidates)

    assert list(filtered.keys()) == ["پردازش زبان طبیع"]


def test_filter_candidates_allows_non_alphanumeric_when_disabled() -> None:
    """Verify `alphanumeric_only=False` keeps symbol-containing candidates."""
    candidates: dict[str, Candidate] = {}
    add_candidate_occurrence(candidates, ["متن$خوب"], 0, ["NOUN"], ["متن$خوب"])

    filtered = filter_candidates(candidates=candidates, alphanumeric_only=False)

    assert list(filtered.keys()) == ["متن$خوب"]


def test_filter_candidates_by_maximum_length_and_validation() -> None:
    """Verify maximum-length filtering and invalid parameter rejection."""
    candidates: dict[str, Candidate] = {}
    add_candidate_occurrence(
        candidates, ["پردازش", "زبان"], 0, ["NOUN", "NOUN"], ["پردازش", "زبان"]
    )
    add_candidate_occurrence(
        candidates,
        ["پردازش", "زبان", "طبیعی", "فارسی"],
        2,
        ["NOUN", "NOUN", "ADJ", "ADJ"],
        ["پردازش", "زبان", "طبیعی", "فارس"],
    )

    filtered = filter_candidates_by_maximum_length(candidates, maximum_length=3)

    assert list(filtered.keys()) == ["پردازش زبان"]
    with pytest.raises(InvalidParameterError):
        filter_candidates_by_maximum_length(candidates, maximum_length=0)


def test_is_redundant_and_select_n_best_options(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify redundancy removal, normalized output, warning, and errors."""
    candidates: dict[str, Candidate] = {}
    add_candidate_occurrence(
        candidates, ["پردازش", "زبان"], 0, ["NOUN", "NOUN"], ["پردازش", "زب"]
    )
    add_candidate_occurrence(candidates, ["زبان"], 1, ["NOUN"], ["زب"])
    add_candidate_occurrence(
        candidates, ["هوش", "مصنوعی"], 3, ["NOUN", "ADJ"], ["هوش", "مصنوعی"]
    )
    candidates["پردازش زب"].weight = 0.9
    candidates["زب"].weight = 0.7
    candidates["هوش مصنوعی"].weight = 0.5

    assert is_redundant("زب", candidates, ["پردازش زب"], minimum_length=2) is False
    assert is_redundant("زب", candidates, ["پردازش زب"], minimum_length=1) is True
    assert (
        is_redundant("هوش مصنوعی", candidates, ["پردازش زب"], minimum_length=1) is False
    )

    deduped = select_n_best(candidates, n=2, remove_redundants=True, normalized=False)
    assert deduped == [("پردازش زبان", 0.9), ("هوش مصنوعی", 0.5)]

    deduped_exhausted = select_n_best(
        candidates, n=5, remove_redundants=True, normalized=False
    )
    assert deduped_exhausted == [("پردازش زبان", 0.9), ("هوش مصنوعی", 0.5)]

    normalized = select_n_best(candidates, n=1, remove_redundants=True, normalized=True)
    assert normalized == [("پردازش زب", 0.9)]

    with caplog.at_level(logging.WARNING):
        too_many = select_n_best(candidates, n=10, remove_redundants=False)
    assert len(too_many) == 3
    assert "Not enough candidates" in caplog.text

    with pytest.raises(InvalidParameterError):
        select_n_best(candidates, n=-1)
