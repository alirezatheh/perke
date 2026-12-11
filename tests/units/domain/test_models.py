"""Unit tests for core domain entities and value objects."""

from perke.domain.models import (
    Candidate,
    ExtractionResult,
    ModelComparisonResult,
    Sentence,
)


def test_sentence_length_reflects_word_count() -> None:
    """Verify `Sentence.length` matches the number of tokens."""
    sentence = Sentence(
        words=["پردازش", "زبان"],
        pos_tags=["NOUN", "NOUN"],
        normalized_words=["پردازش", "زبان"],
    )

    assert sentence.length == 2


def test_candidate_defaults_and_occurrence_properties() -> None:
    """Verify empty candidate fallbacks and populated occurrence properties."""
    candidate = Candidate(normalized_words=["پردازش", "زبان"])

    assert candidate.length == 2
    assert candidate.frequency == 0
    assert candidate.first_offset == 0
    assert candidate.surface_form == "پردازش زبان"
    assert candidate.canonical_form == "پردازش زبان"

    candidate.add_occurrence(
        words=["پردازش", "زبان‌های"],
        offset=12,
        pos_tags=["NOUN", "NOUN"],
        normalized_words=["پردازش", "زبان"],
    )
    candidate.add_occurrence(
        words=["پردازش", "زبان"],
        offset=4,
        pos_tags=["NOUN", "NOUN"],
        normalized_words=["پردازش", "زبان"],
    )

    assert candidate.frequency == 2
    assert candidate.first_offset == 4
    assert candidate.surface_form == "پردازش زبان‌های"
    assert candidate.canonical_form == "پردازش زبان"


def test_extraction_result_total_tokens_and_comparison_container() -> None:
    """Verify `ExtractionResult.total_tokens` and `ModelComparisonResult`."""
    sentences = [
        Sentence(["الف", "ب"], ["NOUN", "NOUN"], ["الف", "ب"]),
        Sentence(["ج"], ["NOUN"], ["ج"]),
    ]
    result = ExtractionResult(
        model_name="text_rank",
        keyphrases=[("الف ب", 0.5)],
        candidates={},
        sentences=sentences,
    )
    comparison = ModelComparisonResult(results={"text_rank": result}, top_n=5)

    assert result.total_tokens == 3
    assert comparison.top_n == 5
    assert comparison.results["text_rank"] is result
