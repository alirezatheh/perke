"""Pure domain logic for candidate selection, filtering, and ranking."""

import logging
from collections.abc import Callable

from perke.domain.exceptions import InvalidParameterError
from perke.domain.models import Candidate, Sentence
from perke.domain.types import PERSIAN_PUNCTUATION_MARKS, ZERO_WIDTH_NON_JOINER

logger = logging.getLogger(__name__)


def is_alphanumeric(word: str, valid_punctuation_marks: str = "-") -> bool:
    """Return whether `word` has only alphanumeric chars and allowed marks.

    Zero-width non-joiners (half-spaces) are allowed only between two
    letters, as in Persian words such as `کتاب‌ها`.

    Args:
        word: Token to inspect.
        valid_punctuation_marks: Whitespace-separated punctuation marks
            permitted inside the word.

    Returns:
        `True` when `word` is alphanumeric after stripping allowed marks.
    """
    if not all(
        0 < index < len(word) - 1
        and word[index - 1].isalpha()
        and word[index + 1].isalpha()
        for index, character in enumerate(word)
        if character == ZERO_WIDTH_NON_JOINER
    ):
        return False
    cleaned = word.replace(ZERO_WIDTH_NON_JOINER, "")
    for punctuation_mark in valid_punctuation_marks.split():
        cleaned = cleaned.replace(punctuation_mark, "")
    return cleaned.isalnum()


def add_candidate_occurrence(
    candidates: dict[str, Candidate],
    words: list[str],
    offset: int,
    pos_tags: list[str],
    normalized_words: list[str],
) -> None:
    """Insert or update a candidate entry with a single occurrence.

    Args:
        candidates: Mutable mapping from canonical form to `Candidate`.
        words: Surface words of the occurrence.
        offset: Starting flattened document offset of the occurrence.
        pos_tags: POS tags aligned with `words`.
        normalized_words: Normalized tokens forming the canonical key.
    """
    canonical_form = " ".join(normalized_words)
    if canonical_form not in candidates:
        candidates[canonical_form] = Candidate()
    candidates[canonical_form].add_occurrence(
        words=words,
        offset=offset,
        pos_tags=pos_tags,
        normalized_words=normalized_words,
    )


def select_candidates_with_longest_sequences(
    sentences: list[Sentence],
    key: Callable[[Sentence], list[str]],
    valid_values: set[str] | frozenset[str],
) -> dict[str, Candidate]:
    """Select candidates from maximal contiguous runs matching `valid_values`.

    Args:
        sentences: Preprocessed sentences of the document.
        key: Selector returning the per-token value sequence for a sentence.
        valid_values: Set of accepted token values.

    Returns:
        Mapping from canonical phrase key to populated `Candidate`.
    """
    candidates: dict[str, Candidate] = {}
    offset_shift = 0
    for sentence in sentences:
        sequence_offsets: list[int] = []
        values = key(sentence)
        for index, value in enumerate(values):
            if value in valid_values:
                sequence_offsets.append(index)
                if index < sentence.length - 1:
                    continue

            if sequence_offsets:
                first = sequence_offsets[0]
                last = sequence_offsets[-1]
                add_candidate_occurrence(
                    candidates=candidates,
                    words=sentence.words[first : last + 1],
                    offset=offset_shift + first,
                    pos_tags=sentence.pos_tags[first : last + 1],
                    normalized_words=sentence.normalized_words[first : last + 1],
                )
                sequence_offsets = []

        offset_shift += sentence.length

    return candidates


def select_candidates_with_longest_pos_sequences(
    sentences: list[Sentence],
    valid_pos_tags: set[str] | frozenset[str],
) -> dict[str, Candidate]:
    """Select candidates from longest sequences of valid POS tags.

    Args:
        sentences: Preprocessed sentences of the document.
        valid_pos_tags: Set of permitted POS tags.

    Returns:
        Mapping from canonical phrase key to `Candidate`.
    """
    return select_candidates_with_longest_sequences(
        sentences=sentences,
        key=lambda sentence: sentence.pos_tags,
        valid_values=valid_pos_tags,
    )


def select_candidates_with_longest_keyword_sequences(
    sentences: list[Sentence],
    keywords: set[str] | frozenset[str],
) -> dict[str, Candidate]:
    """Select candidates from longest sequences of normalized keywords.

    Args:
        sentences: Preprocessed sentences of the document.
        keywords: Set of permitted normalized keyword strings.

    Returns:
        Mapping from canonical phrase key to `Candidate`.
    """
    return select_candidates_with_longest_sequences(
        sentences=sentences,
        key=lambda sentence: sentence.normalized_words,
        valid_values=keywords,
    )


def select_candidates_from_spans(
    sentences: list[Sentence],
    sentence_spans: list[list[tuple[int, int]]],
) -> dict[str, Candidate]:
    """Build candidates from inclusive `(first, last)` token spans.

    Args:
        sentences: Preprocessed sentences of the document.
        sentence_spans: Per-sentence list of `(first, last)` inclusive token
            indices emitted by a syntactic chunker.

    Returns:
        Mapping from canonical phrase key to `Candidate`.
    """
    candidates: dict[str, Candidate] = {}
    offset_shift = 0
    for sentence, spans in zip(sentences, sentence_spans):
        for first, last in spans:
            add_candidate_occurrence(
                candidates=candidates,
                words=sentence.words[first : last + 1],
                offset=offset_shift + first,
                pos_tags=sentence.pos_tags[first : last + 1],
                normalized_words=sentence.normalized_words[first : last + 1],
            )
        offset_shift += sentence.length

    return candidates


def filter_candidates(
    candidates: dict[str, Candidate],
    stopwords: set[str] | frozenset[str] | None = None,
    minimum_characters: int = 3,
    minimum_word_characters: int = 2,
    valid_punctuation_marks: str = "-",
    maximum_length: int = 5,
    alphanumeric_only: bool = True,
    invalid_pos_tags: set[str] | frozenset[str] | None = None,
) -> dict[str, Candidate]:
    """Filter candidate phrases using lexical, length, and POS criteria.

    Args:
        candidates: Candidate mapping to filter.
        stopwords: Words disqualifying any candidate that contains them.
        minimum_characters: Minimum total characters across candidate words.
        minimum_word_characters: Minimum character count per individual word.
        valid_punctuation_marks: Whitespace-separated punctuation characters
            permitted inside alphanumeric words.
        maximum_length: Maximum number of normalized words per candidate.
        alphanumeric_only: Whether to reject non-alphanumeric tokens.
        invalid_pos_tags: POS tags disqualifying any candidate containing them.

    Returns:
        Filtered candidate mapping preserving surviving entries.
    """
    stopword_set = stopwords if stopwords is not None else frozenset()
    invalid_tags = invalid_pos_tags if invalid_pos_tags is not None else frozenset()
    punctuation_set = set(PERSIAN_PUNCTUATION_MARKS)

    filtered: dict[str, Candidate] = {}
    for canonical_form, candidate in candidates.items():
        words = candidate.all_words[0]
        if set(words).intersection(stopword_set):
            continue
        if set(candidate.all_pos_tags[0]).intersection(invalid_tags):
            continue
        if any(set(word).issubset(punctuation_set) for word in words):
            continue
        if len("".join(words)) < minimum_characters:
            continue
        if min(len(word) for word in words) < minimum_word_characters:
            continue
        if len(candidate.normalized_words) > maximum_length:
            continue
        if alphanumeric_only and not all(
            is_alphanumeric(word, valid_punctuation_marks) for word in words
        ):
            continue
        filtered[canonical_form] = candidate

    return filtered


def filter_candidates_by_maximum_length(
    candidates: dict[str, Candidate],
    maximum_length: int = 3,
) -> dict[str, Candidate]:
    """Keep only candidates with at most `maximum_length` normalized words.

    Args:
        candidates: Candidate mapping to filter.
        maximum_length: Maximum permitted token count.

    Returns:
        Filtered mapping of surviving candidates.

    Raises:
        InvalidParameterError: When `maximum_length` is less than `1`.
    """
    if maximum_length < 1:
        raise InvalidParameterError("maximum_length must be at least 1.")
    return {
        canonical_form: candidate
        for canonical_form, candidate in candidates.items()
        if len(candidate.normalized_words) <= maximum_length
    }


def is_redundant(
    candidate: str,
    candidates: dict[str, Candidate],
    selected_candidates: list[str],
    minimum_length: int = 1,
) -> bool:
    """Return whether `candidate` is contained inside a higher-ranked choice.

    Args:
        candidate: Canonical form of the candidate under test.
        candidates: Mapping containing `candidate`.
        selected_candidates: Already selected canonical candidate strings.
        minimum_length: Minimum candidate word count required to check
            redundancy.

    Returns:
        `True` when `candidate` is redundant with `selected_candidates`.
    """
    if candidates[candidate].length < minimum_length:
        return False

    for selected in selected_candidates:
        if candidate in selected:
            return True

    return False


def select_n_best(
    candidates: dict[str, Candidate],
    n: int = 10,
    remove_redundants: bool = False,
    normalized: bool = False,
) -> list[tuple[str, float]]:
    """Select the top `n` weighted candidates.

    Args:
        candidates: Mapping from canonical key to weighted `Candidate`.
        n: Number of top candidates to return.
        remove_redundants: Whether to skip candidates subsumed by a higher
            ranked phrase.
        normalized: Whether to return canonical normalized strings instead of
            first-occurring surface phrases.

    Returns:
        List of `(phrase, weight)` pairs sorted by descending weight.

    Raises:
        InvalidParameterError: When `n` is negative.
    """
    if n < 0:
        raise InvalidParameterError("n must be non-negative.")

    bests = sorted(
        candidates,
        key=lambda canonical: candidates[canonical].weight,
        reverse=True,
    )

    if remove_redundants:
        non_redundant_bests: list[str] = []
        for canonical in bests:
            if is_redundant(
                candidate=canonical,
                candidates=candidates,
                selected_candidates=non_redundant_bests,
            ):
                continue
            non_redundant_bests.append(canonical)
            if len(non_redundant_bests) >= n:
                break
        bests = non_redundant_bests

    n_best: list[tuple[str, float]] = []
    for canonical in bests[: min(n, len(bests))]:
        candidate = candidates[canonical]
        phrase = canonical if normalized else candidate.surface_form
        n_best.append((phrase, candidate.weight))

    if len(n_best) < n:
        logger.warning(
            "Not enough candidates to choose from (%s requested, %s given).",
            n,
            len(n_best),
        )

    return n_best
