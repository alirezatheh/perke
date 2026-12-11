"""Unit tests for CQRS query handlers and input resolution."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.queries.chunk_grammar_query import (
    ChunkGrammarQuery,
    ChunkGrammarQueryHandler,
)
from perke.application.queries.compare_models_query import (
    CompareModelsQuery,
    CompareModelsQueryHandler,
)
from perke.application.queries.extract_keyphrases_query import (
    ExtractKeyphrasesQuery,
    ExtractKeyphrasesQueryHandler,
    run_model_on_sentences,
)
from perke.application.queries.preprocess_text_query import (
    PreprocessTextQuery,
    PreprocessTextQueryHandler,
    resolve_input_text,
)
from perke.domain.exceptions import InvalidParameterError, ResourceNotFoundError
from perke.domain.models import Sentence
from perke.domain.types import MODEL_NAMES


def test_resolve_input_text_handles_paths_strings_missing_files_and_os_errors(
    tmp_path: Path,
) -> None:
    """Verify input resolver reads files and falls back to raw text."""
    text_file = tmp_path / "sample.txt"
    text_file.write_text("پردازش زبان طبیعی", encoding="utf-8")

    assert resolve_input_text(text_file) == "پردازش زبان طبیعی"
    assert resolve_input_text(str(text_file)) == "پردازش زبان طبیعی"
    assert resolve_input_text("متن فارسی مستقیم") == "متن فارسی مستقیم"
    assert resolve_input_text("خط اول\nخط دوم") == "خط اول\nخط دوم"

    with pytest.raises(ResourceNotFoundError):
        resolve_input_text(tmp_path / "does_not_exist.txt")

    with patch.object(Path, "is_file", side_effect=OSError("name too long")):
        assert resolve_input_text("پردازش") == "پردازش"


def test_preprocess_and_chunk_grammar_query_handlers(
    sample_sentences: list[Sentence],
) -> None:
    """Verify preprocess and chunk grammar handlers delegate to their ports."""
    preprocessor = MagicMock(spec=ITextPreprocessor)
    preprocessor.preprocess.return_value = sample_sentences
    chunker = MagicMock(spec=IGrammarChunker)
    chunker.chunk_sentences.return_value = [[(0, 2)], [(0, 1)], []]

    preprocess_handler = PreprocessTextQueryHandler(text_preprocessor=preprocessor)
    chunk_handler = ChunkGrammarQueryHandler(grammar_chunker=chunker)

    assert (
        preprocess_handler.handle(
            PreprocessTextQuery(
                source="متن فارسی",
                normalization_method="stemming",
                universal_pos_tags=True,
            )
        )
        == sample_sentences
    )
    assert chunk_handler.handle(
        ChunkGrammarQuery(
            sentences=sample_sentences, grammar="NP: {<NOUN>+}", label="NP"
        )
    ) == [[(0, 2)], [(0, 1)], []]


def test_extract_keyphrases_query_handler_supports_all_five_models_and_errors(
    sample_sentences: list[Sentence],
) -> None:
    """Verify `ExtractKeyphrasesQueryHandler` runs all models and validates."""
    preprocessor = MagicMock(spec=ITextPreprocessor)
    preprocessor.preprocess.return_value = sample_sentences
    preprocessor.get_default_stopwords.return_value = frozenset({"در", "و"})
    chunker = MagicMock(spec=IGrammarChunker)
    chunker.chunk_sentences.return_value = [[(0, 2), (4, 5)], [(0, 1)], [(0, 1)]]
    handler = ExtractKeyphrasesQueryHandler(
        text_preprocessor=preprocessor,
        grammar_chunker=chunker,
    )

    for model_name in MODEL_NAMES:
        result = handler.handle(
            ExtractKeyphrasesQuery(
                source="متن فارسی",
                model=model_name,
                top_n=3,
                stopwords=frozenset({"و"}) if model_name == "topic_rank" else None,
                universal_pos_tags=True if model_name == "text_rank" else None,
                valid_pos_tags=(
                    frozenset({"NOUN", "ADJ"})
                    if model_name == "position_rank"
                    else None
                ),
            )
        )
        assert result.model_name == model_name
        assert len(result.keyphrases) > 0

    with pytest.raises(InvalidParameterError):
        run_model_on_sentences(
            model="unknown_model",  # type: ignore[arg-type]
            sentences=sample_sentences,
            stopwords=frozenset(),
            grammar_chunker=chunker,
        )


def test_compare_models_query_handler_caches_preprocessing_and_validates(
    sample_sentences: list[Sentence],
) -> None:
    """Verify `CompareModelsQueryHandler` preprocesses once per POS mode."""
    preprocessor = MagicMock(spec=ITextPreprocessor)
    preprocessor.preprocess.return_value = sample_sentences
    preprocessor.get_default_stopwords.return_value = frozenset({"در", "و"})
    chunker = MagicMock(spec=IGrammarChunker)
    chunker.chunk_sentences.return_value = [[(0, 2)], [(0, 1)], [(0, 1)]]
    handler = CompareModelsQueryHandler(
        text_preprocessor=preprocessor,
        grammar_chunker=chunker,
    )

    comparison = handler.handle(CompareModelsQuery(source="متن فارسی", top_n=3))

    assert list(comparison.results.keys()) == list(MODEL_NAMES)
    assert preprocessor.preprocess.call_count == 2

    with pytest.raises(InvalidParameterError):
        handler.handle(CompareModelsQuery(source="متن فارسی", models=()))
