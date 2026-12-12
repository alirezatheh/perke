"""CQRS query for comparing multiple extraction models on one Persian text."""

from dataclasses import dataclass
from pathlib import Path

import inject

from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.application.queries.base import IQueryHandler
from perke.application.queries.extract_keyphrases_query import (
    default_universal_pos_tags,
    run_model_on_sentences,
)
from perke.application.queries.preprocess_text_query import resolve_input_text
from perke.domain.exceptions import InvalidParameterError
from perke.domain.models import ExtractionResult, ModelComparisonResult, Sentence
from perke.domain.types import MODEL_NAMES, ModelName, WordNormalizationMethod


@dataclass(frozen=True)
class CompareModelsQuery:
    """Query comparing multiple keyphrase extraction models on one input.

    Attributes:
        source: Raw Persian text, filepath string, or `pathlib.Path`.
        models: Ordered tuple of model identifiers to compare.
        top_n: Top-N cut-off for each model.
        normalization_method: Word normalization applied during preprocessing.
        stopwords: Optional custom stopword vocabulary.
        remove_redundants: Whether to drop redundant sub-phrases.
        normalized: Whether to return canonical forms instead of surface text.
    """

    source: str | Path
    models: tuple[ModelName, ...] = MODEL_NAMES
    top_n: int = 10
    normalization_method: WordNormalizationMethod = "stemming"
    stopwords: frozenset[str] | None = None
    remove_redundants: bool = False
    normalized: bool = False


@Mediator.register
class CompareModelsQueryHandler(
    IQueryHandler[CompareModelsQuery, ModelComparisonResult]
):
    """Executes `CompareModelsQuery` while reusing preprocessed sentences."""

    @inject.autoparams()
    def __init__(
        self,
        text_preprocessor: ITextPreprocessor,
        grammar_chunker: IGrammarChunker,
    ) -> None:
        """Initialize the handler with NLP preprocessing and chunking ports.

        Args:
            text_preprocessor: Persian text preprocessing service.
            grammar_chunker: Syntactic grammar chunking service.
        """
        self._text_preprocessor = text_preprocessor
        self._grammar_chunker = grammar_chunker

    def handle(self, query: CompareModelsQuery) -> ModelComparisonResult:
        """Implementation of abstract method."""
        if not query.models:
            raise InvalidParameterError(
                "At least one model must be provided to compare."
            )

        text = resolve_input_text(query.source)
        stopwords = (
            query.stopwords
            if query.stopwords is not None
            else self._text_preprocessor.get_default_stopwords()
        )
        sentence_cache: dict[bool, list[Sentence]] = {}
        results: dict[str, ExtractionResult] = {}

        for model in query.models:
            use_universal = default_universal_pos_tags(model)
            if use_universal not in sentence_cache:
                sentence_cache[use_universal] = self._text_preprocessor.preprocess(
                    text=text,
                    normalization_method=query.normalization_method,
                    universal_pos_tags=use_universal,
                )
            results[model] = run_model_on_sentences(
                model=model,
                sentences=sentence_cache[use_universal],
                stopwords=stopwords,
                grammar_chunker=self._grammar_chunker,
                top_n=query.top_n,
                remove_redundants=query.remove_redundants,
                normalized=query.normalized,
            )

        return ModelComparisonResult(results=results, top_n=query.top_n)
