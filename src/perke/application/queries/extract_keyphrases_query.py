"""CQRS query for end-to-end keyphrase extraction with any graph model."""

from dataclasses import dataclass
from pathlib import Path

import inject

from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.application.queries.base import IQueryHandler
from perke.application.queries.preprocess_text_query import resolve_input_text
from perke.domain.candidate_domain_service import (
    filter_candidates,
    filter_candidates_by_maximum_length,
    select_candidates_from_spans,
    select_candidates_with_longest_pos_sequences,
    select_n_best,
)
from perke.domain.exceptions import InvalidParameterError
from perke.domain.models import ExtractionResult, Sentence
from perke.domain.ranking_domain_service import (
    rank_multipartite_rank,
    rank_position_rank,
    rank_single_rank,
    rank_text_rank,
    rank_topic_rank,
)
from perke.domain.types import (
    DEFAULT_PERSIAN_NP_GRAMMAR,
    DEFAULT_POSITION_RANK_POS_TAGS,
    DEFAULT_VALID_POS_TAGS,
    HierarchicalClusteringLinkageMethod,
    HierarchicalClusteringMetric,
    ModelName,
    TopicHeuristic,
    WordNormalizationMethod,
)


def default_universal_pos_tags(model: ModelName) -> bool:
    """Return whether `model` uses universal POS tags by default."""
    return model != "position_rank"


def run_model_on_sentences(
    model: ModelName,
    sentences: list[Sentence],
    stopwords: frozenset[str],
    grammar_chunker: IGrammarChunker,
    top_n: int = 10,
    remove_redundants: bool = False,
    normalized: bool = False,
    window_size: int | None = None,
    top_t_percent: float | None = None,
    normalize_weights: bool = False,
    threshold: float = 0.74,
    metric: HierarchicalClusteringMetric = "jaccard",
    linkage_method: HierarchicalClusteringLinkageMethod = "average",
    topic_heuristic: TopicHeuristic = "first_occurring",
    alpha: float = 1.1,
    maximum_length: int = 3,
    grammar: str = DEFAULT_PERSIAN_NP_GRAMMAR,
    valid_pos_tags: frozenset[str] | None = None,
) -> ExtractionResult:
    """Run candidate selection, ranking, and top-N selection on `sentences`.

    Args:
        model: Graph-based extraction model identifier.
        sentences: Preprocessed domain sentences.
        stopwords: Stopword vocabulary for candidate filtering.
        grammar_chunker: Chunking adapter used by grammar-based models.
        top_n: Maximum number of keyphrases to return.
        remove_redundants: Whether to drop redundant sub-phrases.
        normalized: Whether to return canonical forms instead of surface text.
        window_size: Optional co-occurrence window override.
        top_t_percent: Optional top-T keyword ratio for `TextRank`.
        normalize_weights: Whether to divide candidate weight by token count.
        threshold: HAC distance cut-off for topic models.
        metric: HAC distance metric for topic models.
        linkage_method: HAC linkage criterion for topic models.
        topic_heuristic: Topic representative heuristic for `TopicRank`.
        alpha: Position boosting parameter for `MultipartiteRank`.
        maximum_length: Maximum phrase word count for `PositionRank`.
        grammar: Noun-phrase chunking grammar for `PositionRank`.
        valid_pos_tags: Optional override for accepted POS tags.

    Returns:
        Populated `ExtractionResult`.

    Raises:
        InvalidParameterError: When `model` is unknown or parameters invalid.
    """
    pos_tags = (
        valid_pos_tags
        if valid_pos_tags is not None
        else (
            DEFAULT_POSITION_RANK_POS_TAGS
            if model == "position_rank"
            else DEFAULT_VALID_POS_TAGS
        )
    )

    if model == "text_rank":
        candidates = select_candidates_with_longest_pos_sequences(sentences, pos_tags)
        graph, candidates = rank_text_rank(
            sentences=sentences,
            candidates=candidates,
            valid_pos_tags=pos_tags,
            window_size=window_size if window_size is not None else 2,
            top_t_percent=top_t_percent,
            normalize_weights=normalize_weights,
        )
        keyphrases = select_n_best(
            candidates=candidates,
            n=top_n,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
        return ExtractionResult(
            model_name=model,
            keyphrases=keyphrases,
            candidates=candidates,
            sentences=sentences,
            graph=graph,
        )

    if model == "single_rank":
        candidates = select_candidates_with_longest_pos_sequences(sentences, pos_tags)
        graph, candidates = rank_single_rank(
            sentences=sentences,
            candidates=candidates,
            valid_pos_tags=pos_tags,
            window_size=window_size if window_size is not None else 10,
            normalize_weights=normalize_weights,
        )
        keyphrases = select_n_best(
            candidates=candidates,
            n=top_n,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
        return ExtractionResult(
            model_name=model,
            keyphrases=keyphrases,
            candidates=candidates,
            sentences=sentences,
            graph=graph,
        )

    if model == "topic_rank":
        raw_candidates = select_candidates_with_longest_pos_sequences(
            sentences, pos_tags
        )
        candidates = filter_candidates(raw_candidates, stopwords=stopwords)
        graph, topics, candidates = rank_topic_rank(
            candidates=candidates,
            threshold=threshold,
            metric=metric,
            linkage_method=linkage_method,
            topic_heuristic=topic_heuristic,
        )
        topic_ids = {
            key: topic_index
            for topic_index, topic in enumerate(topics)
            for key in topic
        }
        keyphrases = select_n_best(
            candidates=candidates,
            n=top_n,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
        return ExtractionResult(
            model_name=model,
            keyphrases=keyphrases,
            candidates=candidates,
            sentences=sentences,
            graph=graph,
            topics=topics,
            topic_ids=topic_ids,
        )

    if model == "position_rank":
        spans = grammar_chunker.chunk_sentences(sentences=sentences, grammar=grammar)
        raw_candidates = select_candidates_from_spans(sentences, spans)
        candidates = filter_candidates_by_maximum_length(
            raw_candidates,
            maximum_length=maximum_length,
        )
        graph, positions, candidates = rank_position_rank(
            sentences=sentences,
            candidates=candidates,
            valid_pos_tags=pos_tags,
            window_size=window_size if window_size is not None else 10,
            normalize_weights=normalize_weights,
        )
        keyphrases = select_n_best(
            candidates=candidates,
            n=top_n,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
        return ExtractionResult(
            model_name=model,
            keyphrases=keyphrases,
            candidates=candidates,
            sentences=sentences,
            graph=graph,
            positions=positions,
        )

    if model == "multipartite_rank":
        raw_candidates = select_candidates_with_longest_pos_sequences(
            sentences, pos_tags
        )
        candidates = filter_candidates(raw_candidates, stopwords=stopwords)
        graph, topics, topic_ids, candidates = rank_multipartite_rank(
            candidates=candidates,
            threshold=threshold,
            metric=metric,
            linkage_method=linkage_method,
            alpha=alpha,
        )
        keyphrases = select_n_best(
            candidates=candidates,
            n=top_n,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
        return ExtractionResult(
            model_name=model,
            keyphrases=keyphrases,
            candidates=candidates,
            sentences=sentences,
            graph=graph,
            topics=topics,
            topic_ids=topic_ids,
        )

    raise InvalidParameterError(f"Unsupported extraction model: {model}")


@dataclass(frozen=True)
class ExtractKeyphrasesQuery:
    """Query requesting full Persian keyphrase extraction for one model.

    Attributes:
        source: Raw Persian text, filepath string, or `pathlib.Path`.
        model: Extraction model identifier.
        top_n: Number of top keyphrases to return.
        normalization_method: Optional word normalization method.
        universal_pos_tags: Optional override for POS tag granularity.
        stopwords: Optional custom stopword vocabulary.
        remove_redundants: Whether to drop redundant sub-phrases.
        normalized: Whether to return canonical forms instead of surface text.
        window_size: Optional co-occurrence window size override.
        top_t_percent: Optional top-T keyword fraction for `TextRank`.
        normalize_weights: Whether to divide candidate scores by token count.
        threshold: HAC clustering distance threshold for topic models.
        metric: HAC distance metric for topic models.
        linkage_method: HAC linkage criterion for topic models.
        topic_heuristic: Topic representative heuristic for `TopicRank`.
        alpha: First-candidate boost hyper-parameter for `MultipartiteRank`.
        maximum_length: Maximum candidate word count for `PositionRank`.
        grammar: Chunk grammar for `PositionRank`.
        valid_pos_tags: Optional override for valid POS tags.
    """

    source: str | Path
    model: ModelName = "multipartite_rank"
    top_n: int = 10
    normalization_method: WordNormalizationMethod = "stemming"
    universal_pos_tags: bool | None = None
    stopwords: frozenset[str] | None = None
    remove_redundants: bool = False
    normalized: bool = False
    window_size: int | None = None
    top_t_percent: float | None = None
    normalize_weights: bool = False
    threshold: float = 0.74
    metric: HierarchicalClusteringMetric = "jaccard"
    linkage_method: HierarchicalClusteringLinkageMethod = "average"
    topic_heuristic: TopicHeuristic = "first_occurring"
    alpha: float = 1.1
    maximum_length: int = 3
    grammar: str = DEFAULT_PERSIAN_NP_GRAMMAR
    valid_pos_tags: frozenset[str] | None = None


@Mediator.register
class ExtractKeyphrasesQueryHandler(
    IQueryHandler[ExtractKeyphrasesQuery, ExtractionResult]
):
    """Executes `ExtractKeyphrasesQuery` across preprocessing and ranking."""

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

    def handle(self, query: ExtractKeyphrasesQuery) -> ExtractionResult:
        """Implementation of abstract method."""
        use_universal = (
            query.universal_pos_tags
            if query.universal_pos_tags is not None
            else default_universal_pos_tags(query.model)
        )
        text = resolve_input_text(query.source)
        sentences = self._text_preprocessor.preprocess(
            text=text,
            normalization_method=query.normalization_method,
            universal_pos_tags=use_universal,
        )
        stopwords = (
            query.stopwords
            if query.stopwords is not None
            else self._text_preprocessor.get_default_stopwords()
        )
        return run_model_on_sentences(
            model=query.model,
            sentences=sentences,
            stopwords=stopwords,
            grammar_chunker=self._grammar_chunker,
            top_n=query.top_n,
            remove_redundants=query.remove_redundants,
            normalized=query.normalized,
            window_size=query.window_size,
            top_t_percent=query.top_t_percent,
            normalize_weights=query.normalize_weights,
            threshold=query.threshold,
            metric=query.metric,
            linkage_method=query.linkage_method,
            topic_heuristic=query.topic_heuristic,
            alpha=query.alpha,
            maximum_length=query.maximum_length,
            grammar=query.grammar,
            valid_pos_tags=query.valid_pos_tags,
        )
