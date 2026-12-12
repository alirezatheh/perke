"""Public extractor classes and one-call helper functions for `perke`."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import inject
from matplotlib.figure import Figure

from perke.application.commands.clear_resources_command import ClearResourcesCommand
from perke.application.commands.download_resources_command import (
    DownloadResourcesCommand,
)
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator, ensure_handlers_registered
from perke.application.queries.chunk_grammar_query import ChunkGrammarQuery
from perke.application.queries.compare_models_query import CompareModelsQuery
from perke.application.queries.extract_keyphrases_query import ExtractKeyphrasesQuery
from perke.application.queries.preprocess_text_query import PreprocessTextQuery
from perke.di import ensure_configured
from perke.domain.candidate_domain_service import (
    add_candidate_occurrence,
    filter_candidates,
    filter_candidates_by_maximum_length,
    is_redundant,
    select_candidates_from_spans,
    select_candidates_with_longest_keyword_sequences,
    select_candidates_with_longest_pos_sequences,
    select_candidates_with_longest_sequences,
    select_n_best,
)
from perke.domain.models import (
    Candidate,
    ExtractionResult,
    ModelComparisonResult,
    Sentence,
)
from perke.domain.plotting import PlotStyle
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
    MODEL_NAMES,
    GraphType,
    HierarchicalClusteringLinkageMethod,
    HierarchicalClusteringMetric,
    ModelName,
    TopicHeuristic,
    WordNormalizationMethod,
)
from perke.presentation.plotting import (
    plot_graph,
    plot_keyphrases,
    plot_positions,
    plot_text_highlights,
    plot_topics,
)


def download_resources(force: bool = False) -> Path:
    """Download required Persian POS tagger resources via Hugging Face Hub.

    Args:
        force: Whether to force re-downloading even if cached locally.

    Returns:
        Path to the locally cached POS tagger model file.
    """
    ensure_configured()
    ensure_handlers_registered()
    path: Path = Mediator.send(DownloadResourcesCommand(force=force))
    return path


def clear_resources() -> list[Path]:
    """Delete locally cached perke model files.

    Returns:
        List of deleted file paths.
    """
    ensure_configured()
    ensure_handlers_registered()
    removed: list[Path] = Mediator.send(ClearResourcesCommand())
    return removed


def extract_keyphrases(
    text_or_path: str | Path,
    model: ModelName = "multipartite_rank",
    top_n: int = 10,
    word_normalization_method: WordNormalizationMethod = "stemming",
    universal_pos_tags: bool | None = None,
    stopwords: set[str] | frozenset[str] | None = None,
    remove_redundants: bool = False,
    normalized: bool = False,
) -> ExtractionResult:
    """Extract Persian keyphrases and return an `ExtractionResult`.

    Args:
        text_or_path: Raw Persian text, filepath string, or `pathlib.Path`.
        model: Graph-based model identifier.
        top_n: Number of top keyphrases to return.
        word_normalization_method: Optional word normalization method.
        universal_pos_tags: Optional override for POS tag granularity.
        stopwords: Optional custom stopword vocabulary.
        remove_redundants: Whether to drop redundant sub-phrases.
        normalized: Whether to return canonical forms instead of surface text.

    Returns:
        Completed `ExtractionResult` ready for inspection or plotting.
    """
    ensure_configured()
    ensure_handlers_registered()
    stopword_set = frozenset(stopwords) if stopwords is not None else None
    result: ExtractionResult = Mediator.send(
        ExtractKeyphrasesQuery(
            source=text_or_path,
            model=model,
            top_n=top_n,
            normalization_method=word_normalization_method,
            universal_pos_tags=universal_pos_tags,
            stopwords=stopword_set,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
    )
    return result


def compare_models(
    text_or_path: str | Path,
    models: tuple[ModelName, ...] = MODEL_NAMES,
    top_n: int = 10,
    word_normalization_method: WordNormalizationMethod = "stemming",
    stopwords: set[str] | frozenset[str] | None = None,
    remove_redundants: bool = False,
    normalized: bool = False,
) -> ModelComparisonResult:
    """Run and compare multiple Persian extraction models on one input.

    Args:
        text_or_path: Raw Persian text, filepath string, or `pathlib.Path`.
        models: Ordered tuple of model identifiers to execute.
        top_n: Number of top keyphrases per model.
        word_normalization_method: Optional word normalization method.
        stopwords: Optional custom stopword vocabulary.
        remove_redundants: Whether to drop redundant sub-phrases.
        normalized: Whether to return canonical forms instead of surface text.

    Returns:
        `ModelComparisonResult` usable with `plot_model_comparison`.
    """
    ensure_configured()
    ensure_handlers_registered()
    stopword_set = frozenset(stopwords) if stopwords is not None else None
    result: ModelComparisonResult = Mediator.send(
        CompareModelsQuery(
            source=text_or_path,
            models=models,
            top_n=top_n,
            normalization_method=word_normalization_method,
            stopwords=stopword_set,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
    )
    return result


class Extractor:
    """Base Persian keyphrase extractor exposing step-by-step & plotting APIs.

    Attributes:
        model_name: Short identifier for this extractor model.
        valid_pos_tags: POS tags permitted during candidate selection and graph
            building.
        sentences: Preprocessed `Sentence` list from `load_text`.
        candidates: Candidate dictionary populated by `select_candidates`.
        stopwords: Active stopword vocabulary used for filtering.
        graph: Ranking graph populated by `weight_candidates`, if applicable.
        topics: Topic clusters populated by topic-based extractors.
        topic_ids: Candidate-to-topic index map populated by topic extractors.
        positions: Word position weights populated by `PositionRank`.
    """

    model_name: str = "extractor"

    def __init__(self, valid_pos_tags: set[str] | None = None) -> None:
        """Initialize the base extractor with POS tags and default stopwords.

        Args:
            valid_pos_tags: Optional set of valid POS tags; defaults to
                `{"NOUN", "ADJ"}`.
        """
        ensure_configured()
        self.valid_pos_tags: set[str] = (
            set(valid_pos_tags)
            if valid_pos_tags is not None
            else set(DEFAULT_VALID_POS_TAGS)
        )
        self.sentences: list[Sentence] = []
        self.candidates: dict[str, Candidate] = {}
        preprocessor = cast(ITextPreprocessor, inject.instance(ITextPreprocessor))
        self.stopwords: set[str] = set(preprocessor.get_default_stopwords())
        self.graph: GraphType | None = None
        self.topics: list[list[str]] = []
        self.topic_ids: dict[str, int] = {}
        self.positions: dict[str, float] = {}

    def load_text(
        self,
        input: str | Path,
        word_normalization_method: WordNormalizationMethod = None,
        universal_pos_tags: bool = False,
    ) -> None:
        """Load and preprocess raw Persian text or a UTF-8 text file.

        Args:
            input: Raw Persian text string, filepath string, or `pathlib.Path`.
            word_normalization_method: Optional word normalization method.
            universal_pos_tags: Whether to tag tokens with universal POS tags.
        """
        ensure_configured()
        ensure_handlers_registered()
        sentences: list[Sentence] = Mediator.send(
            PreprocessTextQuery(
                source=input,
                normalization_method=word_normalization_method,
                universal_pos_tags=universal_pos_tags,
            )
        )
        self.sentences = sentences
        self.candidates = {}
        self.graph = None
        self.topics = []
        self.topic_ids = {}
        self.positions = {}

    def add_candidate(
        self,
        words: list[str],
        offset: int,
        pos_tags: list[str],
        normalized_words: list[str],
    ) -> None:
        """Add a single candidate occurrence to `self.candidates`."""
        add_candidate_occurrence(
            candidates=self.candidates,
            words=words,
            offset=offset,
            pos_tags=pos_tags,
            normalized_words=normalized_words,
        )

    def select_candidates_with_longest_sequences(
        self,
        key: Callable[[Sentence], list[str]],
        valid_values: set[str],
    ) -> None:
        """Populate `self.candidates` from maximal `valid_values` runs."""
        self.candidates = select_candidates_with_longest_sequences(
            sentences=self.sentences,
            key=key,
            valid_values=valid_values,
        )

    def select_candidates_with_longest_pos_sequences(
        self,
        valid_pos_tags: set[str] | None = None,
    ) -> None:
        """Populate `self.candidates` from longest runs of valid POS tags."""
        tags = valid_pos_tags if valid_pos_tags is not None else self.valid_pos_tags
        self.candidates = select_candidates_with_longest_pos_sequences(
            sentences=self.sentences,
            valid_pos_tags=tags,
        )

    def select_candidates_with_longest_keyword_sequences(
        self,
        keywords: set[str],
    ) -> None:
        """Populate `self.candidates` from longest normalized keyword runs."""
        self.candidates = select_candidates_with_longest_keyword_sequences(
            sentences=self.sentences,
            keywords=keywords,
        )

    def select_candidates_with_grammar(
        self,
        grammar: str = DEFAULT_PERSIAN_NP_GRAMMAR,
    ) -> None:
        """Populate `self.candidates` using regex noun-phrase chunking."""
        ensure_configured()
        ensure_handlers_registered()
        spans: list[list[tuple[int, int]]] = Mediator.send(
            ChunkGrammarQuery(sentences=self.sentences, grammar=grammar)
        )
        self.candidates = select_candidates_from_spans(self.sentences, spans)

    def filter_candidates(
        self,
        stopwords: set[str] | None = None,
        minimum_characters: int = 3,
        minimum_word_characters: int = 2,
        valid_punctuation_marks: str = "-",
        maximum_length: int = 5,
        alphanumeric_only: bool = True,
        invalid_pos_tags: set[str] | None = None,
    ) -> None:
        """Filter `self.candidates` in place using lexical and length rules."""
        active_stopwords = stopwords if stopwords is not None else self.stopwords
        self.candidates = filter_candidates(
            candidates=self.candidates,
            stopwords=active_stopwords,
            minimum_characters=minimum_characters,
            minimum_word_characters=minimum_word_characters,
            valid_punctuation_marks=valid_punctuation_marks,
            maximum_length=maximum_length,
            alphanumeric_only=alphanumeric_only,
            invalid_pos_tags=invalid_pos_tags,
        )

    def is_redundant(
        self,
        candidate: str,
        selected_candidates: list[str],
        minimum_length: int = 1,
    ) -> bool:
        """Return whether `candidate` is contained in `selected_candidates`."""
        return is_redundant(
            candidate=candidate,
            candidates=self.candidates,
            selected_candidates=selected_candidates,
            minimum_length=minimum_length,
        )

    def get_n_best(
        self,
        n: int = 10,
        remove_redundants: bool = False,
        normalized: bool = False,
    ) -> list[tuple[str, float]]:
        """Return the `n` highest-weighted `(phrase, weight)` pairs."""
        return select_n_best(
            candidates=self.candidates,
            n=n,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )

    def to_result(
        self,
        n: int = 10,
        remove_redundants: bool = False,
        normalized: bool = False,
    ) -> ExtractionResult:
        """Snapshot the current extractor state into an `ExtractionResult`."""
        return ExtractionResult(
            model_name=self.model_name,
            keyphrases=self.get_n_best(
                n=n,
                remove_redundants=remove_redundants,
                normalized=normalized,
            ),
            candidates=dict(self.candidates),
            sentences=list(self.sentences),
            graph=self.graph,
            topics=[list(topic) for topic in self.topics],
            topic_ids=dict(self.topic_ids),
            positions=dict(self.positions),
        )

    def plot_keyphrases(
        self,
        top_n: int = 10,
        output_path: str | Path | None = None,
        style: PlotStyle | None = None,
    ) -> Figure:
        """Render a Persian RTL bar chart for the top keyphrases."""
        return plot_keyphrases(
            result=self.to_result(n=top_n),
            top_n=top_n,
            output_path=output_path,
            style=style,
        )

    def plot_graph(
        self,
        max_nodes: int = 20,
        seed: int = 42,
        output_path: str | Path | None = None,
        style: PlotStyle | None = None,
        max_edges: int | None = None,
        show_topic_members: bool = True,
    ) -> Figure:
        """Render this extractor's word, topic, or multipartite graph."""
        return plot_graph(
            result=self.to_result(n=max_nodes),
            max_nodes=max_nodes,
            seed=seed,
            output_path=output_path,
            style=style,
            max_edges=max_edges,
            show_topic_members=show_topic_members,
        )

    def plot_topics(
        self,
        max_topics: int = 10,
        output_path: str | Path | None = None,
        style: PlotStyle | None = None,
    ) -> Figure:
        """Render topic clusters for TopicRank or MultipartiteRank."""
        return plot_topics(
            result=self.to_result(n=max_topics),
            max_topics=max_topics,
            output_path=output_path,
            style=style,
        )

    def plot_positions(
        self,
        top_n: int = 10,
        output_path: str | Path | None = None,
        style: PlotStyle | None = None,
    ) -> Figure:
        """Render document-position dispersion plot for this extractor."""
        return plot_positions(
            result=self.to_result(n=top_n),
            top_n=top_n,
            output_path=output_path,
            style=style,
        )

    def plot_highlights(
        self,
        top_n: int = 8,
        max_tokens: int = 120,
        output_path: str | Path | None = None,
        style: PlotStyle | None = None,
    ) -> Figure:
        """Render Persian document text with top keyphrases highlighted."""
        return plot_text_highlights(
            result=self.to_result(n=top_n),
            top_n=top_n,
            max_tokens=max_tokens,
            output_path=output_path,
            style=style,
        )


class TextRank(Extractor):
    """TextRank graph-based Persian keyphrase extractor (Mihalcea & Tarau)."""

    model_name: str = "text_rank"

    def select_candidates(self) -> None:
        """Select candidates from longest sequences of valid POS tags."""
        self.select_candidates_with_longest_pos_sequences()

    def weight_candidates(
        self,
        window_size: int = 2,
        top_t_percent: float | None = None,
        normalize_weights: bool = False,
    ) -> None:
        """Weight candidates using TextRank PageRank on the word graph."""
        self.graph, self.candidates = rank_text_rank(
            sentences=self.sentences,
            candidates=self.candidates,
            valid_pos_tags=self.valid_pos_tags,
            window_size=window_size,
            top_t_percent=top_t_percent,
            normalize_weights=normalize_weights,
        )


class SingleRank(Extractor):
    """SingleRank weighted co-occurrence graph extractor (Wan & Xiao)."""

    model_name: str = "single_rank"

    def select_candidates(self) -> None:
        """Select candidates from longest sequences of valid POS tags."""
        self.select_candidates_with_longest_pos_sequences()

    def weight_candidates(
        self,
        window_size: int = 10,
        normalize_weights: bool = False,
    ) -> None:
        """Weight candidates via weighted PageRank on co-occurrence edges."""
        self.graph, self.candidates = rank_single_rank(
            sentences=self.sentences,
            candidates=self.candidates,
            valid_pos_tags=self.valid_pos_tags,
            window_size=window_size,
            normalize_weights=normalize_weights,
        )


class TopicRank(Extractor):
    """TopicRank hierarchical topic-clustering extractor (Bougouin et al.)."""

    model_name: str = "topic_rank"

    def select_candidates(self) -> None:
        """Select longest valid POS sequences and filter stopwords/noise."""
        self.select_candidates_with_longest_pos_sequences()
        self.filter_candidates()

    def weight_candidates(
        self,
        threshold: float = 0.74,
        metric: HierarchicalClusteringMetric = "jaccard",
        linkage_method: HierarchicalClusteringLinkageMethod = "average",
        topic_heuristic: TopicHeuristic = "first_occurring",
    ) -> None:
        """Cluster candidates into topics and weight via PageRank."""
        self.graph, self.topics, self.candidates = rank_topic_rank(
            candidates=self.candidates,
            threshold=threshold,
            metric=metric,
            linkage_method=linkage_method,
            topic_heuristic=topic_heuristic,
        )
        self.topic_ids = {
            key: topic_index
            for topic_index, topic in enumerate(self.topics)
            for key in topic
        }


class PositionRank(Extractor):
    """PositionRank position-biased PageRank extractor (Florescu & Caragea)."""

    model_name: str = "position_rank"

    def __init__(self, valid_pos_tags: set[str] | None = None) -> None:
        """Initialize PositionRank with Persian EZ-aware POS tags."""
        super().__init__(
            valid_pos_tags=(
                set(valid_pos_tags)
                if valid_pos_tags is not None
                else set(DEFAULT_POSITION_RANK_POS_TAGS)
            )
        )

    def select_candidates(
        self,
        grammar: str = DEFAULT_PERSIAN_NP_GRAMMAR,
        maximum_length: int = 3,
    ) -> None:
        """Select grammar-chunked noun phrases up to `maximum_length` words."""
        self.select_candidates_with_grammar(grammar=grammar)
        self.candidates = filter_candidates_by_maximum_length(
            candidates=self.candidates,
            maximum_length=maximum_length,
        )

    def weight_candidates(
        self,
        window_size: int = 10,
        normalize_weights: bool = False,
    ) -> None:
        """Weight candidates with position-biased personalized PageRank."""
        self.graph, self.positions, self.candidates = rank_position_rank(
            sentences=self.sentences,
            candidates=self.candidates,
            valid_pos_tags=self.valid_pos_tags,
            window_size=window_size,
            normalize_weights=normalize_weights,
        )


class MultipartiteRank(Extractor):
    """MultipartiteRank topic-encoded multipartite graph extractor (Boudin)."""

    model_name: str = "multipartite_rank"

    def select_candidates(self) -> None:
        """Select longest valid POS sequences and filter stopwords/noise."""
        self.select_candidates_with_longest_pos_sequences()
        self.filter_candidates()

    def weight_candidates(
        self,
        threshold: float = 0.74,
        metric: HierarchicalClusteringMetric = "jaccard",
        linkage_method: HierarchicalClusteringLinkageMethod = "average",
        alpha: float = 1.1,
    ) -> None:
        """Cluster topics, build multipartite graph, and run PageRank."""
        self.graph, self.topics, self.topic_ids, self.candidates = (
            rank_multipartite_rank(
                candidates=self.candidates,
                threshold=threshold,
                metric=metric,
                linkage_method=linkage_method,
                alpha=alpha,
            )
        )
