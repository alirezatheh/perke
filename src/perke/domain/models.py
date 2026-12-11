"""Core domain entities and value objects for Persian keyphrase extraction."""

from dataclasses import dataclass, field

from perke.domain.types import GraphType


@dataclass
class Sentence:
    """Represents a tokenized, POS-tagged, and normalized Persian sentence.

    Attributes:
        words: Surface words of the sentence in order.
        pos_tags: Part-of-speech tags aligned with `words`.
        normalized_words: Stemmed, lemmatized, or raw words aligned with
            `words`.
    """

    words: list[str]
    pos_tags: list[str]
    normalized_words: list[str]

    @property
    def length(self) -> int:
        """Return the number of tokens in the sentence."""
        return len(self.words)


@dataclass
class Candidate:
    """Represents a keyphrase candidate aggregated across its occurrences.

    Attributes:
        all_words: Surface word lists for every occurrence of the candidate.
        offsets: Starting token offsets in the flattened document for every
            occurrence.
        all_pos_tags: POS tag lists for every occurrence of the candidate.
        normalized_words: Normalized tokens forming the canonical key.
        weight: Final ranking score assigned by a weighting algorithm.
    """

    all_words: list[list[str]] = field(default_factory=list)
    offsets: list[int] = field(default_factory=list)
    all_pos_tags: list[list[str]] = field(default_factory=list)
    normalized_words: list[str] = field(default_factory=list)
    weight: float = 0.0

    @property
    def length(self) -> int:
        """Return the number of normalized tokens in the candidate."""
        return len(self.normalized_words)

    @property
    def frequency(self) -> int:
        """Return the number of occurrences recorded for the candidate."""
        return len(self.all_words)

    @property
    def first_offset(self) -> int:
        """Return the earliest document token offset, or `0` if empty."""
        if not self.offsets:
            return 0
        return min(self.offsets)

    @property
    def surface_form(self) -> str:
        """Return the first occurring surface phrase joined with spaces."""
        if not self.all_words:
            return self.canonical_form
        return " ".join(self.all_words[0])

    @property
    def canonical_form(self) -> str:
        """Return the normalized canonical phrase joined with spaces."""
        return " ".join(self.normalized_words)

    def add_occurrence(
        self,
        words: list[str],
        offset: int,
        pos_tags: list[str],
        normalized_words: list[str],
    ) -> None:
        """Record a new occurrence of the candidate.

        Args:
            words: Surface words of this occurrence.
            offset: Starting token offset in the flattened document.
            pos_tags: POS tags assigned to `words`.
            normalized_words: Normalized words of this occurrence.
        """
        self.all_words.append(words)
        self.offsets.append(offset)
        self.all_pos_tags.append(pos_tags)
        self.normalized_words = normalized_words


@dataclass(frozen=True)
class ExtractionResult:
    """Snapshot of a completed keyphrase extraction run.

    Attributes:
        model_name: Name of the extraction model that produced this result.
        keyphrases: Ranked list of `(phrase, weight)` pairs.
        candidates: Mapping from canonical candidate key to `Candidate`.
        sentences: Preprocessed sentences of the input document.
        graph: Graph constructed during candidate weighting, if applicable.
        topics: Clustered candidate groups for topic-based models.
        topic_ids: Mapping from canonical candidate key to topic index.
        positions: Normalized inverse-position weights for `PositionRank`.
    """

    model_name: str
    keyphrases: list[tuple[str, float]]
    candidates: dict[str, Candidate]
    sentences: list[Sentence]
    graph: GraphType | None = None
    topics: list[list[str]] = field(default_factory=list)
    topic_ids: dict[str, int] = field(default_factory=dict)
    positions: dict[str, float] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Return the total number of tokens across all sentences."""
        return sum(sentence.length for sentence in self.sentences)


@dataclass(frozen=True)
class ModelComparisonResult:
    """Side-by-side extraction results across multiple models on one document.

    Attributes:
        results: Ordered mapping from model name to `ExtractionResult`.
        top_n: Requested top-N cut-off per model.
    """

    results: dict[str, ExtractionResult]
    top_n: int
