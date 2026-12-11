"""Pure domain data models for Persian keyphrase visualizations."""

from dataclasses import dataclass

from perke.domain.types import PlotTheme


@dataclass(frozen=True)
class PlotStyle:
    """Visual styling configuration shared across all perke plot renderers.

    Attributes:
        theme: Color palette preset (`"light"` or `"dark"`).
        figsize: Optional `(width, height)` figure dimensions in inches.
        dpi: Export resolution in dots per inch.
        title: Optional custom plot title overriding the default heading.
        font_family: Preferred font family name supporting Persian glyphs.
    """

    theme: PlotTheme = "light"
    figsize: tuple[float, float] | None = None
    dpi: int = 180
    title: str | None = None
    font_family: str | None = None


@dataclass(frozen=True)
class KeyphraseBarChartData:
    """Prepared data for a horizontal keyphrase score bar chart.

    Attributes:
        model_name: Extraction model identifier.
        phrases: Ordered keyphrase labels (highest-scoring first).
        weights: Scores aligned with `phrases`.
        frequencies: Document occurrence counts aligned with `phrases`.
        title: Default chart title.
    """

    model_name: str
    phrases: tuple[str, ...]
    weights: tuple[float, ...]
    frequencies: tuple[int, ...]
    title: str


@dataclass(frozen=True)
class GraphNodeView:
    """Single node entry for a keyphrase or co-occurrence network graph.

    Attributes:
        node_id: Raw graph node identifier.
        label: Human-readable label shown on the plot.
        score: Node importance score used to size the node.
        group: Integer cluster or community identifier for node coloring.
    """

    node_id: str
    label: str
    score: float
    group: int


@dataclass(frozen=True)
class GraphEdgeView:
    """Single edge entry for a network visualization.

    Attributes:
        source: Source node identifier.
        target: Target node identifier.
        weight: Edge strength used for stroke width and opacity.
    """

    source: str
    target: str
    weight: float


@dataclass(frozen=True)
class GraphNetworkPlotData:
    """Prepared graph topology for co-occurrence, topic, or multipartite plots.

    Attributes:
        model_name: Extraction model identifier.
        directed: Whether edges should render with directional arrows.
        nodes: Selected top nodes ordered by descending score.
        edges: Edges connecting nodes in `nodes`.
        positions: Pre-computed 2D layout `(x, y)` coordinates per `node_id`.
        title: Default chart title.
    """

    model_name: str
    directed: bool
    nodes: tuple[GraphNodeView, ...]
    edges: tuple[GraphEdgeView, ...]
    positions: dict[str, tuple[float, float]]
    title: str


@dataclass(frozen=True)
class TopicClusterView:
    """Single topic cluster entry for a TopicRank or MultipartiteRank plot.

    Attributes:
        topic_index: Zero-based topic index.
        representative: Highest-weight representative phrase of the cluster.
        members: Member phrases belonging to this topic cluster.
        score: Aggregate topic importance score.
    """

    topic_index: int
    representative: str
    members: tuple[str, ...]
    score: float


@dataclass(frozen=True)
class TopicClusterPlotData:
    """Prepared data for visualizing hierarchical topic clusters.

    Attributes:
        model_name: Extraction model identifier.
        clusters: Top topic clusters sorted by descending importance score.
        title: Default chart title.
    """

    model_name: str
    clusters: tuple[TopicClusterView, ...]
    title: str


@dataclass(frozen=True)
class PhrasePositionEntry:
    """Occurrence profile of one keyphrase across document token positions.

    Attributes:
        phrase: Surface keyphrase text.
        weight: Final extraction weight.
        offsets: Normalized document positions in `[0.0, 1.0]`.
    """

    phrase: str
    weight: float
    offsets: tuple[float, ...]


@dataclass(frozen=True)
class PositionDistributionPlotData:
    """Prepared data for a document-position dispersion plot.

    Attributes:
        model_name: Extraction model identifier.
        total_tokens: Total token count in the source document.
        entries: Ranked keyphrases with normalized occurrence positions.
        title: Default chart title.
    """

    model_name: str
    total_tokens: int
    entries: tuple[PhrasePositionEntry, ...]
    title: str


@dataclass(frozen=True)
class ModelComparisonPlotData:
    """Prepared heatmap matrix comparing normalized scores across models.

    Attributes:
        model_names: Ordered column labels (extraction model names).
        phrases: Ordered row labels (union of top phrases across models).
        scores: 2D matrix `[phrase_idx][model_idx]` of normalized scores in
            `[0.0, 1.0]`.
        ranks: 2D matrix `[phrase_idx][model_idx]` of 1-based ranks (`0` when
            absent from a model's top-N list).
        title: Default chart title.
    """

    model_names: tuple[str, ...]
    phrases: tuple[str, ...]
    scores: tuple[tuple[float, ...], ...]
    ranks: tuple[tuple[int, ...], ...]
    title: str


@dataclass(frozen=True)
class HighlightToken:
    """Single document token annotated with highlight metadata.

    Attributes:
        text: Surface Persian word.
        score: Normalized highlight intensity in `[0.0, 1.0]`.
        phrase: Matched top keyphrase, or `None` for non-highlighted tokens.
    """

    text: str
    score: float
    phrase: str | None = None


@dataclass(frozen=True)
class TextHighlightPlotData:
    """Prepared token stream for rendering highlighted keyphrases in context.

    Attributes:
        model_name: Extraction model identifier.
        tokens: Ordered document tokens with highlight intensities.
        legend_phrases: Top highlighted `(phrase, weight)` entries for legend.
        title: Default chart title.
    """

    model_name: str
    tokens: tuple[HighlightToken, ...]
    legend_phrases: tuple[tuple[str, float], ...]
    title: str
