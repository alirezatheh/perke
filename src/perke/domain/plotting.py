"""Pure domain data models for Persian keyphrase visualizations."""

from dataclasses import dataclass

from perke.domain.types import (
    GraphEdgeKind,
    GraphMode,
    GraphNodeKind,
    PlotTheme,
)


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
        label: Human-readable surface label shown on the plot.
        score: Node importance score used to size the node.
        group: Zero-based visual cluster or community index for coloring.
        kind: Semantic node role (`"word"`, `"candidate"`, `"topic"`, or
            `"topic_member"`).
        is_representative: Whether this node is a topic representative,
            alpha-boosted lead candidate, or keyphrase anchor word.
        topic_label: Optional compact topic badge (for example `"T1"`).
        position_weight: Optional normalized early-document position weight
            used by `PositionRank`.
        frequency: Document occurrence count for this node.
        degree: Degree of this node in the full ranking graph.
    """

    node_id: str
    label: str
    score: float
    group: int
    kind: GraphNodeKind = "candidate"
    is_representative: bool = False
    topic_label: str | None = None
    position_weight: float | None = None
    frequency: int = 1
    degree: int = 0


@dataclass(frozen=True)
class GraphEdgeView:
    """Single edge entry for a network visualization.

    Attributes:
        source: Source node identifier.
        target: Target node identifier.
        weight: Edge strength used for stroke width and opacity.
        kind: Semantic edge role (`"cooccurrence"`, `"inter_topic"`,
            `"topic_membership"`, or `"multipartite"`).
        highlighted: Whether the edge is among the strongest emphasized links.
    """

    source: str
    target: str
    weight: float
    kind: GraphEdgeKind = "cooccurrence"
    highlighted: bool = False


@dataclass(frozen=True)
class GraphGroupView:
    """Topic cluster or thematic word community rendered on a network plot.

    Attributes:
        group_id: Zero-based visual group index aligned with node `group`.
        badge: Short badge identifier such as `"T1"` or `"C1"`.
        title: Primary representative phrase or hub word of the group.
        score: Aggregate or lead importance score for the group.
        member_labels: Ordered member surface phrases or words in the group.
        node_ids: Displayed node identifiers belonging to this group.
        total_members: Full count of members in the underlying cluster.
        center: Pre-computed 2D center `(x, y)` of the enclosing zone.
        radius: Pre-computed visual radius of the enclosing zone.
    """

    group_id: int
    badge: str
    title: str
    score: float
    member_labels: tuple[str, ...]
    node_ids: tuple[str, ...]
    total_members: int
    center: tuple[float, float]
    radius: float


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
        mode: Model-specific network visualization mode.
        groups: Ordered topic clusters or co-occurrence communities.
        subtitle: Concise description of the graph's visual encoding.
        total_graph_nodes: Total vertices in the full extraction graph.
        total_graph_edges: Total edges in the full extraction graph.
        total_topics: Total topics discovered (0 for word-graph models).
        top_keyphrases: Top extracted `(phrase, weight)` pairs for context.
    """

    model_name: str
    directed: bool
    nodes: tuple[GraphNodeView, ...]
    edges: tuple[GraphEdgeView, ...]
    positions: dict[str, tuple[float, float]]
    title: str
    mode: GraphMode = "word_cooccurrence"
    groups: tuple[GraphGroupView, ...] = ()
    subtitle: str = ""
    total_graph_nodes: int = 0
    total_graph_edges: int = 0
    total_topics: int = 0
    top_keyphrases: tuple[tuple[str, float], ...] = ()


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
