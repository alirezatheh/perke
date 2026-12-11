"""Pure domain builders converting extraction results into plot data models."""

import networkx as nx

from perke.domain.exceptions import InvalidParameterError, PlotError
from perke.domain.models import Candidate, ExtractionResult, ModelComparisonResult
from perke.domain.plotting import (
    GraphEdgeView,
    GraphNetworkPlotData,
    GraphNodeView,
    HighlightToken,
    KeyphraseBarChartData,
    ModelComparisonPlotData,
    PhrasePositionEntry,
    PositionDistributionPlotData,
    TextHighlightPlotData,
    TopicClusterPlotData,
    TopicClusterView,
)
from perke.domain.types import MODEL_DISPLAY_NAMES


def _display_model_name(model_name: str) -> str:
    """Return a clean human-readable model display title."""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def _validate_positive_limit(name: str, value: int) -> None:
    """Ensure a positive integer limit parameter is at least `1`."""
    if value < 1:
        raise InvalidParameterError(f"{name} must be at least 1.")


def _find_candidate_for_phrase(
    phrase: str,
    candidates: dict[str, Candidate],
) -> Candidate | None:
    """Locate the `Candidate` matching either canonical or surface `phrase`."""
    if phrase in candidates:
        return candidates[phrase]
    for candidate in candidates.values():
        if candidate.surface_form == phrase:
            return candidate
    return None


def build_keyphrase_bar_chart_data(
    result: ExtractionResult,
    top_n: int = 10,
) -> KeyphraseBarChartData:
    """Build horizontal bar-chart data from an `ExtractionResult`.

    Args:
        result: Completed extraction result.
        top_n: Maximum number of keyphrases to include.

    Returns:
        Pure `KeyphraseBarChartData` value object.

    Raises:
        InvalidParameterError: When `top_n < 1`.
        PlotError: When `result.keyphrases` is empty.
    """
    _validate_positive_limit("top_n", top_n)
    selected = result.keyphrases[:top_n]
    if not selected:
        raise PlotError("Cannot build keyphrase bar chart: no keyphrases extracted.")

    phrases: list[str] = []
    weights: list[float] = []
    frequencies: list[int] = []
    for phrase, weight in selected:
        candidate = _find_candidate_for_phrase(phrase, result.candidates)
        phrases.append(phrase)
        weights.append(float(weight))
        frequencies.append(candidate.frequency if candidate is not None else 1)

    display = _display_model_name(result.model_name)
    return KeyphraseBarChartData(
        model_name=result.model_name,
        phrases=tuple(phrases),
        weights=tuple(weights),
        frequencies=tuple(frequencies),
        title=f"{display} — Top {len(phrases)} Persian Keyphrases",
    )


def _node_label_and_group(
    node: object,
    result: ExtractionResult,
) -> tuple[str, int]:
    """Resolve readable display label and cluster group for a graph node."""
    if isinstance(node, int) and 0 <= node < len(result.topics):
        topic = result.topics[node]
        best_key = max(topic, key=lambda key: result.candidates[key].weight)
        return result.candidates[best_key].surface_form, node

    key = str(node)
    if key in result.candidates:
        group = result.topic_ids.get(key, 0)
        return result.candidates[key].surface_form, group

    return key, 0


def build_graph_network_plot_data(
    result: ExtractionResult,
    max_nodes: int = 20,
    seed: int = 42,
) -> GraphNetworkPlotData:
    """Build a 2D spring-layout network representation of the ranking graph.

    Args:
        result: Completed extraction result containing `.graph`.
        max_nodes: Maximum number of highest-scoring nodes to display.
        seed: Deterministic random seed for NetworkX spring layout.

    Returns:
        Pure `GraphNetworkPlotData` value object.

    Raises:
        InvalidParameterError: When `max_nodes < 1`.
        PlotError: When `result.graph` is `None` or has no nodes.
    """
    _validate_positive_limit("max_nodes", max_nodes)
    if result.graph is None or result.graph.number_of_nodes() == 0:
        raise PlotError(
            "Cannot build graph plot: extraction result has an empty graph."
        )

    graph = result.graph
    pagerank_scores = nx.pagerank(
        graph,
        alpha=0.85,
        tol=0.0001,
        weight="weight" if nx.is_weighted(graph) else None,
    )
    ranked_nodes = sorted(
        graph.nodes(),
        key=lambda node: float(pagerank_scores.get(node, 0.0)),
        reverse=True,
    )[:max_nodes]

    subgraph = graph.subgraph(ranked_nodes).copy()
    raw_positions = nx.spring_layout(subgraph, seed=seed, k=1.4)

    node_views: list[GraphNodeView] = []
    positions: dict[str, tuple[float, float]] = {}
    for node in ranked_nodes:
        node_id = str(node)
        label, group = _node_label_and_group(node, result)
        node_views.append(
            GraphNodeView(
                node_id=node_id,
                label=label,
                score=float(pagerank_scores.get(node, 0.0)),
                group=group,
            )
        )
        coords = raw_positions[node]
        positions[node_id] = (float(coords[0]), float(coords[1]))

    edges = tuple(
        GraphEdgeView(
            source=str(source),
            target=str(target),
            weight=float(data.get("weight", 1.0)),
        )
        for source, target, data in subgraph.edges(data=True)
    )

    display = _display_model_name(result.model_name)
    return GraphNetworkPlotData(
        model_name=result.model_name,
        directed=isinstance(graph, nx.DiGraph),
        nodes=tuple(node_views),
        edges=edges,
        positions=positions,
        title=f"{display} — Keyphrase Graph ({len(node_views)} Nodes)",
    )


def build_topic_cluster_plot_data(
    result: ExtractionResult,
    max_topics: int = 10,
) -> TopicClusterPlotData:
    """Build topic-cluster visualization data from TopicRank/MultipartiteRank.

    Args:
        result: Completed extraction result with populated `.topics`.
        max_topics: Maximum number of topic clusters to display.

    Returns:
        Pure `TopicClusterPlotData` value object.

    Raises:
        InvalidParameterError: When `max_topics < 1`.
        PlotError: When `result.topics` is empty.
    """
    _validate_positive_limit("max_topics", max_topics)
    if not result.topics:
        raise PlotError(
            "Cannot build topic cluster plot: model did not produce topic clusters. "
            "Use TopicRank or MultipartiteRank."
        )

    clusters: list[TopicClusterView] = []
    for topic_index, topic in enumerate(result.topics):
        ordered_members = sorted(
            topic,
            key=lambda key: result.candidates[key].weight,
            reverse=True,
        )
        representative_key = ordered_members[0]
        score = sum(result.candidates[key].weight for key in ordered_members)
        clusters.append(
            TopicClusterView(
                topic_index=topic_index,
                representative=result.candidates[representative_key].surface_form,
                members=tuple(
                    result.candidates[key].surface_form for key in ordered_members
                ),
                score=float(score),
            )
        )

    clusters.sort(key=lambda item: item.score, reverse=True)
    selected = tuple(clusters[:max_topics])
    display = _display_model_name(result.model_name)
    return TopicClusterPlotData(
        model_name=result.model_name,
        clusters=selected,
        title=f"{display} — Top {len(selected)} Topic Clusters",
    )


def build_position_distribution_plot_data(
    result: ExtractionResult,
    top_n: int = 10,
) -> PositionDistributionPlotData:
    """Build document-position dispersion plot data for top keyphrases.

    Args:
        result: Completed extraction result.
        top_n: Maximum number of keyphrases to plot.

    Returns:
        Pure `PositionDistributionPlotData` value object.

    Raises:
        InvalidParameterError: When `top_n < 1`.
        PlotError: When no keyphrases or tokens exist.
    """
    _validate_positive_limit("top_n", top_n)
    total_tokens = result.total_tokens
    if total_tokens == 0 or not result.keyphrases:
        raise PlotError(
            "Cannot build position distribution plot: empty document or keyphrases."
        )

    denominator = max(total_tokens - 1, 1)
    entries: list[PhrasePositionEntry] = []
    for phrase, weight in result.keyphrases[:top_n]:
        candidate = _find_candidate_for_phrase(phrase, result.candidates)
        raw_offsets = candidate.offsets if candidate is not None else [0]
        normalized_offsets = tuple(
            min(max(offset / denominator, 0.0), 1.0) for offset in raw_offsets
        )
        entries.append(
            PhrasePositionEntry(
                phrase=phrase,
                weight=float(weight),
                offsets=normalized_offsets,
            )
        )

    display = _display_model_name(result.model_name)
    return PositionDistributionPlotData(
        model_name=result.model_name,
        total_tokens=total_tokens,
        entries=tuple(entries),
        title=f"{display} — Keyphrase Positions Across Document",
    )


def build_model_comparison_plot_data(
    comparison: ModelComparisonResult,
    top_n: int = 10,
) -> ModelComparisonPlotData:
    """Build a normalized score heatmap matrix comparing multiple models.

    Args:
        comparison: Multi-model comparison result.
        top_n: Maximum number of union phrases to include as heatmap rows.

    Returns:
        Pure `ModelComparisonPlotData` value object.

    Raises:
        InvalidParameterError: When `top_n < 1`.
        PlotError: When fewer than one model or zero phrases are available.
    """
    _validate_positive_limit("top_n", top_n)
    if not comparison.results:
        raise PlotError("Cannot build comparison plot: no model results provided.")

    model_names = tuple(comparison.results.keys())
    per_model_norm: dict[str, dict[str, float]] = {}
    per_model_rank: dict[str, dict[str, int]] = {}
    aggregate_scores: dict[str, float] = {}

    for model_name, result in comparison.results.items():
        top_items = result.keyphrases[: comparison.top_n]
        max_weight = max((weight for _, weight in top_items), default=0.0)
        norm_map: dict[str, float] = {}
        rank_map: dict[str, int] = {}
        for rank_idx, (phrase, weight) in enumerate(top_items, start=1):
            norm_score = float(weight / max_weight) if max_weight > 0.0 else 0.0
            norm_map[phrase] = norm_score
            rank_map[phrase] = rank_idx
            aggregate_scores[phrase] = aggregate_scores.get(phrase, 0.0) + norm_score
        per_model_norm[model_name] = norm_map
        per_model_rank[model_name] = rank_map

    if not aggregate_scores:
        raise PlotError(
            "Cannot build comparison plot: all models returned zero keyphrases."
        )

    ranked_phrases = sorted(
        aggregate_scores,
        key=lambda phrase: (
            sum(1 for model in model_names if phrase in per_model_rank[model]),
            aggregate_scores[phrase],
        ),
        reverse=True,
    )[:top_n]

    scores = tuple(
        tuple(per_model_norm[model].get(phrase, 0.0) for model in model_names)
        for phrase in ranked_phrases
    )
    ranks = tuple(
        tuple(per_model_rank[model].get(phrase, 0) for model in model_names)
        for phrase in ranked_phrases
    )

    return ModelComparisonPlotData(
        model_names=tuple(_display_model_name(name) for name in model_names),
        phrases=tuple(ranked_phrases),
        scores=scores,
        ranks=ranks,
        title=f"Persian Keyphrase Model Comparison ({len(model_names)} Models)",
    )


def build_text_highlight_plot_data(
    result: ExtractionResult,
    top_n: int = 8,
    max_tokens: int = 120,
) -> TextHighlightPlotData:
    """Build token highlight spans showing keyphrases in document context.

    Args:
        result: Completed extraction result.
        top_n: Number of top keyphrases to highlight in the text.
        max_tokens: Maximum number of leading document tokens to render.

    Returns:
        Pure `TextHighlightPlotData` value object.

    Raises:
        InvalidParameterError: When `top_n < 1` or `max_tokens < 1`.
        PlotError: When the document has no tokens or no keyphrases.
    """
    _validate_positive_limit("top_n", top_n)
    _validate_positive_limit("max_tokens", max_tokens)
    flat_words = [word for sentence in result.sentences for word in sentence.words]
    if not flat_words or not result.keyphrases:
        raise PlotError(
            "Cannot build text highlight plot: empty document or keyphrases."
        )

    selected = result.keyphrases[:top_n]
    max_weight = max((weight for _, weight in selected), default=1.0)
    token_scores: dict[int, tuple[float, str]] = {}

    for phrase, weight in selected:
        normalized_score = float(weight / max_weight) if max_weight > 0.0 else 0.0
        candidate = _find_candidate_for_phrase(phrase, result.candidates)
        if candidate is None:
            continue
        for occurrence_words, start_offset in zip(
            candidate.all_words, candidate.offsets
        ):
            for offset in range(start_offset, start_offset + len(occurrence_words)):
                existing = token_scores.get(offset)
                if existing is None or normalized_score > existing[0]:
                    token_scores[offset] = (normalized_score, phrase)

    tokens = tuple(
        HighlightToken(
            text=word,
            score=token_scores[index][0] if index in token_scores else 0.0,
            phrase=token_scores[index][1] if index in token_scores else None,
        )
        for index, word in enumerate(flat_words[:max_tokens])
    )
    display = _display_model_name(result.model_name)
    return TextHighlightPlotData(
        model_name=result.model_name,
        tokens=tokens,
        legend_phrases=tuple((phrase, float(weight)) for phrase, weight in selected),
        title=f"{display} — Keyphrases Highlighted in Persian Text",
    )
