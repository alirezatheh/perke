"""Pure domain builders converting extraction results into plot data models."""

import math
from collections import Counter
from collections.abc import Sequence

import networkx as nx

from perke.domain.exceptions import InvalidParameterError, PlotError
from perke.domain.models import (
    Candidate,
    ExtractionResult,
    ModelComparisonResult,
    Sentence,
)
from perke.domain.plotting import (
    GraphEdgeView,
    GraphGroupView,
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
from perke.domain.types import MODEL_DISPLAY_NAMES, GraphEdgeKind, GraphType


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


def _build_surface_word_stats(
    sentences: Sequence[Sentence],
) -> tuple[dict[str, str], dict[str, int]]:
    """Map normalized words to their most frequent surface form and count."""
    surface_counts: dict[str, Counter[str]] = {}
    totals: dict[str, int] = {}
    for sentence in sentences:
        for surface, normalized in zip(sentence.words, sentence.normalized_words):
            totals[normalized] = totals.get(normalized, 0) + 1
            counter = surface_counts.setdefault(normalized, Counter())
            counter[surface] += 1

    surface_map = {
        normalized: counter.most_common(1)[0][0]
        for normalized, counter in surface_counts.items()
    }
    return surface_map, totals


def _compute_graph_pagerank(
    graph: GraphType,
    personalization: dict[str, float] | None = None,
) -> dict[object, float]:
    """Compute weighted or personalized PageRank scores for `graph`."""
    weight_key = "weight" if nx.is_weighted(graph) else None
    filtered_personalization: dict[object, float] | None = None
    if personalization:
        filtered: dict[object, float] = {
            node: float(weight)
            for node, weight in personalization.items()
            if node in graph and weight > 0.0
        }
        if filtered:
            filtered_personalization = filtered

    raw_scores = nx.pagerank(
        graph,
        alpha=0.85,
        tol=0.0001,
        weight=weight_key,
        personalization=filtered_personalization,
    )
    return {node: float(score) for node, score in raw_scores.items()}


def _prune_graph_edges(
    raw_edges: list[tuple[str, str, float]],
    node_ids: list[str],
    directed: bool,
    kind: GraphEdgeKind,
    max_edges: int | None,
    preferred_targets: set[str],
) -> tuple[GraphEdgeView, ...]:
    """Prune dense graph edges while preserving each node's strongest links."""
    if not raw_edges:
        return ()

    sorted_edges = sorted(
        raw_edges,
        key=lambda item: (-item[2], item[0], item[1]),
    )
    default_limit = max(16, min(len(sorted_edges), int(len(node_ids) * 2.2)))
    limit = max_edges if max_edges is not None else default_limit

    if len(sorted_edges) <= limit:
        kept = sorted_edges
    else:
        kept = _select_balanced_edges(sorted_edges, directed, limit)

    highlight_count = min(len(kept), min(6, max(2, len(kept) // 4)))
    ranked_for_highlight = sorted(
        kept,
        key=lambda item: (item[1] in preferred_targets, item[2]),
        reverse=True,
    )
    highlighted_keys = {
        (src, dst) for src, dst, _ in ranked_for_highlight[:highlight_count]
    }
    return tuple(
        GraphEdgeView(
            source=src,
            target=dst,
            weight=weight,
            kind=kind,
            highlighted=(src, dst) in highlighted_keys,
        )
        for src, dst, weight in kept
    )


def _select_balanced_edges(
    sorted_edges: list[tuple[str, str, float]],
    directed: bool,
    limit: int,
) -> list[tuple[str, str, float]]:
    """Keep up to two strongest edges per node, then fill by global weight."""
    kept: list[tuple[str, str, float]] = []
    seen: set[tuple[str, str]] = set()
    per_node_counts: dict[str, int] = {}

    for src, dst, weight in sorted_edges:
        if len(kept) >= limit:
            break
        key = (src, dst)
        if directed:
            needs_edge = per_node_counts.get(dst, 0) < 2
            endpoints: tuple[str, ...] = (dst,)
        else:
            needs_edge = (
                per_node_counts.get(src, 0) < 2 or per_node_counts.get(dst, 0) < 2
            )
            endpoints = (src, dst)
        if needs_edge:
            kept.append((src, dst, weight))
            seen.add(key)
            for node in endpoints:
                per_node_counts[node] = per_node_counts.get(node, 0) + 1

    remaining = limit - len(kept)
    if remaining > 0:
        extra = [edge for edge in sorted_edges if (edge[0], edge[1]) not in seen]
        kept.extend(extra[:remaining])

    return kept


def _arrange_groups_on_ellipse(
    member_counts: list[int],
    rx: float = 3.25,
    ry: float = 2.5,
) -> list[tuple[float, float, float]]:
    """Place cluster centers on an ellipse weighted by cluster size."""
    count = len(member_counts)
    if count == 1:
        return [(0.0, 0.0, math.pi / 2.0)]
    if count == 2:
        return [(-2.0, 0.0, math.pi), (2.0, 0.0, 0.0)]

    weights = [1.0 + 0.35 * max(size - 1, 0) for size in member_counts]
    total_weight = sum(weights)
    cumulative = 0.0
    anchors: list[tuple[float, float, float]] = []
    for weight in weights:
        midpoint = (cumulative + 0.5 * weight) / total_weight
        cumulative += weight
        angle = math.pi / 2.0 - 2.0 * math.pi * midpoint
        anchors.append((rx * math.cos(angle), ry * math.sin(angle), angle))
    return anchors


def _enclosing_circle(
    coords: list[tuple[float, float]],
    padding: float,
) -> tuple[tuple[float, float], float]:
    """Compute a clean enclosing center and radius for a group of 2D points."""
    cx = sum(x for x, _ in coords) / len(coords)
    cy = sum(y for _, y in coords) / len(coords)
    radius = max(math.hypot(x - cx, y - cy) for x, y in coords) + padding
    return (cx, cy), radius


def _place_topic_cluster_nodes(
    center_x: float,
    center_y: float,
    outward_angle: float,
    node_ids: list[str],
    lead_inward_shift: float,
    satellite_radius: float,
) -> tuple[dict[str, tuple[float, float]], tuple[float, float], float]:
    """Place a lead node and optional outward satellite arc inside a topic."""
    if len(node_ids) == 1:
        pos = (center_x, center_y)
        return {node_ids[0]: pos}, pos, 0.48

    lead_x = center_x - lead_inward_shift * math.cos(outward_angle)
    lead_y = center_y - lead_inward_shift * math.sin(outward_angle)
    local_positions: dict[str, tuple[float, float]] = {
        node_ids[0]: (lead_x, lead_y),
    }

    satellites = node_ids[1:]
    sat_count = len(satellites)
    span = min(1.45, 0.58 * max(sat_count - 1, 0))
    for sat_idx, sat_id in enumerate(satellites):
        if sat_count == 1:
            sat_angle = outward_angle
        else:
            offset = -0.5 * span + span * (sat_idx / (sat_count - 1))
            sat_angle = outward_angle + offset
        local_positions[sat_id] = (
            center_x + satellite_radius * math.cos(sat_angle),
            center_y + satellite_radius * math.sin(sat_angle),
        )

    center, radius = _enclosing_circle(list(local_positions.values()), 0.44)
    return local_positions, center, radius


def _select_topic_members_budget(
    ordered_topics: list[tuple[int, list[str], float]],
    max_nodes: int,
    show_topic_members: bool,
    max_topics_with_members: int = 7,
    max_members_per_topic: int = 4,
) -> list[tuple[int, list[str], float]]:
    """Allocate `max_nodes` across top topics and their member candidates."""
    if not show_topic_members or max_nodes <= 1:
        return [
            (tid, [members[0]], score)
            for tid, members, score in ordered_topics[:max_nodes]
        ]

    probe_count = min(len(ordered_topics), max_topics_with_members, max_nodes)
    has_multi_member = any(
        len(members) > 1 for _, members, _ in ordered_topics[:probe_count]
    )
    if not has_multi_member:
        return [
            (tid, [members[0]], score)
            for tid, members, score in ordered_topics[:max_nodes]
        ]

    selected_lists = [[members[0]] for _, members, _ in ordered_topics[:probe_count]]
    used = probe_count
    for depth in range(1, max_members_per_topic):
        for idx in range(probe_count):
            if used >= max_nodes:
                break
            full_members = ordered_topics[idx][1]
            if depth < len(full_members):
                selected_lists[idx].append(full_members[depth])
                used += 1

    result_topics: list[tuple[int, list[str], float]] = [
        (ordered_topics[idx][0], selected_lists[idx], ordered_topics[idx][2])
        for idx in range(probe_count)
    ]

    extra_cap = min(len(ordered_topics), max_topics_with_members + 2)
    for idx in range(probe_count, extra_cap):
        if used >= max_nodes:
            break
        tid, members, score = ordered_topics[idx]
        result_topics.append((tid, [members[0]], score))
        used += 1

    return result_topics


def _is_topic_graph(result: ExtractionResult, graph: GraphType) -> bool:
    """Return True when `graph` vertices are integer topic indices."""
    return bool(result.topics) and all(
        isinstance(node, int) and 0 <= node < len(result.topics)
        for node in graph.nodes()
    )


def _is_multipartite_graph(result: ExtractionResult, graph: GraphType) -> bool:
    """Return True when `graph` partitions candidate nodes across topics."""
    return (
        bool(result.topics)
        and bool(result.topic_ids)
        and any(str(node) in result.topic_ids for node in graph.nodes())
    )


def _build_topic_graph_data(
    result: ExtractionResult,
    graph: GraphType,
    max_nodes: int,
    max_edges: int | None,
    show_topic_members: bool,
) -> GraphNetworkPlotData:
    """Build TopicRank network data showing topic hubs and member phrases."""
    pagerank_scores = _compute_graph_pagerank(graph)
    ordered_topics: list[tuple[int, list[str], float]] = []
    full_topic_members: dict[int, list[str]] = {}

    for topic_idx in graph.nodes():
        tid = int(topic_idx)
        topic = result.topics[tid]
        sorted_members = sorted(
            topic,
            key=lambda key: (
                -result.candidates[key].weight,
                -result.candidates[key].frequency,
                result.candidates[key].first_offset,
            ),
        )
        full_topic_members[tid] = sorted_members
        ordered_topics.append((tid, sorted_members, pagerank_scores[topic_idx]))

    ordered_topics.sort(key=lambda item: (-item[2], item[0]))
    selected = _select_topic_members_budget(
        ordered_topics,
        max_nodes=max_nodes,
        show_topic_members=show_topic_members,
    )

    anchors = _arrange_groups_on_ellipse(
        [len(members) for _, members, _ in selected],
        rx=3.65,
        ry=2.75,
    )

    node_views: list[GraphNodeView] = []
    groups: list[GraphGroupView] = []
    positions: dict[str, tuple[float, float]] = {}
    membership_edges: list[GraphEdgeView] = []
    selected_topic_ids: list[int] = []

    for visual_idx, ((tid, chosen_keys, topic_score), anchor) in enumerate(
        zip(selected, anchors)
    ):
        badge = f"T{visual_idx + 1}"
        selected_topic_ids.append(tid)
        hub_id = str(tid)
        cluster_node_ids = (
            [hub_id]
            + [f"topic:{tid}:{member_key}" for member_key in chosen_keys[1:]]
        )
        local_pos, center, radius = _place_topic_cluster_nodes(
            center_x=anchor[0],
            center_y=anchor[1],
            outward_angle=anchor[2],
            node_ids=cluster_node_ids,
            lead_inward_shift=0.26,
            satellite_radius=0.88,
        )
        positions.update(local_pos)

        rep_candidate = result.candidates[chosen_keys[0]]
        node_views.append(
            GraphNodeView(
                node_id=hub_id,
                label=rep_candidate.surface_form,
                score=topic_score,
                group=visual_idx,
                kind="topic",
                is_representative=True,
                topic_label=badge,
                frequency=rep_candidate.frequency,
                degree=int(graph.degree(tid)),
            )
        )

        for member_key, sat_id in zip(chosen_keys[1:], cluster_node_ids[1:]):
            member_cand = result.candidates[member_key]
            sat_score = max(
                float(member_cand.weight),
                topic_score * 0.42,
            )
            node_views.append(
                GraphNodeView(
                    node_id=sat_id,
                    label=member_cand.surface_form,
                    score=sat_score,
                    group=visual_idx,
                    kind="topic_member",
                    is_representative=False,
                    topic_label=badge,
                    frequency=member_cand.frequency,
                    degree=1,
                )
            )
            membership_edges.append(
                GraphEdgeView(
                    source=hub_id,
                    target=sat_id,
                    weight=float(member_cand.frequency),
                    kind="topic_membership",
                    highlighted=False,
                )
            )

        all_members = full_topic_members[tid]
        groups.append(
            GraphGroupView(
                group_id=visual_idx,
                badge=badge,
                title=rep_candidate.surface_form,
                score=topic_score,
                member_labels=tuple(
                    result.candidates[key].surface_form for key in all_members
                ),
                node_ids=tuple(cluster_node_ids),
                total_members=len(all_members),
                center=center,
                radius=radius,
            )
        )

    topic_subgraph = graph.subgraph(selected_topic_ids)
    raw_inter_edges = [
        (str(src), str(dst), float(data.get("weight", 1.0)))
        for src, dst, data in topic_subgraph.edges(data=True)
    ]
    inter_edges = _prune_graph_edges(
        raw_edges=raw_inter_edges,
        node_ids=[str(tid) for tid in selected_topic_ids],
        directed=False,
        kind="inter_topic",
        max_edges=max_edges,
        preferred_targets=set(),
    )

    display = _display_model_name(result.model_name)
    return GraphNetworkPlotData(
        model_name=result.model_name,
        directed=False,
        nodes=tuple(node_views),
        edges=inter_edges + tuple(membership_edges),
        positions=positions,
        title=f"{display} — Topic-Cluster Network ({len(groups)} Topics)",
        mode="topic_graph",
        groups=tuple(groups),
        subtitle=(
            "Shaded zones = HAC Topics  ·  "
            "Gold ring = Topic Representative  ·  "
            "Dashed spokes = Clustered Candidates"
        ),
        total_graph_nodes=graph.number_of_nodes(),
        total_graph_edges=graph.number_of_edges(),
        total_topics=len(result.topics),
        top_keyphrases=tuple(result.keyphrases[:5]),
    )


def _build_multipartite_graph_data(
    result: ExtractionResult,
    graph: GraphType,
    max_nodes: int,
    max_edges: int | None,
    show_topic_members: bool,
) -> GraphNetworkPlotData:
    """Build MultipartiteRank network showing topic partitions and leads."""
    pagerank_scores = _compute_graph_pagerank(graph)
    grouped_nodes: dict[int, list[str]] = {}
    for raw_node in graph.nodes():
        key = str(raw_node)
        tid = result.topic_ids.get(key, -1)
        grouped_nodes.setdefault(tid, []).append(key)

    ordered_topics: list[tuple[int, list[str], float]] = []
    full_topic_members: dict[int, list[str]] = {}
    boosted_by_topic: dict[int, str] = {}

    for tid, members in grouped_nodes.items():
        if len(members) > 1:
            boosted_key = min(
                members,
                key=lambda key: (
                    (
                        result.candidates[key].first_offset
                        if key in result.candidates
                        else 0
                    ),
                    -pagerank_scores.get(key, 0.0),
                ),
            )
        else:
            boosted_key = members[0]
        boosted_by_topic[tid] = boosted_key

        others = sorted(
            (key for key in members if key != boosted_key),
            key=lambda key: (-pagerank_scores.get(key, 0.0), key),
        )
        ordered_members = [boosted_key, *others]
        full_topic_members[tid] = ordered_members
        topic_score = max(pagerank_scores.get(key, 0.0) for key in members)
        ordered_topics.append((tid, ordered_members, topic_score))

    ordered_topics.sort(key=lambda item: (-item[2], item[0]))
    selected = _select_topic_members_budget(
        ordered_topics,
        max_nodes=max_nodes,
        show_topic_members=show_topic_members,
    )

    anchors = _arrange_groups_on_ellipse(
        [len(members) for _, members, _ in selected],
        rx=3.75,
        ry=2.85,
    )

    node_views: list[GraphNodeView] = []
    groups: list[GraphGroupView] = []
    positions: dict[str, tuple[float, float]] = {}
    selected_keys: list[str] = []
    boosted_keys: set[str] = set()

    for visual_idx, ((tid, chosen_keys, topic_score), anchor) in enumerate(
        zip(selected, anchors)
    ):
        badge = f"T{visual_idx + 1}"
        local_pos, center, radius = _place_topic_cluster_nodes(
            center_x=anchor[0],
            center_y=anchor[1],
            outward_angle=anchor[2],
            node_ids=chosen_keys,
            lead_inward_shift=0.34,
            satellite_radius=0.88,
        )
        positions.update(local_pos)

        boosted_key = boosted_by_topic[tid]
        boosted_keys.add(boosted_key)
        for key in chosen_keys:
            selected_keys.append(key)
            cand = result.candidates.get(key)
            label = cand.surface_form if cand is not None else key
            freq = cand.frequency if cand is not None else 1
            node_views.append(
                GraphNodeView(
                    node_id=key,
                    label=label,
                    score=pagerank_scores.get(key, 0.0),
                    group=visual_idx,
                    kind="candidate",
                    is_representative=(key == boosted_key),
                    topic_label=badge,
                    frequency=freq,
                    degree=int(graph.degree(key)),
                )
            )

        all_members = full_topic_members[tid]
        lead_cand = result.candidates.get(boosted_key)
        lead_title = lead_cand.surface_form if lead_cand is not None else boosted_key
        groups.append(
            GraphGroupView(
                group_id=visual_idx,
                badge=badge,
                title=lead_title,
                score=topic_score,
                member_labels=tuple(
                    (
                        result.candidates[key].surface_form
                        if key in result.candidates
                        else key
                    )
                    for key in all_members
                ),
                node_ids=tuple(chosen_keys),
                total_members=len(all_members),
                center=center,
                radius=radius,
            )
        )

    subgraph = graph.subgraph(selected_keys)
    raw_edges = [
        (str(src), str(dst), float(data.get("weight", 1.0)))
        for src, dst, data in subgraph.edges(data=True)
    ]
    directed = isinstance(graph, nx.DiGraph)
    edges = _prune_graph_edges(
        raw_edges=raw_edges,
        node_ids=selected_keys,
        directed=directed,
        kind="multipartite",
        max_edges=max_edges,
        preferred_targets=boosted_keys,
    )

    display = _display_model_name(result.model_name)
    return GraphNetworkPlotData(
        model_name=result.model_name,
        directed=directed,
        nodes=tuple(node_views),
        edges=edges,
        positions=positions,
        title=(
            f"{display} — k-Partite Topic Network "
            f"({len(node_views)} Candidates, {len(groups)} Topics)"
        ),
        mode="multipartite",
        groups=tuple(groups),
        subtitle=(
            "Shaded zones = Topic Partitions (zero intra-topic edges)  ·  "
            "Gold ring = Alpha-Boosted Lead Candidate"
        ),
        total_graph_nodes=graph.number_of_nodes(),
        total_graph_edges=graph.number_of_edges(),
        total_topics=len(result.topics),
        top_keyphrases=tuple(result.keyphrases[:5]),
    )


def _extract_anchor_words(result: ExtractionResult) -> set[str]:
    """Return normalized words belonging to the top five keyphrases."""
    anchors: set[str] = set()
    for phrase, _ in result.keyphrases[:5]:
        candidate = _find_candidate_for_phrase(phrase, result.candidates)
        if candidate is not None:
            anchors.update(candidate.normalized_words)
    return anchors


def _seed_community_positions(
    ordered_communities: list[list[object]],
) -> tuple[dict[object, tuple[float, float]], dict[str, int]]:
    """Seed initial 2D coordinates and group indices for word communities."""
    anchors = _arrange_groups_on_ellipse(
        [len(members) for members in ordered_communities],
        rx=2.8,
        ry=2.15,
    )
    init_pos: dict[object, tuple[float, float]] = {}
    node_groups: dict[str, int] = {}

    for group_idx, (members, (cx, cy, _)) in enumerate(
        zip(ordered_communities, anchors)
    ):
        spread = 0.0 if len(members) == 1 else 0.65
        for m_idx, node in enumerate(members):
            node_groups[str(node)] = group_idx
            angle = 2.0 * math.pi * m_idx / len(members)
            init_pos[node] = (
                cx + spread * math.cos(angle),
                cy + spread * math.sin(angle),
            )
    return init_pos, node_groups


def _build_community_groups(
    ordered_communities: list[list[object]],
    positions: dict[str, tuple[float, float]],
    pagerank_scores: dict[object, float],
    surface_labels: dict[str, str],
) -> tuple[GraphGroupView, ...]:
    """Create `GraphGroupView` entries for detected word communities."""
    groups: list[GraphGroupView] = []
    for group_idx, members in enumerate(ordered_communities):
        member_ids = [str(node) for node in members]
        coords = [positions[node_id] for node_id in member_ids]
        center, radius = _enclosing_circle(coords, padding=0.34)
        labels = tuple(surface_labels[node_id] for node_id in member_ids)
        groups.append(
            GraphGroupView(
                group_id=group_idx,
                badge=f"C{group_idx + 1}",
                title=labels[0],
                score=pagerank_scores.get(members[0], 0.0),
                member_labels=labels,
                node_ids=tuple(member_ids),
                total_members=len(member_ids),
                center=center,
                radius=radius,
            )
        )
    return tuple(groups)


def _layout_word_communities(
    subgraph: GraphType,
    ranked_nodes: list[object],
    pagerank_scores: dict[object, float],
    surface_labels: dict[str, str],
    seed: int,
) -> tuple[
    dict[str, int],
    dict[str, tuple[float, float]],
    tuple[GraphGroupView, ...],
]:
    """Detect co-occurrence communities and build a community-seeded layout."""
    undirected = subgraph.to_undirected()
    if undirected.number_of_edges() == 0:
        raw_pos = nx.spring_layout(undirected, seed=seed, k=1.5)
        empty_positions = {
            str(node): (float(raw_pos[node][0]) * 2.4, float(raw_pos[node][1]) * 2.0)
            for node in ranked_nodes
        }
        return {str(node): 0 for node in ranked_nodes}, empty_positions, ()

    connected_nodes = [node for node in ranked_nodes if undirected.degree(node) > 0]
    isolated_nodes = [node for node in ranked_nodes if undirected.degree(node) == 0]
    connected_graph = undirected.subgraph(connected_nodes)
    weight_key = "weight" if nx.is_weighted(connected_graph) else None
    raw_communities = list(
        nx.community.greedy_modularity_communities(
            connected_graph,
            weight=weight_key,
        )
    )
    ordered_communities = sorted(
        (
            sorted(
                community,
                key=lambda node: (-pagerank_scores.get(node, 0.0), str(node)),
            )
            for community in raw_communities
        ),
        key=lambda members: (
            -(len(members) > 1),
            -pagerank_scores.get(members[0], 0.0),
            -len(members),
        ),
    )

    init_pos, node_groups = _seed_community_positions(ordered_communities)
    refined = nx.spring_layout(
        connected_graph,
        pos=init_pos,
        k=1.65,
        iterations=24,
        seed=seed,
        scale=2.65,
    )
    positions: dict[str, tuple[float, float]] = {
        str(node): (float(refined[node][0]), float(refined[node][1]))
        for node in connected_nodes
    }

    if isolated_nodes:
        iso_group_id = len(ordered_communities)
        for iso_idx, node in enumerate(isolated_nodes):
            angle = math.pi / 2.0 - 2.0 * math.pi * (iso_idx / len(isolated_nodes))
            positions[str(node)] = (3.55 * math.cos(angle), 2.75 * math.sin(angle))
            node_groups[str(node)] = iso_group_id

    groups = _build_community_groups(
        ordered_communities=ordered_communities,
        positions=positions,
        pagerank_scores=pagerank_scores,
        surface_labels=surface_labels,
    )
    return node_groups, positions, groups


def _build_word_graph_data(
    result: ExtractionResult,
    graph: GraphType,
    max_nodes: int,
    seed: int,
    max_edges: int | None,
) -> GraphNetworkPlotData:
    """Build TextRank, SingleRank, or PositionRank word co-occurrence data."""
    surface_map, freq_map = _build_surface_word_stats(result.sentences)
    is_position_biased = bool(result.positions)
    pagerank_scores = _compute_graph_pagerank(
        graph,
        personalization=result.positions if is_position_biased else None,
    )
    ranked_nodes = sorted(
        graph.nodes(),
        key=lambda node: (-pagerank_scores.get(node, 0.0), str(node)),
    )[:max_nodes]

    subgraph = graph.subgraph(ranked_nodes).copy()
    surface_labels: dict[str, str] = {}
    for node in ranked_nodes:
        key = str(node)
        if key in surface_map:
            surface_labels[key] = surface_map[key]
        elif key in result.candidates:
            surface_labels[key] = result.candidates[key].surface_form
        else:
            surface_labels[key] = key

    if is_position_biased:
        raw_pos = nx.spring_layout(subgraph, seed=seed, k=2.05, scale=3.15)
        positions = {
            str(node): (float(raw_pos[node][0]), float(raw_pos[node][1]))
            for node in ranked_nodes
        }
        node_groups = {str(node): 0 for node in ranked_nodes}
        groups: tuple[GraphGroupView, ...] = ()
    else:
        node_groups, positions, groups = _layout_word_communities(
            subgraph=subgraph,
            ranked_nodes=ranked_nodes,
            pagerank_scores=pagerank_scores,
            surface_labels=surface_labels,
            seed=seed,
        )

    anchor_words = _extract_anchor_words(result)
    node_views: list[GraphNodeView] = []
    for node in ranked_nodes:
        key = str(node)
        pos_weight = (
            float(result.positions[key])
            if is_position_biased and key in result.positions
            else None
        )
        cand = result.candidates.get(key)
        frequency = freq_map.get(key, cand.frequency if cand is not None else 1)
        topic_badge = (
            f"C{node_groups[key] + 1}" if node_groups[key] < len(groups) else None
        )
        node_views.append(
            GraphNodeView(
                node_id=key,
                label=surface_labels[key],
                score=pagerank_scores.get(node, 0.0),
                group=node_groups[key],
                kind="word",
                is_representative=(key in anchor_words),
                topic_label=topic_badge,
                position_weight=pos_weight,
                frequency=frequency,
                degree=int(graph.degree(node)),
            )
        )

    directed = isinstance(graph, nx.DiGraph)
    raw_edges = [
        (str(src), str(dst), float(data.get("weight", 1.0)))
        for src, dst, data in subgraph.edges(data=True)
    ]
    edges = _prune_graph_edges(
        raw_edges=raw_edges,
        node_ids=[str(node) for node in ranked_nodes],
        directed=directed,
        kind="cooccurrence",
        max_edges=max_edges,
        preferred_targets=anchor_words,
    )

    display = _display_model_name(result.model_name)
    if is_position_biased:
        return GraphNetworkPlotData(
            model_name=result.model_name,
            directed=directed,
            nodes=tuple(node_views),
            edges=edges,
            positions=positions,
            title=f"{display} — Position-Biased Word Network ({len(node_views)} Words)",
            mode="position_biased",
            groups=(),
            subtitle=(
                "Size = Personalized PageRank  ·  "
                "Color = Early-Position Bias p(w)  ·  "
                "Gold ring = Top-Keyphrase Word"
            ),
            total_graph_nodes=graph.number_of_nodes(),
            total_graph_edges=graph.number_of_edges(),
            total_topics=0,
            top_keyphrases=tuple(result.keyphrases[:5]),
        )

    return GraphNetworkPlotData(
        model_name=result.model_name,
        directed=directed,
        nodes=tuple(node_views),
        edges=edges,
        positions=positions,
        title=f"{display} — Co-Occurrence Network ({len(node_views)} Words)",
        mode="word_cooccurrence",
        groups=groups,
        subtitle=(
            "Shaded zones = Co-Occurrence Communities  ·  "
            "Size = PageRank  ·  "
            "Gold ring = Top-Keyphrase Word"
        ),
        total_graph_nodes=graph.number_of_nodes(),
        total_graph_edges=graph.number_of_edges(),
        total_topics=0,
        top_keyphrases=tuple(result.keyphrases[:5]),
    )


def build_graph_network_plot_data(
    result: ExtractionResult,
    max_nodes: int = 20,
    seed: int = 42,
    max_edges: int | None = None,
    show_topic_members: bool = True,
) -> GraphNetworkPlotData:
    """Build a model-aware 2D network representation of the ranking graph.

    Automatically adapts topology, grouping, and scoring to the extraction
    model: TopicRank renders topic hubs with clustered member candidates;
    MultipartiteRank groups candidates into shaded k-partite topic partitions
    highlighting alpha-boosted leads; PositionRank computes personalized
    PageRank with early-position bias weights; and TextRank/SingleRank detect
    surface-form co-occurrence communities.

    Args:
        result: Completed extraction result containing `.graph`.
        max_nodes: Maximum number of nodes to display.
        seed: Deterministic random seed for force-directed layouts.
        max_edges: Optional hard cap on rendered inter-node edges; when
            `None`, dense graphs are pruned automatically for readability.
        show_topic_members: Whether TopicRank and MultipartiteRank expand
            multi-member topics to display their clustered candidate phrases.

    Returns:
        Pure `GraphNetworkPlotData` value object.

    Raises:
        InvalidParameterError: When `max_nodes < 1` or `max_edges < 1`.
        PlotError: When `result.graph` is `None` or has no nodes.
    """
    _validate_positive_limit("max_nodes", max_nodes)
    if max_edges is not None:
        _validate_positive_limit("max_edges", max_edges)
    if result.graph is None or result.graph.number_of_nodes() == 0:
        raise PlotError(
            "Cannot build graph plot: extraction result has an empty graph."
        )

    graph = result.graph
    if _is_topic_graph(result, graph):
        return _build_topic_graph_data(
            result=result,
            graph=graph,
            max_nodes=max_nodes,
            max_edges=max_edges,
            show_topic_members=show_topic_members,
        )
    if _is_multipartite_graph(result, graph):
        return _build_multipartite_graph_data(
            result=result,
            graph=graph,
            max_nodes=max_nodes,
            max_edges=max_edges,
            show_topic_members=show_topic_members,
        )
    return _build_word_graph_data(
        result=result,
        graph=graph,
        max_nodes=max_nodes,
        seed=seed,
        max_edges=max_edges,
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


def _select_comparison_phrases(
    model_names: tuple[str, ...],
    per_model_rank: dict[str, dict[str, int]],
    aggregate_scores: dict[str, float],
    top_n: int,
) -> list[str]:
    """Select up to `top_n` phrases ensuring active models are represented."""
    ordered = sorted(
        aggregate_scores,
        key=lambda phrase: (
            sum(1 for model in model_names if phrase in per_model_rank[model]),
            aggregate_scores[phrase],
        ),
        reverse=True,
    )
    selected = ordered[:top_n]
    missing_models = [
        model
        for model in model_names
        if per_model_rank[model]
        and not any(phrase in per_model_rank[model] for phrase in selected)
    ]
    if not missing_models or top_n <= len(missing_models):
        return selected

    additions: list[str] = []
    slots_per_model = 2 if top_n >= len(missing_models) * 2 + 2 else 1
    for model in missing_models:
        ranked = sorted(
            per_model_rank[model],
            key=lambda phrase: per_model_rank[model][phrase],
        )
        for phrase in ranked[:slots_per_model]:
            if phrase not in additions:
                additions.append(phrase)

    keep_count = max(top_n - len(additions), 0)
    return selected[:keep_count] + additions[: top_n - keep_count]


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

    ranked_phrases = _select_comparison_phrases(
        model_names=model_names,
        per_model_rank=per_model_rank,
        aggregate_scores=aggregate_scores,
        top_n=top_n,
    )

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
