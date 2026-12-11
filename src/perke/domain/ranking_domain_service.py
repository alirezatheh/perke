"""Pure graph-based keyphrase ranking algorithms for Persian text."""

import math
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from perke.domain.candidate_domain_service import (
    select_candidates_with_longest_keyword_sequences,
)
from perke.domain.exceptions import InvalidParameterError
from perke.domain.models import Candidate, Sentence
from perke.domain.types import (
    DiGraphType,
    GraphType,
    HierarchicalClusteringLinkageMethod,
    HierarchicalClusteringMetric,
    TopicHeuristic,
)


def _validate_window_size(window_size: int) -> None:
    """Validate that co-occurrence `window_size` is at least `2`."""
    if window_size < 2:
        raise InvalidParameterError("window_size must be at least 2.")


def _validate_threshold(threshold: float) -> None:
    """Validate that clustering `threshold` is strictly positive."""
    if threshold <= 0.0:
        raise InvalidParameterError("threshold must be greater than 0.")


def _validate_alpha(alpha: float) -> None:
    """Validate that MultipartiteRank `alpha` is non-negative."""
    if alpha < 0.0:
        raise InvalidParameterError("alpha must be non-negative.")


def _collect_filtered_tokens(
    sentences: list[Sentence],
    valid_pos_tags: set[str] | frozenset[str],
) -> list[tuple[str, int]]:
    """Flatten sentences into `(normalized_word, document_offset)` pairs."""
    tokens: list[tuple[str, int]] = []
    offset = 0
    for sentence in sentences:
        for index, word in enumerate(sentence.normalized_words):
            if sentence.pos_tags[index] in valid_pos_tags:
                tokens.append((word, offset + index))
        offset += sentence.length
    return tokens


def build_cooccurrence_graph(
    sentences: list[Sentence],
    valid_pos_tags: set[str] | frozenset[str],
    window_size: int = 2,
    weighted: bool = False,
) -> GraphType:
    """Build an undirected word co-occurrence graph across a document.

    Args:
        sentences: Preprocessed sentences of the document.
        valid_pos_tags: POS tags permitted as graph vertices.
        window_size: Co-occurrence span in document token offsets.
        weighted: Whether repeated co-occurrences increment edge weights.

    Returns:
        Undirected `networkx.Graph` of normalized words and co-occurrences.
    """
    _validate_window_size(window_size)
    graph: GraphType = nx.Graph()
    tokens = _collect_filtered_tokens(sentences, valid_pos_tags)

    for index, (node_a, offset_a) in enumerate(tokens):
        graph.add_node(node_a)
        for node_b, offset_b in tokens[index + 1 :]:
            if offset_b - offset_a >= window_size:
                break
            if node_a == node_b:
                continue
            if weighted:
                current_weight = float(
                    graph.get_edge_data(node_a, node_b, {}).get("weight", 0.0)
                )
                graph.add_edge(node_a, node_b, weight=current_weight + 1.0)
            else:
                graph.add_edge(node_a, node_b)

    return graph


def _run_pagerank(
    graph: GraphType,
    alpha: float = 0.85,
    tol: float = 0.0001,
    weight: str | None = None,
    personalization: dict[str, float] | None = None,
) -> dict[str, float]:
    """Run PageRank safely, returning an empty mapping for empty graphs."""
    if graph.number_of_nodes() == 0:
        return {}
    raw_weights = nx.pagerank(
        graph,
        alpha=alpha,
        tol=tol,
        weight=weight,
        personalization=personalization,
    )
    return {str(node): float(score) for node, score in raw_weights.items()}


def weight_candidates_with_word_weights(
    candidates: dict[str, Candidate],
    word_weights: dict[str, float],
    normalize_weights: bool = False,
    use_position_adjustment: bool = True,
) -> None:
    """Assign each candidate the sum of its constituent word weights.

    Args:
        candidates: Candidate mapping whose `.weight` attributes are updated.
        word_weights: Per-word PageRank weights.
        normalize_weights: Whether to divide candidate score by token count.
        use_position_adjustment: Whether to add a tiny inverse-offset tie
            breaker matching TextRank's original scoring convention.
    """
    for candidate in candidates.values():
        score = sum(word_weights.get(word, 0.0) for word in candidate.normalized_words)
        if normalize_weights and candidate.length > 0:
            score /= candidate.length
        if use_position_adjustment:
            score += candidate.first_offset * 1e-8
        candidate.weight = score


def rank_text_rank(
    sentences: list[Sentence],
    candidates: dict[str, Candidate],
    valid_pos_tags: set[str] | frozenset[str],
    window_size: int = 2,
    top_t_percent: float | None = None,
    normalize_weights: bool = False,
) -> tuple[GraphType, dict[str, Candidate]]:
    """Run TextRank graph construction and candidate weighting.

    Args:
        sentences: Preprocessed sentences of the document.
        candidates: Pre-selected candidates (used when `top_t_percent` is
            `None`).
        valid_pos_tags: POS tags permitted as vertices in the word graph.
        window_size: Window size for unweighted co-occurrence edges.
        top_t_percent: Optional fraction in `(0, 1]` selecting top-ranked
            words and rebuilding candidates from longest keyword sequences.
        normalize_weights: Whether to normalize scores by candidate length.

    Returns:
        Tuple of `(word_graph, weighted_candidates)`.

    Raises:
        InvalidParameterError: When `window_size < 2` or `top_t_percent` is
            outside `(0, 1]`.
    """
    if top_t_percent is not None and not (0.0 < top_t_percent <= 1.0):
        raise InvalidParameterError("top_t_percent must be in the interval (0, 1].")

    graph = build_cooccurrence_graph(
        sentences=sentences,
        valid_pos_tags=valid_pos_tags,
        window_size=window_size,
        weighted=False,
    )
    word_weights = _run_pagerank(graph, alpha=0.85, tol=0.0001, weight=None)

    active_candidates = candidates
    if top_t_percent is not None:
        sorted_words = sorted(
            word_weights, key=lambda word: word_weights[word], reverse=True
        )
        keyword_count = int(len(sorted_words) * top_t_percent)
        top_keywords = set(sorted_words[:keyword_count])
        active_candidates = select_candidates_with_longest_keyword_sequences(
            sentences=sentences,
            keywords=top_keywords,
        )

    weight_candidates_with_word_weights(
        candidates=active_candidates,
        word_weights=word_weights,
        normalize_weights=normalize_weights,
        use_position_adjustment=True,
    )
    return graph, active_candidates


def rank_single_rank(
    sentences: list[Sentence],
    candidates: dict[str, Candidate],
    valid_pos_tags: set[str] | frozenset[str],
    window_size: int = 10,
    normalize_weights: bool = False,
) -> tuple[GraphType, dict[str, Candidate]]:
    """Run SingleRank weighted co-occurrence graph ranking.

    Args:
        sentences: Preprocessed sentences of the document.
        candidates: Selected candidates to score.
        valid_pos_tags: POS tags permitted as graph vertices.
        window_size: Co-occurrence window size.
        normalize_weights: Whether to divide candidate scores by token count.

    Returns:
        Tuple of `(weighted_word_graph, weighted_candidates)`.
    """
    graph = build_cooccurrence_graph(
        sentences=sentences,
        valid_pos_tags=valid_pos_tags,
        window_size=window_size,
        weighted=True,
    )
    word_weights = _run_pagerank(graph, alpha=0.85, tol=0.0001, weight="weight")
    weight_candidates_with_word_weights(
        candidates=candidates,
        word_weights=word_weights,
        normalize_weights=normalize_weights,
        use_position_adjustment=False,
    )
    return graph, candidates


def vectorize_candidates(
    candidates: dict[str, Candidate],
) -> tuple[list[str], np.ndarray]:
    """Encode candidates as a binary bag-of-normalized-words matrix.

    Args:
        candidates: Candidate mapping to vectorize.

    Returns:
        Tuple `(candidate_keys, matrix)` where `matrix` has shape
        `(num_candidates, vocabulary_size)`.
    """
    candidate_keys = list(candidates.keys())
    vocabulary = sorted(
        {word for key in candidate_keys for word in candidates[key].normalized_words}
    )
    word_index = {word: idx for idx, word in enumerate(vocabulary)}

    matrix = np.zeros((len(candidate_keys), len(vocabulary)), dtype=float)
    for row_index, key in enumerate(candidate_keys):
        for word in candidates[key].normalized_words:
            matrix[row_index, word_index[word]] = 1.0

    return candidate_keys, matrix


def cluster_topics(
    candidates: dict[str, Candidate],
    threshold: float = 0.74,
    metric: HierarchicalClusteringMetric = "jaccard",
    linkage_method: HierarchicalClusteringLinkageMethod = "average",
) -> list[list[str]]:
    """Cluster candidates into semantically overlapping topics via HAC.

    Args:
        candidates: Candidate mapping to cluster.
        threshold: Distance cut-off passed to `fcluster`.
        metric: Pairwise distance metric for `scipy.spatial.distance.pdist`.
        linkage_method: Agglomerative linkage criterion.

    Returns:
        List of topics, each a list of canonical candidate keys.
    """
    _validate_threshold(threshold)
    if not candidates:
        return []
    if len(candidates) == 1:
        return [list(candidates.keys())]

    candidate_keys, matrix = vectorize_candidates(candidates)
    distances = pdist(matrix, metric)
    distances = np.nan_to_num(distances, nan=0.0, posinf=1.0, neginf=0.0)
    linkage_matrix = linkage(distances, method=linkage_method)
    cluster_ids = fcluster(linkage_matrix, t=threshold, criterion="distance")

    cluster_count = int(max(cluster_ids))
    topics: list[list[str]] = [[] for _ in range(cluster_count)]
    for index, cluster_id in enumerate(cluster_ids):
        topics[int(cluster_id) - 1].append(candidate_keys[index])

    return [topic for topic in topics if topic]


def _pairwise_inverse_gap(
    candidate_a: Candidate,
    candidate_b: Candidate,
) -> float:
    """Compute sum of reciprocal token gaps between two candidates."""
    total = 0.0
    for offset_a in candidate_a.offsets:
        for offset_b in candidate_b.offsets:
            if offset_a < offset_b:
                gap = offset_b - (offset_a + candidate_a.length - 1)
            else:
                gap = offset_a - (offset_b + candidate_b.length - 1)
            total += 1.0 / max(gap, 1)
    return total


def _build_topic_graph(
    topics: list[list[str]],
    candidates: dict[str, Candidate],
) -> GraphType:
    """Build a complete weighted undirected graph over candidate topics."""
    graph: GraphType = nx.Graph()
    graph.add_nodes_from(range(len(topics)))

    for topic_i, topic_j in combinations(range(len(topics)), 2):
        weight = 0.0
        for key_i in topics[topic_i]:
            for key_j in topics[topic_j]:
                weight += _pairwise_inverse_gap(candidates[key_i], candidates[key_j])
        graph.add_edge(topic_i, topic_j, weight=weight)

    return graph


def _select_topic_representative(
    topic: list[str],
    candidates: dict[str, Candidate],
    heuristic: TopicHeuristic,
) -> str:
    """Pick the representative candidate inside a single topic cluster."""
    offsets = [candidates[key].first_offset for key in topic]
    if heuristic == "frequent":
        frequencies = [candidates[key].frequency for key in topic]
        max_frequency = max(frequencies)
        frequent_indices = [
            idx for idx, freq in enumerate(frequencies) if freq == max_frequency
        ]
        best_index = min(frequent_indices, key=lambda idx: offsets[idx])
        return topic[best_index]

    best_index = min(range(len(topic)), key=lambda idx: offsets[idx])
    return topic[best_index]


def rank_topic_rank(
    candidates: dict[str, Candidate],
    threshold: float = 0.74,
    metric: HierarchicalClusteringMetric = "jaccard",
    linkage_method: HierarchicalClusteringLinkageMethod = "average",
    topic_heuristic: TopicHeuristic = "first_occurring",
) -> tuple[GraphType, list[list[str]], dict[str, Candidate]]:
    """Run TopicRank hierarchical clustering and topic graph PageRank.

    Args:
        candidates: Candidate mapping to cluster and score.
        threshold: Minimum similarity threshold for HAC clustering.
        metric: Pairwise distance metric for HAC.
        linkage_method: Linkage criterion for HAC.
        topic_heuristic: Representative candidate selection rule per topic.

    Returns:
        Tuple of `(topic_graph, topics, weighted_candidates)`.
    """
    topics = cluster_topics(
        candidates=candidates,
        threshold=threshold,
        metric=metric,
        linkage_method=linkage_method,
    )
    graph = _build_topic_graph(topics=topics, candidates=candidates)

    for candidate in candidates.values():
        candidate.weight = 0.0

    if not topics:
        return graph, topics, candidates

    raw_weights = nx.pagerank(graph, alpha=0.85, tol=0.0001, weight="weight")
    topic_weights = {int(node): float(score) for node, score in raw_weights.items()}

    for topic_index, topic in enumerate(topics):
        representative = _select_topic_representative(
            topic=topic,
            candidates=candidates,
            heuristic=topic_heuristic,
        )
        candidates[representative].weight = topic_weights[topic_index]

    return graph, topics, candidates


def compute_word_position_weights(
    sentences: list[Sentence],
    valid_pos_tags: set[str] | frozenset[str],
) -> dict[str, float]:
    """Compute normalized cumulative inverse-position weights per word.

    Args:
        sentences: Preprocessed sentences of the document.
        valid_pos_tags: POS tags included in position weighting.

    Returns:
        Probability distribution mapping normalized word to position score.
    """
    positions: dict[str, float] = {}
    offset_shift = 0
    for sentence in sentences:
        for index, word in enumerate(sentence.normalized_words):
            if sentence.pos_tags[index] in valid_pos_tags:
                positions[word] = positions.get(word, 0.0) + (
                    1.0 / (offset_shift + index + 1)
                )
        offset_shift += sentence.length

    total = sum(positions.values())
    if total == 0.0:
        return {}
    return {word: score / total for word, score in positions.items()}


def rank_position_rank(
    sentences: list[Sentence],
    candidates: dict[str, Candidate],
    valid_pos_tags: set[str] | frozenset[str],
    window_size: int = 10,
    normalize_weights: bool = False,
) -> tuple[GraphType, dict[str, float], dict[str, Candidate]]:
    """Run PositionRank position-biased personalized PageRank.

    Args:
        sentences: Preprocessed sentences of the document.
        candidates: Candidate mapping to weight.
        valid_pos_tags: POS tags permitted as vertices in the word graph.
        window_size: Weighted co-occurrence window size.
        normalize_weights: Whether to divide candidate scores by token count.

    Returns:
        Tuple of `(word_graph, normalized_positions, weighted_candidates)`.
    """
    graph = build_cooccurrence_graph(
        sentences=sentences,
        valid_pos_tags=valid_pos_tags,
        window_size=window_size,
        weighted=True,
    )
    positions = compute_word_position_weights(
        sentences=sentences, valid_pos_tags=valid_pos_tags
    )
    word_weights = _run_pagerank(
        graph,
        alpha=0.85,
        tol=0.0001,
        personalization=positions if positions else None,
        weight="weight",
    )
    weight_candidates_with_word_weights(
        candidates=candidates,
        word_weights=word_weights,
        normalize_weights=normalize_weights,
        use_position_adjustment=False,
    )
    return graph, positions, candidates


def _build_multipartite_graph(
    topics: list[list[str]],
    candidates: dict[str, Candidate],
) -> tuple[DiGraphType, dict[str, int]]:
    """Build a directed complete k-partite graph across candidate topics."""
    graph: DiGraphType = nx.DiGraph()
    topic_ids: dict[str, int] = {}

    for topic_id, topic in enumerate(topics):
        for key in topic:
            topic_ids[key] = topic_id
            graph.add_node(key, topic=topic_id)

    for key_i, key_j in combinations(candidates.keys(), 2):
        if topic_ids[key_i] == topic_ids[key_j]:
            continue
        weight = _pairwise_inverse_gap(candidates[key_i], candidates[key_j])
        graph.add_edge(key_i, key_j, weight=weight)
        graph.add_edge(key_j, key_i, weight=weight)

    return graph, topic_ids


def _adjust_multipartite_weights(
    graph: DiGraphType,
    topics: list[list[str]],
    candidates: dict[str, Candidate],
    alpha: float,
) -> None:
    """Boost incoming edge weights for each topic's earliest candidate."""
    for topic in topics:
        if len(topic) <= 1:
            continue
        first_candidate = min(topic, key=lambda key: candidates[key].first_offset)
        position_boost = math.exp(
            1.0 / (1.0 + candidates[first_candidate].first_offset)
        )

        for predecessor in graph.predecessors(first_candidate):
            delta = sum(
                float(graph[predecessor][other]["weight"])
                for other in topic
                if other != first_candidate and graph.has_edge(predecessor, other)
            )
            graph[predecessor][first_candidate]["weight"] += (
                alpha * position_boost * delta
            )


def rank_multipartite_rank(
    candidates: dict[str, Candidate],
    threshold: float = 0.74,
    metric: HierarchicalClusteringMetric = "jaccard",
    linkage_method: HierarchicalClusteringLinkageMethod = "average",
    alpha: float = 1.1,
) -> tuple[DiGraphType, list[list[str]], dict[str, int], dict[str, Candidate]]:
    """Run MultipartiteRank with topic-level position weight adjustment.

    Args:
        candidates: Candidate mapping to cluster and score.
        threshold: HAC distance threshold.
        metric: Pairwise distance metric forwarded to HAC clustering.
        linkage_method: Linkage criterion for HAC clustering.
        alpha: Hyper-parameter controlling first-candidate edge boosting.

    Returns:
        Tuple `(multipartite_graph, topics, topic_ids, weighted_candidates)`.
    """
    _validate_alpha(alpha)
    topics = cluster_topics(
        candidates=candidates,
        threshold=threshold,
        metric=metric,
        linkage_method=linkage_method,
    )
    graph, topic_ids = _build_multipartite_graph(topics=topics, candidates=candidates)

    if alpha > 0.0:
        _adjust_multipartite_weights(
            graph=graph,
            topics=topics,
            candidates=candidates,
            alpha=alpha,
        )

    weights = _run_pagerank(graph, alpha=0.85, tol=0.0001, weight="weight")
    for canonical_form, candidate in candidates.items():
        candidate.weight = weights.get(canonical_form, 0.0)

    return graph, topics, topic_ids, candidates
