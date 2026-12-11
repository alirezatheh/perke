"""Unit tests for all five pure graph-based keyphrase ranking algorithms."""

import pytest

from perke.domain.exceptions import InvalidParameterError
from perke.domain.models import Candidate, Sentence
from perke.domain.ranking_domain_service import (
    build_cooccurrence_graph,
    cluster_topics,
    compute_word_position_weights,
    rank_multipartite_rank,
    rank_position_rank,
    rank_single_rank,
    rank_text_rank,
    rank_topic_rank,
    weight_candidates_with_word_weights,
)
from perke.domain.types import DEFAULT_VALID_POS_TAGS


def test_build_cooccurrence_graph_unweighted_weighted_and_self_loops() -> None:
    """Verify co-occurrence edges, weights, self-loops, and validation."""
    sentence = Sentence(
        words=["زبان", "زبان", "طبیعی", "زبان", "طبیعی"],
        pos_tags=["NOUN", "NOUN", "ADJ", "NOUN", "ADJ"],
        normalized_words=["زبان", "زبان", "طبیعی", "زبان", "طبیعی"],
    )

    unweighted = build_cooccurrence_graph(
        [sentence], {"NOUN", "ADJ"}, window_size=2, weighted=False
    )
    weighted = build_cooccurrence_graph(
        [sentence], {"NOUN", "ADJ"}, window_size=2, weighted=True
    )

    assert unweighted.has_edge("زبان", "طبیعی")
    assert not unweighted.has_edge("زبان", "زبان")
    assert weighted["زبان"]["طبیعی"]["weight"] == 3.0

    with pytest.raises(InvalidParameterError):
        build_cooccurrence_graph([sentence], {"NOUN"}, window_size=1)


def test_weight_candidates_with_word_weights_normalization_and_empty_candidate() -> (
    None
):
    """Verify normalization by length and position tie-breaker toggle."""
    candidates = {
        "پردازش زبان": Candidate(
            all_words=[["پردازش", "زبان"]],
            offsets=[5],
            all_pos_tags=[["NOUN", "NOUN"]],
            normalized_words=["پردازش", "زبان"],
        ),
        "": Candidate(normalized_words=[]),
    }

    weight_candidates_with_word_weights(
        candidates=candidates,
        word_weights={"پردازش": 0.4, "زبان": 0.6},
        normalize_weights=True,
        use_position_adjustment=True,
    )

    assert candidates["پردازش زبان"].weight == pytest.approx(0.5 + 5e-8)
    assert candidates[""].weight == 0.0


def test_rank_text_rank_standard_top_t_percent_empty_and_invalid_param(
    sample_sentences: list[Sentence],
    sample_candidates: dict[str, Candidate],
) -> None:
    """Verify TextRank weighting, `top_t_percent`, empty input, errors."""
    graph, weighted = rank_text_rank(
        sentences=sample_sentences,
        candidates=sample_candidates,
        valid_pos_tags=DEFAULT_VALID_POS_TAGS,
        window_size=2,
        normalize_weights=True,
    )
    assert graph.number_of_nodes() > 0
    assert all(cand.weight > 0.0 for cand in weighted.values())

    _, top_t_candidates = rank_text_rank(
        sentences=sample_sentences,
        candidates={},
        valid_pos_tags=DEFAULT_VALID_POS_TAGS,
        window_size=3,
        top_t_percent=0.5,
    )
    assert len(top_t_candidates) > 0

    empty_graph, empty_cands = rank_text_rank([], {}, DEFAULT_VALID_POS_TAGS)
    assert empty_graph.number_of_nodes() == 0
    assert empty_cands == {}

    with pytest.raises(InvalidParameterError):
        rank_text_rank(sample_sentences, {}, DEFAULT_VALID_POS_TAGS, top_t_percent=0.0)
    with pytest.raises(InvalidParameterError):
        rank_text_rank(sample_sentences, {}, DEFAULT_VALID_POS_TAGS, top_t_percent=1.5)


def test_rank_single_rank_assigns_positive_weights(
    sample_sentences: list[Sentence],
    sample_candidates: dict[str, Candidate],
) -> None:
    """Verify SingleRank builds weighted graph and scores candidates."""
    graph, weighted = rank_single_rank(
        sentences=sample_sentences,
        candidates=sample_candidates,
        valid_pos_tags=DEFAULT_VALID_POS_TAGS,
        window_size=5,
        normalize_weights=False,
    )

    assert graph.number_of_edges() > 0
    assert all(cand.weight > 0.0 for cand in weighted.values())


def test_cluster_topics_empty_single_multiple_and_invalid_threshold(
    sample_candidates: dict[str, Candidate],
) -> None:
    """Verify HAC topic clustering across empty, single, and invalid inputs."""
    assert cluster_topics({}) == []

    single = {"هوش مصنوعی": sample_candidates["هوش مصنوعی"]}
    assert cluster_topics(single) == [["هوش مصنوعی"]]

    topics = cluster_topics(sample_candidates, threshold=0.74, metric="jaccard")
    assert len(topics) >= 1
    assert sum(len(topic) for topic in topics) == len(sample_candidates)

    with pytest.raises(InvalidParameterError):
        cluster_topics(sample_candidates, threshold=0.0)


def test_rank_topic_rank_heuristics_empty_and_overlapping_offsets(
    sample_candidates: dict[str, Candidate],
) -> None:
    """Verify TopicRank heuristics, empty candidates, and zero-gap safety."""
    empty_graph, empty_topics, empty_cands = rank_topic_rank({})
    assert empty_graph.number_of_nodes() == 0
    assert empty_topics == []
    assert empty_cands == {}

    sample_candidates["پردازش زبان طبیعی"].add_occurrence(
        ["پردازش", "زبان", "طبیعی"],
        0,
        ["NOUN", "NOUN", "ADJ"],
        ["پردازش", "زبان", "طبیعی"],
    )
    graph, topics, first_weighted = rank_topic_rank(
        candidates=sample_candidates,
        threshold=0.74,
        metric="jaccard",
        linkage_method="average",
        topic_heuristic="first_occurring",
    )
    assert graph.number_of_nodes() == len(topics)
    assert sum(1 for cand in first_weighted.values() if cand.weight > 0.0) == len(
        topics
    )

    _, freq_topics, freq_weighted = rank_topic_rank(
        candidates=sample_candidates,
        threshold=0.74,
        metric="euclidean",
        linkage_method="complete",
        topic_heuristic="frequent",
    )
    assert sum(1 for cand in freq_weighted.values() if cand.weight > 0.0) == len(
        freq_topics
    )


def test_rank_position_rank_and_empty_positions(
    sample_sentences: list[Sentence],
    sample_candidates: dict[str, Candidate],
) -> None:
    """Verify PositionRank inverse-position scores and empty-doc guard."""
    assert compute_word_position_weights([], DEFAULT_VALID_POS_TAGS) == {}

    graph, positions, weighted = rank_position_rank(
        sentences=sample_sentences,
        candidates=sample_candidates,
        valid_pos_tags=DEFAULT_VALID_POS_TAGS,
        window_size=6,
    )

    assert graph.number_of_nodes() > 0
    assert sum(positions.values()) == pytest.approx(1.0)
    assert positions["پردازش"] > positions["تولید"]
    assert all(cand.weight > 0.0 for cand in weighted.values())


def test_rank_multipartite_rank_alpha_metric_and_validation(
    sample_candidates: dict[str, Candidate],
) -> None:
    """Verify MultipartiteRank graph, alpha boost, metrics, and errors."""
    graph, topics, topic_ids, weighted = rank_multipartite_rank(
        candidates=sample_candidates,
        threshold=0.74,
        metric="euclidean",
        linkage_method="average",
        alpha=1.1,
    )

    assert graph.number_of_nodes() == len(sample_candidates)
    assert len(topics) >= 1
    assert set(topic_ids.keys()) == set(sample_candidates.keys())
    assert sum(cand.weight for cand in weighted.values()) == pytest.approx(
        1.0, abs=1e-2
    )

    graph_no_boost, _, _, _ = rank_multipartite_rank(
        candidates=sample_candidates,
        threshold=0.74,
        metric="jaccard",
        alpha=0.0,
    )
    assert graph_no_boost.number_of_nodes() == len(sample_candidates)

    with pytest.raises(InvalidParameterError):
        rank_multipartite_rank(sample_candidates, alpha=-0.5)
