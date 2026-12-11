"""Unit tests for pure domain plot data builders."""

import networkx as nx
import pytest

from perke.domain.exceptions import InvalidParameterError, PlotError
from perke.domain.models import (
    Candidate,
    ExtractionResult,
    ModelComparisonResult,
    Sentence,
)
from perke.domain.plot_domain_service import (
    build_graph_network_plot_data,
    build_keyphrase_bar_chart_data,
    build_model_comparison_plot_data,
    build_position_distribution_plot_data,
    build_text_highlight_plot_data,
    build_topic_cluster_plot_data,
)


def test_build_keyphrase_bar_chart_data_success_and_errors(
    sample_extraction_result: ExtractionResult,
) -> None:
    """Verify bar-chart builder resolves counts, keys, and errors."""
    data = build_keyphrase_bar_chart_data(sample_extraction_result, top_n=4)

    assert len(data.phrases) == 4
    assert len(data.weights) == 4
    assert len(data.frequencies) == 4
    assert "MultipartiteRank" in data.title

    fallback_result = ExtractionResult(
        model_name="custom_model",
        keyphrases=[("عبارت ناشناس", 0.5)],
        candidates=sample_extraction_result.candidates,
        sentences=sample_extraction_result.sentences,
    )
    fallback_data = build_keyphrase_bar_chart_data(fallback_result, top_n=3)
    assert fallback_data.frequencies == (1,)
    assert "custom_model" in fallback_data.title

    canonical_key = next(iter(sample_extraction_result.candidates))
    canonical_result = ExtractionResult(
        model_name="text_rank",
        keyphrases=[(canonical_key, 0.8)],
        candidates=sample_extraction_result.candidates,
        sentences=sample_extraction_result.sentences,
    )
    canonical_data = build_keyphrase_bar_chart_data(canonical_result, top_n=1)
    assert canonical_data.frequencies == (
        sample_extraction_result.candidates[canonical_key].frequency,
    )

    empty_result = ExtractionResult("text_rank", [], {}, [])
    with pytest.raises(PlotError):
        build_keyphrase_bar_chart_data(empty_result)
    with pytest.raises(InvalidParameterError):
        build_keyphrase_bar_chart_data(sample_extraction_result, top_n=0)


def test_build_graph_network_plot_data_for_word_topic_and_multipartite_graphs(
    sample_extraction_result: ExtractionResult,
    sample_comparison_result: ModelComparisonResult,
) -> None:
    """Verify graph builder handles multipartite, topic, and word graphs."""
    mp_data = build_graph_network_plot_data(sample_extraction_result, max_nodes=4)
    assert mp_data.directed is True
    assert len(mp_data.nodes) == 4
    assert len(mp_data.positions) == 4

    topic_result = sample_comparison_result.results["topic_rank"]
    topic_data = build_graph_network_plot_data(topic_result, max_nodes=5)
    assert topic_data.directed is False
    assert len(topic_data.nodes) == len(topic_result.topics)

    word_result = sample_comparison_result.results["text_rank"]
    word_data = build_graph_network_plot_data(word_result, max_nodes=5)
    assert word_data.directed is False
    assert len(word_data.nodes) <= 5

    empty_graph_result = ExtractionResult("text_rank", [], {}, [], graph=nx.Graph())
    with pytest.raises(PlotError):
        build_graph_network_plot_data(empty_graph_result)
    with pytest.raises(PlotError):
        build_graph_network_plot_data(
            ExtractionResult("text_rank", [], {}, [], graph=None)
        )


def test_build_topic_cluster_plot_data_success_and_error(
    sample_extraction_result: ExtractionResult,
) -> None:
    """Verify topic builder sorts clusters and rejects non-topic models."""
    data = build_topic_cluster_plot_data(sample_extraction_result, max_topics=3)

    assert 1 <= len(data.clusters) <= 3
    scores = [cluster.score for cluster in data.clusters]
    assert scores == sorted(scores, reverse=True)

    no_topics_result = ExtractionResult("text_rank", [("رایانه", 0.5)], {}, [])
    with pytest.raises(PlotError):
        build_topic_cluster_plot_data(no_topics_result)


def test_build_position_distribution_plot_data_success_single_token_and_error(
    sample_extraction_result: ExtractionResult,
) -> None:
    """Verify position normalization across multi, single, and empty spans."""
    data = build_position_distribution_plot_data(sample_extraction_result, top_n=4)

    assert len(data.entries) == 4
    assert data.total_tokens == sample_extraction_result.total_tokens
    for entry in data.entries:
        assert all(0.0 <= pos <= 1.0 for pos in entry.offsets)

    single_token_result = ExtractionResult(
        model_name="text_rank",
        keyphrases=[("رایانه", 1.0)],
        candidates={},
        sentences=[Sentence(["رایانه"], ["NOUN"], ["رایانه"])],
    )
    single_data = build_position_distribution_plot_data(single_token_result, top_n=1)
    assert single_data.entries[0].offsets == (0.0,)

    with pytest.raises(PlotError):
        build_position_distribution_plot_data(ExtractionResult("text_rank", [], {}, []))


def test_build_model_comparison_plot_data_success_zero_weights_and_errors(
    sample_comparison_result: ModelComparisonResult,
) -> None:
    """Verify comparison matrix normalizes weights and handles edge cases."""
    data = build_model_comparison_plot_data(sample_comparison_result, top_n=5)

    assert len(data.model_names) == 5
    assert len(data.phrases) <= 5
    assert len(data.scores) == len(data.phrases)
    assert len(data.ranks) == len(data.phrases)

    zero_comparison = ModelComparisonResult(
        results={
            "text_rank": ExtractionResult("text_rank", [("رایانه", 0.0)], {}, []),
        },
        top_n=3,
    )
    zero_data = build_model_comparison_plot_data(zero_comparison, top_n=3)
    assert zero_data.scores == ((0.0,),)

    with pytest.raises(PlotError):
        build_model_comparison_plot_data(ModelComparisonResult(results={}, top_n=5))

    all_empty = ModelComparisonResult(
        results={"text_rank": ExtractionResult("text_rank", [], {}, [])},
        top_n=5,
    )
    with pytest.raises(PlotError):
        build_model_comparison_plot_data(all_empty)


def test_build_text_highlight_plot_data_highlights_occurrences_and_errors(
    sample_extraction_result: ExtractionResult,
) -> None:
    """Verify highlight spans, missing candidates, zero weights, errors."""
    data = build_text_highlight_plot_data(
        sample_extraction_result, top_n=4, max_tokens=20
    )

    assert len(data.tokens) == 20
    assert any(token.phrase is not None and token.score > 0.0 for token in data.tokens)

    overlapping_cand = Candidate(
        all_words=[["پردازش", "زبان"], ["پردازش", "زبان"]],
        offsets=[0, 0],
        all_pos_tags=[["NOUN", "NOUN"], ["NOUN", "NOUN"]],
        normalized_words=["پردازش", "زبان"],
        weight=0.5,
    )
    edge_result = ExtractionResult(
        model_name="text_rank",
        keyphrases=[("پردازش زبان", 0.0), ("عبارت غایب", 0.0)],
        candidates={"پردازش زبان": overlapping_cand},
        sentences=[Sentence(["پردازش", "زبان"], ["NOUN", "NOUN"], ["پردازش", "زبان"])],
    )
    edge_data = build_text_highlight_plot_data(edge_result, top_n=2, max_tokens=10)
    assert len(edge_data.tokens) == 2

    with pytest.raises(PlotError):
        build_text_highlight_plot_data(ExtractionResult("text_rank", [], {}, []))
    with pytest.raises(InvalidParameterError):
        build_text_highlight_plot_data(sample_extraction_result, top_n=1, max_tokens=0)
