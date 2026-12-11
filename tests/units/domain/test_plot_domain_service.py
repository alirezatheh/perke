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
    """Verify graph builder handles all five models and option flags."""
    mp_data = build_graph_network_plot_data(sample_extraction_result, max_nodes=4)
    assert mp_data.mode == "multipartite"
    assert mp_data.directed is True
    assert len(mp_data.nodes) == 4
    assert len(mp_data.positions) == 4
    assert len(mp_data.groups) >= 1
    assert any(node.is_representative for node in mp_data.nodes)

    mp_compact = build_graph_network_plot_data(
        sample_extraction_result,
        max_nodes=4,
        show_topic_members=False,
    )
    assert len(mp_compact.nodes) == len(mp_compact.groups)

    topic_result = sample_comparison_result.results["topic_rank"]
    topic_data = build_graph_network_plot_data(topic_result, max_nodes=5)
    assert topic_data.mode == "topic_graph"
    assert topic_data.directed is False
    assert len(topic_data.groups) == len(topic_result.topics)
    assert any(node.kind == "topic" for node in topic_data.nodes)
    assert any(node.kind == "topic_member" for node in topic_data.nodes)
    assert any(edge.kind == "topic_membership" for edge in topic_data.edges)

    topic_hubs_only = build_graph_network_plot_data(
        topic_result,
        max_nodes=5,
        show_topic_members=False,
    )
    assert len(topic_hubs_only.nodes) == len(topic_result.topics)

    pos_result = sample_comparison_result.results["position_rank"]
    pos_data = build_graph_network_plot_data(pos_result, max_nodes=6)
    assert pos_data.mode == "position_biased"
    assert pos_data.groups == ()
    assert any(node.position_weight is not None for node in pos_data.nodes)

    word_result = sample_comparison_result.results["text_rank"]
    word_data = build_graph_network_plot_data(word_result, max_nodes=5)
    assert word_data.mode == "word_cooccurrence"
    assert word_data.directed is False
    assert len(word_data.nodes) <= 5

    empty_graph_result = ExtractionResult("text_rank", [], {}, [], graph=nx.Graph())
    with pytest.raises(PlotError):
        build_graph_network_plot_data(empty_graph_result)
    with pytest.raises(PlotError):
        build_graph_network_plot_data(
            ExtractionResult("text_rank", [], {}, [], graph=None)
        )
    with pytest.raises(InvalidParameterError):
        build_graph_network_plot_data(sample_extraction_result, max_edges=0)


def test_build_graph_network_plot_data_edge_pruning_and_layout_branches() -> None:
    """Cover edge pruning, budget overflow, isolated words, and fallbacks."""
    # 1. TopicRank with 9 topics (1 multi-member of 4 phrases + 8 singletons)
    #    exercises multi-satellite arc fan, budget cap, and extra-topic fill.
    topic_candidates: dict[str, Candidate] = {}
    topics: list[list[str]] = []
    multi_keys = [f"m{i}" for i in range(4)]
    for idx, key in enumerate(multi_keys):
        topic_candidates[key] = Candidate(
            all_words=[[f"عبارت{idx}"]],
            offsets=[idx],
            all_pos_tags=[["NOUN"]],
            normalized_words=[key],
            weight=0.9 if idx == 0 else 0.0,
        )
    topics.append(multi_keys)
    for tid in range(1, 9):
        key = f"s{tid}"
        topic_candidates[key] = Candidate(
            all_words=[[f"موضوع{tid}"]],
            offsets=[10 + tid],
            all_pos_tags=[["NOUN"]],
            normalized_words=[key],
            weight=0.8 - tid * 0.05,
        )
        topics.append([key])

    topic_graph: nx.Graph[object] = nx.complete_graph(9)
    for u, v in topic_graph.edges():
        topic_graph[u][v]["weight"] = float((10 - int(u)) * (10 - int(v)))

    topic_res = ExtractionResult(
        model_name="topic_rank",
        keyphrases=[("عبارت0", 0.9)],
        candidates=topic_candidates,
        sentences=[],
        graph=topic_graph,
        topics=topics,
    )
    pruned_topic = build_graph_network_plot_data(
        topic_res,
        max_nodes=11,
        max_edges=10,
    )
    assert len(pruned_topic.groups) == 8
    inter_edges = [e for e in pruned_topic.edges if e.kind == "inter_topic"]
    assert len(inter_edges) == 10

    full_extra_topic = build_graph_network_plot_data(
        topic_res,
        max_nodes=16,
        max_edges=15,
    )
    assert len(full_extra_topic.groups) == 9
    assert len([e for e in full_extra_topic.edges if e.kind == "inter_topic"]) == 15

    # 2. All-singleton TopicRank + 1-topic and 2-topic ellipse layouts.
    singleton_graph: nx.Graph[object] = nx.Graph()
    singleton_graph.add_node(0)
    one_topic = build_graph_network_plot_data(
        ExtractionResult(
            model_name="topic_rank",
            keyphrases=[("موضوع1", 0.7)],
            candidates={"s1": topic_candidates["s1"]},
            sentences=[],
            graph=singleton_graph,
            topics=[["s1"]],
        ),
        max_nodes=4,
    )
    assert len(one_topic.groups) == 1
    assert one_topic.edges == ()

    two_graph: nx.Graph[object] = nx.Graph()
    two_graph.add_edge(0, 1, weight=1.5)
    two_topics = build_graph_network_plot_data(
        ExtractionResult(
            model_name="topic_rank",
            keyphrases=[("موضوع1", 0.7)],
            candidates={"s1": topic_candidates["s1"], "s2": topic_candidates["s2"]},
            sentences=[],
            graph=two_graph,
            topics=[["s1"], ["s2"]],
        ),
        max_nodes=4,
    )
    assert len(two_topics.groups) == 2

    # 3. Directed MultipartiteRank dense pruning (`max_edges`) with missing
    #    candidate fallback and tight budget stopping inside member loop.
    mp_graph: nx.DiGraph[object] = nx.DiGraph()
    mp_nodes = ["a1", "a2", "b1", "b2", "c1"]
    mp_topic_ids = {"a1": 0, "a2": 0, "b1": 1, "b2": 1, "c1": 2}
    for src in mp_nodes:
        for dst in mp_nodes:
            if mp_topic_ids[src] != mp_topic_ids[dst]:
                mp_graph.add_edge(src, dst, weight=1.0 + ord(src[0]) * 0.01)
    mp_cands = {
        "a1": Candidate([["الف"]], [0], [["NOUN"]], ["a1"], weight=0.6),
        "a2": Candidate([["الف دو"]], [2], [["NOUN"]], ["a2"], weight=0.2),
        "b1": Candidate([["ب"]], [1], [["NOUN"]], ["b1"], weight=0.5),
        "b2": Candidate([["ب دو"]], [4], [["NOUN"]], ["b2"], weight=0.1),
    }
    mp_res = ExtractionResult(
        model_name="multipartite_rank",
        keyphrases=[("الف", 0.6), ("عبارت غایب", 0.1)],
        candidates=mp_cands,
        sentences=[],
        graph=mp_graph,
        topics=[["a1", "a2"], ["b1", "b2"], ["c1"]],
        topic_ids=mp_topic_ids,
    )
    pruned_mp = build_graph_network_plot_data(mp_res, max_nodes=4, max_edges=5)
    assert len(pruned_mp.nodes) == 4
    assert len(pruned_mp.edges) == 5

    tight_mp = build_graph_network_plot_data(mp_res, max_nodes=5, max_edges=2)
    assert len(tight_mp.edges) == 2

    # 4. Word graphs: edgeless graph, isolated nodes + communities, surface
    #    vs candidate vs raw fallback labels, and zero personalization.
    edgeless: nx.Graph[object] = nx.Graph()
    edgeless.add_nodes_from(["w1", "w2"])
    edgeless_res = ExtractionResult(
        model_name="text_rank",
        keyphrases=[("غایب", 0.5)],
        candidates={"w1": Candidate([["واژه"]], [0], [["NOUN"]], ["w1"], weight=0.5)},
        sentences=[],
        graph=edgeless,
    )
    edgeless_data = build_graph_network_plot_data(edgeless_res, max_nodes=4)
    assert edgeless_data.groups == ()
    assert {node.label for node in edgeless_data.nodes} == {"واژه", "w2"}

    mixed_word: nx.Graph[object] = nx.Graph()
    mixed_word.add_edge("w1", "w2", weight=2.0)
    mixed_word.add_node("iso")
    mixed_res = ExtractionResult(
        model_name="single_rank",
        keyphrases=[("واژه یک", 0.5)],
        candidates={
            "w1 w2": Candidate(
                [["واژه", "یک"]], [0], [["NOUN", "NOUN"]], ["w1", "w2"], weight=0.5
            )
        },
        sentences=[Sentence(["واژه", "یک"], ["NOUN", "NOUN"], ["w1", "w2"])],
        graph=mixed_word,
    )
    mixed_data = build_graph_network_plot_data(mixed_res, max_nodes=5)
    assert any(node.topic_label is None for node in mixed_data.nodes)
    assert any(node.is_representative for node in mixed_data.nodes)

    zero_pos_res = ExtractionResult(
        model_name="position_rank",
        keyphrases=[("واژه", 0.5)],
        candidates={},
        sentences=[],
        graph=mixed_word,
        positions={"missing": 0.0},
    )
    zero_pos_data = build_graph_network_plot_data(zero_pos_res, max_nodes=5)
    assert zero_pos_data.mode == "position_biased"
    assert all(node.position_weight is None for node in zero_pos_data.nodes)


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

    # Ensure active models whose top phrases are crowded out by multi-model
    # consensus still receive guaranteed rows (including shared additions).
    crowded = ModelComparisonResult(
        results={
            "text_rank": ExtractionResult(
                "text_rank",
                [("الف", 1.0), ("ب", 0.9), ("پ", 0.8), ("ت", 0.7)],
                {},
                [],
            ),
            "single_rank": ExtractionResult(
                "single_rank",
                [("الف", 1.0), ("ب", 0.9), ("پ", 0.8), ("ت", 0.7)],
                {},
                [],
            ),
            "topic_rank": ExtractionResult(
                "topic_rank",
                [("الف", 1.0), ("ب", 0.9), ("پ", 0.8), ("ت", 0.7)],
                {},
                [],
            ),
            "position_rank": ExtractionResult(
                "position_rank",
                [("منحصربه‌فرد", 1.0), ("ویژه یک", 0.8)],
                {},
                [],
            ),
            "multipartite_rank": ExtractionResult(
                "multipartite_rank",
                [("منحصربه‌فرد", 1.0), ("ویژه دو", 0.7)],
                {},
                [],
            ),
        },
        top_n=4,
    )
    crowded_data = build_model_comparison_plot_data(crowded, top_n=4)
    assert "منحصربه‌فرد" in crowded_data.phrases
    assert len(crowded_data.phrases) == 4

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
