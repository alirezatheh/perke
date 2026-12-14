"""Unit tests for `MatplotlibKeyphrasePlotter` and Persian RTL helpers."""

from pathlib import Path
from unittest.mock import patch

import matplotlib
import matplotlib.figure
import matplotlib.pyplot as plt

from perke.domain.models import ExtractionResult, ModelComparisonResult
from perke.domain.plot_domain_service import (
    build_graph_network_plot_data,
    build_keyphrase_bar_chart_data,
    build_model_comparison_plot_data,
    build_position_distribution_plot_data,
    build_text_highlight_plot_data,
    build_topic_cluster_plot_data,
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
    PlotStyle,
    PositionDistributionPlotData,
    TextHighlightPlotData,
    TopicClusterPlotData,
    TopicClusterView,
)
from perke.infrastructure.services.matplotlib_keyphrase_plotter import (
    MatplotlibKeyphrasePlotter,
    _format_cluster_members,
    _format_edge_weight,
    _resolve_font_stack,
    _truncate_label,
    has_native_rtl_shaping,
    resolve_persian_font,
    shape_persian_text,
)

matplotlib.use("Agg")


def test_persian_rtl_shaping_and_font_helpers() -> None:
    """Verify libraqm vs fallback shaping, font selection, and labels."""
    assert isinstance(has_native_rtl_shaping(), bool)

    # Pure ASCII passes through untouched in both modes.
    assert shape_persian_text("SingleRank", use_native_shaping=True) == "SingleRank"
    assert shape_persian_text("SingleRank", use_native_shaping=False) == "SingleRank"
    assert shape_persian_text("", use_native_shaping=False) == ""

    # Native shaping keeps logical Unicode; fallback runs reshaper and bidi.
    assert shape_persian_text("پردازش زبان", use_native_shaping=True) == "پردازش زبان"
    fallback = shape_persian_text("پردازش زبان", use_native_shaping=False)
    assert fallback != "پردازش زبان"
    assert len(fallback) > 0

    # Preferred font match vs fallback to DejaVu Sans when ttflist is empty.
    assert isinstance(resolve_persian_font(None), str)
    assert isinstance(resolve_persian_font("NonExistentFont123"), str)
    with patch(
        "perke.infrastructure.services.matplotlib_keyphrase_plotter.font_manager.fontManager.ttflist",
        [],
    ):
        assert resolve_persian_font(None) == "DejaVu Sans"
        assert _resolve_font_stack(None) == ["DejaVu Sans"]

    # Script-only Persian fonts are paired with a Latin sans-serif fallback.
    fake_fonts = [
        type("Entry", (), {"name": ".SF Arabic"})(),
        type("Entry", (), {"name": "Helvetica Neue"})(),
    ]
    with patch(
        "perke.infrastructure.services.matplotlib_keyphrase_plotter.font_manager.fontManager.ttflist",
        fake_fonts,
    ):
        assert _resolve_font_stack(None) == [
            "Helvetica Neue",
            ".SF Arabic",
            "DejaVu Sans",
        ]

    # Cluster member truncation adds `(+N)` suffix when exceeding `max_shown`.
    truncated = _format_cluster_members(("یک", "دو", "سه", "چهار"), max_shown=2)
    assert "(+2)" in truncated

    assert _truncate_label("کوتاه", max_chars=10) == "کوتاه"
    assert _truncate_label("یک عبارت خیلی طولانی برای تست", max_chars=8).endswith("…")
    assert _format_edge_weight(3.0) == "3"
    assert _format_edge_weight(1.25) == "1.25"


def test_plotter_renders_all_six_charts_and_saves_to_disk(
    sample_extraction_result: ExtractionResult,
    sample_comparison_result: ModelComparisonResult,
    tmp_path: Path,
) -> None:
    """Verify all six chart renderers produce figures and PNGs."""
    plotter = MatplotlibKeyphrasePlotter()
    light = PlotStyle(theme="light", dpi=96)
    dark = PlotStyle(theme="dark", dpi=96)

    bar_path = tmp_path / "out" / "bar.png"
    fig_bar = plotter.render_keyphrase_bar(
        build_keyphrase_bar_chart_data(sample_extraction_result),
        style=light,
        output_path=bar_path,
    )
    assert isinstance(fig_bar, matplotlib.figure.Figure)
    assert bar_path.is_file() and bar_path.stat().st_size > 0
    plt.close(fig_bar)

    fig_bar_dark = plotter.render_keyphrase_bar(
        build_keyphrase_bar_chart_data(sample_extraction_result),
        style=dark,
    )
    assert isinstance(fig_bar_dark, matplotlib.figure.Figure)
    plt.close(fig_bar_dark)

    fig_graph = plotter.render_graph_network(
        build_graph_network_plot_data(sample_extraction_result),
        style=light,
        output_path=tmp_path / "graph.png",
    )
    assert (tmp_path / "graph.png").is_file()
    plt.close(fig_graph)

    for model_key, theme_style in (
        ("topic_rank", light),
        ("position_rank", dark),
        ("single_rank", light),
        ("text_rank", dark),
    ):
        model_graph_data = build_graph_network_plot_data(
            sample_comparison_result.results[model_key],
            max_nodes=8,
        )
        plt.close(plotter.render_graph_network(model_graph_data, style=theme_style))

    fig_topics = plotter.render_topic_clusters(
        build_topic_cluster_plot_data(sample_extraction_result),
        style=dark,
        output_path=tmp_path / "topics.png",
    )
    assert (tmp_path / "topics.png").is_file()
    plt.close(fig_topics)

    fig_pos = plotter.render_position_distribution(
        build_position_distribution_plot_data(sample_extraction_result),
        style=light,
        output_path=tmp_path / "positions.png",
    )
    assert (tmp_path / "positions.png").is_file()
    plt.close(fig_pos)

    fig_cmp = plotter.render_model_comparison(
        build_model_comparison_plot_data(sample_comparison_result),
        style=dark,
        output_path=tmp_path / "comparison.png",
    )
    assert (tmp_path / "comparison.png").is_file()
    plt.close(fig_cmp)

    fig_hl = plotter.render_text_highlights(
        build_text_highlight_plot_data(sample_extraction_result),
        style=light,
        output_path=tmp_path / "highlights.png",
    )
    assert (tmp_path / "highlights.png").is_file()
    plt.close(fig_hl)


def test_plotter_handles_undirected_zero_weights_and_edge_cases() -> None:
    """Verify single-bar, zero-weight, undirected graph, and wrap paths."""
    plotter = MatplotlibKeyphrasePlotter()
    style = PlotStyle(theme="light", dpi=96, figsize=(8.0, 4.0), title="عنوان سفارشی")

    # Single zero-weight bar exercises count==1 gradient and zero x_limit.
    zero_bar = KeyphraseBarChartData(
        model_name="text_rank",
        phrases=("پردازش",),
        weights=(0.0,),
        frequencies=(1,),
        title="صفر",
    )
    plt.close(plotter.render_keyphrase_bar(zero_bar, style=style))

    # Undirected graph with no edges and zero-score nodes.
    undirected_no_edges = GraphNetworkPlotData(
        model_name="text_rank",
        directed=False,
        nodes=(
            GraphNodeView(node_id="a", label="پردازش", score=0.0, group=0),
            GraphNodeView(node_id="b", label="زبان", score=0.0, group=1),
        ),
        edges=(),
        positions={"a": (0.0, 0.0), "b": (1.0, 0.5)},
        title="گراف ساده",
    )
    plt.close(plotter.render_graph_network(undirected_no_edges, style=style))

    # Undirected graph with edges (including zero edge weight branch).
    undirected_with_edges = GraphNetworkPlotData(
        model_name="single_rank",
        directed=False,
        nodes=(
            GraphNodeView(node_id="a", label="پردازش", score=0.9, group=0),
            GraphNodeView(node_id="b", label="زبان", score=0.3, group=0),
        ),
        edges=(GraphEdgeView(source="a", target="b", weight=0.0),),
        positions={"a": (0.0, 0.0), "b": (1.0, 0.5)},
        title="گراف یال‌دار",
    )
    plt.close(plotter.render_graph_network(undirected_with_edges, style=style))

    # Zero-score topic cluster.
    zero_topic = TopicClusterPlotData(
        model_name="topic_rank",
        clusters=(
            TopicClusterView(
                topic_index=0,
                representative="پردازش",
                members=("پردازش",),
                score=0.0,
            ),
        ),
        title="خوشه‌ها",
    )
    plt.close(plotter.render_topic_clusters(zero_topic, style=style))

    # Position distribution with empty offsets and populated offsets.
    pos_data = PositionDistributionPlotData(
        model_name="position_rank",
        total_tokens=10,
        entries=(
            PhrasePositionEntry(phrase="پردازش", weight=0.5, offsets=(0.1, 0.8)),
            PhrasePositionEntry(phrase="زبان", weight=0.2, offsets=()),
        ),
        title="موقعیت",
    )
    plt.close(plotter.render_position_distribution(pos_data, style=style))

    # Model comparison with zero/present ranks and dark vs light cell contrast.
    cmp_data = ModelComparisonPlotData(
        model_names=("text_rank", "single_rank"),
        phrases=("پردازش", "زبان"),
        scores=((1.0, 0.0), (0.3, 0.85)),
        ranks=((1, 0), (2, 1)),
        title="مقایسه",
    )
    plt.close(plotter.render_model_comparison(cmp_data, style=style))

    # Long RTL highlights exercising line wrapping, vertical overflow,
    # and empty legend branch.
    long_tokens = tuple(
        HighlightToken(
            text="،" if idx == 4 else f"کلیدواژه‌های‌بلند{idx}",
            score=0.8 if idx % 3 == 0 else 0.0,
            phrase=f"کلیدواژه‌های‌بلند{idx}" if idx % 3 == 0 else None,
        )
        for idx in range(180)
    )
    hl_data = TextHighlightPlotData(
        model_name="text_rank",
        tokens=long_tokens,
        legend_phrases=(),
        title="برجسته‌سازی",
    )
    plt.close(plotter.render_text_highlights(hl_data, style=style))

    # Opening bracket carried cleanly across line wrap + legend width break.
    wrap_tokens = tuple(
        [HighlightToken(text="پردازش", score=0.0, phrase=None)] * 6
        + [
            HighlightToken(text="(", score=0.0, phrase=None),
            HighlightToken(
                text="کلیدواژه طولانی برای شکستن خط",
                score=0.9,
                phrase="کلیدواژه طولانی برای شکستن خط",
            ),
            HighlightToken(text=")", score=0.0, phrase=None),
        ]
    )
    narrow_hl = TextHighlightPlotData(
        model_name="text_rank",
        tokens=wrap_tokens,
        legend_phrases=(
            ("عبارت کلیدی اول بسیار طولانی", 0.9),
            ("عبارت کلیدی دوم بسیار طولانی", 0.8),
            ("عبارت کلیدی سوم بسیار طولانی", 0.7),
            ("عبارت کلیدی چهارم بسیار طولانی", 0.6),
            ("عبارت کلیدی پنجم بسیار طولانی", 0.5),
        ),
        title="برجسته‌سازی فشرده",
    )
    narrow_style = PlotStyle(theme="dark", dpi=96, figsize=(5.2, 4.0))
    plt.close(plotter.render_text_highlights(narrow_hl, style=narrow_style))


def test_plotter_network_specialized_edge_cases() -> None:
    """Exercise membership-only, pill budget, repulsion, and panel edges."""
    plotter = MatplotlibKeyphrasePlotter()
    style = PlotStyle(theme="light", dpi=96)

    # 1. Membership-only TopicRank graph (no structural edges, group at origin,
    #    >2 extra topic members, and a non-rep node seated at group center).
    topic_only = GraphNetworkPlotData(
        model_name="topic_rank",
        directed=False,
        mode="topic_graph",
        nodes=(
            GraphNodeView(
                node_id="0",
                label="پردازش زبان طبیعی",
                score=0.8,
                group=0,
                kind="topic",
                is_representative=True,
                topic_label="T1",
            ),
            GraphNodeView(
                node_id="m1",
                label="پردازش زبان فارسی",
                score=0.4,
                group=0,
                kind="topic_member",
                is_representative=False,
                topic_label="T1",
            ),
        ),
        edges=(
            GraphEdgeView(
                source="0",
                target="m1",
                weight=2.0,
                kind="topic_membership",
            ),
        ),
        positions={"0": (0.0, 0.0), "m1": (0.0, 0.0)},
        groups=(
            GraphGroupView(
                group_id=0,
                badge="T1",
                title="پردازش زبان طبیعی",
                score=0.8,
                member_labels=("الف", "ب", "پ", "ت"),
                node_ids=("0", "m1"),
                total_members=4,
                center=(0.0, 0.0),
                radius=0.6,
            ),
        ),
        title="Topic Membership Only",
        subtitle="Testing origin badge and zero structural edges",
        total_graph_nodes=1,
        total_graph_edges=0,
        total_topics=1,
    )
    plt.close(plotter.render_graph_network(topic_only, style=style))

    # 2. Dense highlighted weighted edges exercising: short-edge skip,
    #    obstacle-clearance skip, 4-pill budget cap, wide canvas aspect,
    #    isolated node neutral coloring, singleton community skip, and
    #    badge+node repulsion pushing labels beyond leader threshold.
    nodes = tuple(
        GraphNodeView(
            node_id=f"n{i}",
            label=f"عبارت طولانی تست شماره {i}",
            score=1.0 - i * 0.08,
            group=0 if i < 2 else (1 if i == 2 else 2),
            kind="word",
            is_representative=(i == 0),
            topic_label="C1" if i < 2 else ("C2" if i == 2 else None),
        )
        for i in range(7)
    )
    positions = {
        "n0": (-6.0, 0.0),
        "n1": (-5.95, 0.02),
        "n2": (0.0, 0.0),
        "n3": (6.0, 0.0),
        "n4": (0.0, 1.5),
        "n5": (-3.0, -1.2),
        "n6": (3.0, 1.2),
    }
    edges = (
        GraphEdgeView("n0", "n1", weight=9.5, kind="cooccurrence", highlighted=True),
        GraphEdgeView("n0", "n3", weight=8.5, kind="cooccurrence", highlighted=True),
        GraphEdgeView("n0", "n4", weight=7.5, kind="cooccurrence", highlighted=True),
        GraphEdgeView("n3", "n4", weight=6.5, kind="cooccurrence", highlighted=True),
        GraphEdgeView("n5", "n6", weight=5.5, kind="cooccurrence", highlighted=True),
        GraphEdgeView("n0", "n5", weight=4.5, kind="cooccurrence", highlighted=True),
        GraphEdgeView("n4", "n6", weight=3.5, kind="cooccurrence", highlighted=True),
        GraphEdgeView("n1", "n2", weight=1.0, kind="cooccurrence", highlighted=False),
    )
    wide_word = GraphNetworkPlotData(
        model_name="single_rank",
        directed=False,
        mode="word_cooccurrence",
        nodes=nodes,
        edges=edges,
        positions=positions,
        groups=(
            GraphGroupView(
                group_id=0,
                badge="C1",
                title="عبارت",
                score=1.0,
                member_labels=("یک", "دو"),
                node_ids=("n0", "n1"),
                total_members=2,
                center=(-5.97, 0.01),
                radius=0.35,
            ),
            GraphGroupView(
                group_id=1,
                badge="C2",
                title="تکی",
                score=0.8,
                member_labels=("سه",),
                node_ids=("n2",),
                total_members=1,
                center=(0.0, 0.0),
                radius=0.35,
            ),
        ),
        title="Wide Word Graph",
        subtitle="",
        total_graph_nodes=7,
        total_graph_edges=8,
        top_keyphrases=(),
    )
    plt.close(plotter.render_graph_network(wide_word, style=style))

    # 3. PositionRank without weights and keyphrases-only word panel.
    pos_missing = GraphNetworkPlotData(
        model_name="position_rank",
        directed=False,
        mode="position_biased",
        nodes=(
            GraphNodeView(
                node_id="a",
                label="پردازش",
                score=0.5,
                group=0,
                kind="word",
                position_weight=None,
            ),
        ),
        edges=(),
        positions={"a": (0.0, 0.0)},
        title="Position Fallback",
        subtitle="Uniform fallback",
        total_graph_nodes=1,
        total_graph_edges=0,
        top_keyphrases=(("پردازش زبان", 0.5),),
    )
    plt.close(plotter.render_graph_network(pos_missing, style=style))

    kp_only_word = GraphNetworkPlotData(
        model_name="text_rank",
        directed=False,
        mode="word_cooccurrence",
        nodes=(
            GraphNodeView(node_id="a", label="زبان", score=0.5, group=0, kind="word"),
        ),
        edges=(),
        positions={"a": (0.0, 0.0)},
        title="Keyphrases Only Panel",
        total_graph_nodes=1,
        total_graph_edges=0,
        top_keyphrases=(("زبان فارسی", 0.5),),
    )
    plt.close(plotter.render_graph_network(kp_only_word, style=style))


def _visual_order(tokens: tuple[HighlightToken, ...]) -> list[str]:
    """Render highlights and return drawn body texts sorted left to right."""
    phrases = tuple(
        dict.fromkeys((t.phrase, t.score) for t in tokens if t.phrase is not None)
    )
    data = TextHighlightPlotData(
        model_name="topic_rank",
        tokens=tokens,
        legend_phrases=tuple((p, s) for p, s in phrases if p is not None),
        title="Mixed direction",
    )
    with patch(
        "perke.infrastructure.services.matplotlib_keyphrase_plotter"
        ".has_native_rtl_shaping",
        return_value=True,
    ):
        figure = MatplotlibKeyphrasePlotter().render_text_highlights(
            data, style=PlotStyle(dpi=60)
        )
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()  # type: ignore[attr-defined]
    drawn = [
        (text.get_window_extent(renderer).x0, text.get_text())
        for axes in figure.axes
        for text in axes.texts
        if text.get_zorder() == 2.4
    ]
    plt.close(figure)
    return [text for _, text in sorted(drawn)]


def test_text_highlights_keep_latin_runs_left_to_right() -> None:
    """Verify adjacent Latin tokens read left to right inside Persian text."""
    plain = tuple(
        HighlightToken(text=word, score=0.0, phrase=None)
        for word in ("این", "New", "York", "2026", ",", "Paris", "است")
    )
    assert _visual_order(plain) == ["است", "New", "York", "2026", ",", "Paris", "این"]

    mixed = (
        HighlightToken(text="شهر", score=0.0, phrase=None),
        HighlightToken(text="New", score=1.0, phrase="New York"),
        HighlightToken(text="York", score=1.0, phrase="New York"),
        HighlightToken(text="City", score=0.0, phrase=None),
        HighlightToken(text="(", score=0.0, phrase=None),
        HighlightToken(text="بزرگ", score=0.0, phrase=None),
        HighlightToken(text=")", score=0.0, phrase=None),
    )
    assert _visual_order(mixed) == ["(", "بزرگ", ")", "New York", "City", "شهر"]
