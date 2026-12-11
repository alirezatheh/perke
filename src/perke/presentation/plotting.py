"""High-level plotting facade for Persian RTL keyphrase visualizations."""

from pathlib import Path
from typing import cast

from matplotlib.figure import Figure

from perke.application.commands.render_plot_command import RenderPlotCommand
from perke.di import get_mediator
from perke.domain.models import ExtractionResult, ModelComparisonResult
from perke.domain.plot_domain_service import (
    build_graph_network_plot_data,
    build_keyphrase_bar_chart_data,
    build_model_comparison_plot_data,
    build_position_distribution_plot_data,
    build_text_highlight_plot_data,
    build_topic_cluster_plot_data,
)
from perke.domain.plotting import PlotStyle


def _normalize_output_path(output_path: str | Path | None) -> Path | None:
    """Convert an optional string or `Path` into `Path | None`."""
    if output_path is None:
        return None
    return Path(output_path)


def _normalize_style(style: PlotStyle | None) -> PlotStyle:
    """Return `style` or the default `PlotStyle`."""
    return style if style is not None else PlotStyle()


def plot_keyphrases(
    result: ExtractionResult,
    top_n: int = 10,
    output_path: str | Path | None = None,
    style: PlotStyle | None = None,
) -> Figure:
    """Render a horizontal bar chart of top Persian keyphrases and weights.

    Args:
        result: Completed `ExtractionResult`.
        top_n: Number of top keyphrases to plot.
        output_path: Optional image path (`.png`, `.svg`, `.pdf`) to save to.
        style: Optional `PlotStyle` overriding theme, size, DPI, or title.

    Returns:
        Rendered Matplotlib `Figure`.
    """
    data = build_keyphrase_bar_chart_data(result=result, top_n=top_n)
    figure = get_mediator().send(
        RenderPlotCommand(
            data=data,
            style=_normalize_style(style),
            output_path=_normalize_output_path(output_path),
        )
    )
    return cast(Figure, figure)


def plot_graph(
    result: ExtractionResult,
    max_nodes: int = 20,
    seed: int = 42,
    output_path: str | Path | None = None,
    style: PlotStyle | None = None,
    max_edges: int | None = None,
    show_topic_members: bool = True,
) -> Figure:
    """Render a model-aware 2D network plot of the ranking graph.

    Automatically renders topic hubs with clustered candidates for TopicRank,
    shaded k-partite topic partitions with alpha-boosted leads for
    MultipartiteRank, position-bias colormaps for PositionRank, and
    co-occurrence communities for TextRank and SingleRank.

    Args:
        result: Completed `ExtractionResult` containing `.graph`.
        max_nodes: Maximum number of nodes to plot.
        seed: Deterministic force-directed layout seed.
        output_path: Optional destination file path to save the figure.
        style: Optional `PlotStyle` configuration.
        max_edges: Optional hard cap on rendered inter-node edges.
        show_topic_members: Whether TopicRank and MultipartiteRank expand
            multi-member topics to display their candidate phrases.

    Returns:
        Rendered Matplotlib `Figure`.
    """
    data = build_graph_network_plot_data(
        result=result,
        max_nodes=max_nodes,
        seed=seed,
        max_edges=max_edges,
        show_topic_members=show_topic_members,
    )
    figure = get_mediator().send(
        RenderPlotCommand(
            data=data,
            style=_normalize_style(style),
            output_path=_normalize_output_path(output_path),
        )
    )
    return cast(Figure, figure)


def plot_topics(
    result: ExtractionResult,
    max_topics: int = 10,
    output_path: str | Path | None = None,
    style: PlotStyle | None = None,
) -> Figure:
    """Render hierarchical topic clusters from TopicRank or MultipartiteRank.

    Args:
        result: Completed `ExtractionResult` containing `.topics`.
        max_topics: Maximum number of top clusters to display.
        output_path: Optional destination file path to save the figure.
        style: Optional `PlotStyle` configuration.

    Returns:
        Rendered Matplotlib `Figure`.
    """
    data = build_topic_cluster_plot_data(result=result, max_topics=max_topics)
    figure = get_mediator().send(
        RenderPlotCommand(
            data=data,
            style=_normalize_style(style),
            output_path=_normalize_output_path(output_path),
        )
    )
    return cast(Figure, figure)


def plot_positions(
    result: ExtractionResult,
    top_n: int = 10,
    output_path: str | Path | None = None,
    style: PlotStyle | None = None,
) -> Figure:
    """Render a normalized document-position dispersion plot for top phrases.

    Args:
        result: Completed `ExtractionResult`.
        top_n: Maximum number of keyphrases to display.
        output_path: Optional destination file path to save the figure.
        style: Optional `PlotStyle` configuration.

    Returns:
        Rendered Matplotlib `Figure`.
    """
    data = build_position_distribution_plot_data(result=result, top_n=top_n)
    figure = get_mediator().send(
        RenderPlotCommand(
            data=data,
            style=_normalize_style(style),
            output_path=_normalize_output_path(output_path),
        )
    )
    return cast(Figure, figure)


def plot_model_comparison(
    comparison: ModelComparisonResult,
    top_n: int = 10,
    output_path: str | Path | None = None,
    style: PlotStyle | None = None,
) -> Figure:
    """Render a normalized score heatmap comparing multiple extraction models.

    Args:
        comparison: Completed `ModelComparisonResult`.
        top_n: Maximum number of union phrases to include as heatmap rows.
        output_path: Optional destination file path to save the figure.
        style: Optional `PlotStyle` configuration.

    Returns:
        Rendered Matplotlib `Figure`.
    """
    data = build_model_comparison_plot_data(comparison=comparison, top_n=top_n)
    figure = get_mediator().send(
        RenderPlotCommand(
            data=data,
            style=_normalize_style(style),
            output_path=_normalize_output_path(output_path),
        )
    )
    return cast(Figure, figure)


def plot_text_highlights(
    result: ExtractionResult,
    top_n: int = 8,
    max_tokens: int = 120,
    output_path: str | Path | None = None,
    style: PlotStyle | None = None,
) -> Figure:
    """Render RTL Persian text with top keyphrases highlighted in context.

    Args:
        result: Completed `ExtractionResult`.
        top_n: Number of top keyphrases to highlight.
        max_tokens: Maximum number of leading document tokens to display.
        output_path: Optional destination file path to save the figure.
        style: Optional `PlotStyle` configuration.

    Returns:
        Rendered Matplotlib `Figure`.
    """
    data = build_text_highlight_plot_data(
        result=result,
        top_n=top_n,
        max_tokens=max_tokens,
    )
    figure = get_mediator().send(
        RenderPlotCommand(
            data=data,
            style=_normalize_style(style),
            output_path=_normalize_output_path(output_path),
        )
    )
    return cast(Figure, figure)
