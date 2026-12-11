"""Matplotlib + arabic-reshaper + python-bidi Persian RTL plot renderer."""

import re
from dataclasses import dataclass
from pathlib import Path

import arabic_reshaper
import numpy as np
from bidi.algorithm import get_display
from matplotlib import font_manager, ft2font
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.domain.plotting import (
    GraphNetworkPlotData,
    KeyphraseBarChartData,
    ModelComparisonPlotData,
    PlotStyle,
    PositionDistributionPlotData,
    TextHighlightPlotData,
    TopicClusterPlotData,
)
from perke.domain.types import PlotTheme

PERSIAN_CHAR_PATTERN = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]"
)
PREFERRED_PERSIAN_FONTS: tuple[str, ...] = (
    "Vazirmatn",
    "Vazir",
    "Noto Naskh Arabic",
    "Noto Sans Arabic",
    "DejaVu Sans",
)


@dataclass(frozen=True)
class ThemePalette:
    """Color tokens for light and dark plot themes."""

    figure_bg: str
    axes_bg: str
    text: str
    muted: str
    grid: str
    border: str
    accent: str
    accent_soft: str
    secondary: str
    edge: str
    clusters: tuple[str, ...]
    heatmap_stops: tuple[str, str, str]


THEME_PALETTES: dict[PlotTheme, ThemePalette] = {
    "light": ThemePalette(
        figure_bg="#ffffff",
        axes_bg="#f8fafc",
        text="#0f172a",
        muted="#475569",
        grid="#e2e8f0",
        border="#cbd5e1",
        accent="#0d9488",
        accent_soft="#ccfbf1",
        secondary="#4f46e5",
        edge="#94a3b8",
        clusters=(
            "#0d9488",
            "#4f46e5",
            "#d97706",
            "#db2777",
            "#2563eb",
            "#059669",
            "#7c3aed",
            "#dc2626",
        ),
        heatmap_stops=("#f1f5f9", "#5eead4", "#0f766e"),
    ),
    "dark": ThemePalette(
        figure_bg="#0d1117",
        axes_bg="#161b22",
        text="#f1f5f9",
        muted="#94a3b8",
        grid="#273142",
        border="#334155",
        accent="#2dd4bf",
        accent_soft="#134e4a",
        secondary="#818cf8",
        edge="#64748b",
        clusters=(
            "#2dd4bf",
            "#818cf8",
            "#fbbf24",
            "#f472b6",
            "#60a5fa",
            "#34d399",
            "#a78bfa",
            "#f87171",
        ),
        heatmap_stops=("#161b22", "#0f766e", "#5eead4"),
    ),
}


def has_native_rtl_shaping() -> bool:
    """Return whether Matplotlib includes libraqm for native RTL shaping."""
    return bool(getattr(ft2font, "__libraqm_version__", None))


def shape_persian_text(
    text: str,
    use_native_shaping: bool | None = None,
) -> str:
    """Prepare Persian/Arabic text for Matplotlib rendering.

    Matplotlib builds linked with `libraqm` (HarfBuzz + FriBidi) shape and
    reorder RTL Persian text natively; applying `arabic_reshaper` and
    `python-bidi` on top would double-reverse glyphs. When `libraqm` is
    unavailable, this helper falls back to `arabic_reshaper` + `python-bidi`.

    Args:
        text: Raw Persian, English, or mixed string.
        use_native_shaping: Optional override for native RTL shaping detection.

    Returns:
        String ready for Matplotlib text rendering.
    """
    if not PERSIAN_CHAR_PATTERN.search(text):
        return text
    native = (
        has_native_rtl_shaping() if use_native_shaping is None else use_native_shaping
    )
    if native:
        return text
    reshaped = arabic_reshaper.reshape(text)
    return str(get_display(reshaped))


def resolve_persian_font(preferred: str | None = None) -> str:
    """Choose the best available font family with Persian glyph coverage.

    Args:
        preferred: Optional user-requested font family name.

    Returns:
        Installed font family name, defaulting to `"DejaVu Sans"`.
    """
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    candidates = (
        (preferred, *PREFERRED_PERSIAN_FONTS)
        if preferred is not None
        else PREFERRED_PERSIAN_FONTS
    )
    for name in candidates:
        if name in installed:
            return name
    return "DejaVu Sans"


def _get_palette(theme: PlotTheme) -> ThemePalette:
    """Return the `ThemePalette` for `theme`."""
    return THEME_PALETTES[theme]


def _create_figure(
    figsize: tuple[float, float],
    dpi: int,
    palette: ThemePalette,
) -> tuple[Figure, Axes]:
    """Create a headless Matplotlib Figure and primary Axes."""
    figure = Figure(figsize=figsize, dpi=dpi, facecolor=palette.figure_bg)
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    axes.set_facecolor(palette.axes_bg)
    return figure, axes


def _style_axes_frame(axes: Axes, palette: ThemePalette) -> None:
    """Apply clean modern frame styling with muted borders."""
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_color(palette.border)
    axes.spines["bottom"].set_color(palette.border)
    axes.tick_params(colors=palette.text, labelsize=10)


def _finalize_figure(
    figure: Figure,
    output_path: Path | None,
    dpi: int,
    palette: ThemePalette,
) -> Figure:
    """Save `figure` when `output_path` is provided and return `figure`."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=palette.figure_bg,
            edgecolor="none",
        )
    return figure


def _compute_bar_colors(
    count: int, palette: ThemePalette
) -> list[tuple[float, float, float, float]]:
    """Build a smooth gradient from secondary accent to primary accent."""
    cmap = LinearSegmentedColormap.from_list(
        "perke_bars",
        [palette.secondary, palette.accent],
    )
    positions = np.linspace(0.15, 0.95, count) if count > 1 else np.array([0.85])
    colors: list[tuple[float, float, float, float]] = []
    for pos in positions:
        rgba = cmap(float(pos))
        colors.append((float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])))
    return colors


def _draw_graph_edges(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
) -> None:
    """Render weighted undirected or curved directed edges on `axes`."""
    if not data.edges:
        return
    max_weight = max((edge.weight for edge in data.edges), default=1.0)
    scale = max_weight if max_weight > 0.0 else 1.0

    for edge in data.edges:
        src_pos = data.positions[edge.source]
        dst_pos = data.positions[edge.target]
        strength = min(max(edge.weight / scale, 0.1), 1.0)
        line_width = 0.6 + 2.4 * (strength**1.5)
        alpha = 0.08 + 0.62 * (strength**2)
        if data.directed:
            arrow = FancyArrowPatch(
                src_pos,
                dst_pos,
                arrowstyle="-|>",
                mutation_scale=9,
                shrinkA=14,
                shrinkB=14,
                connectionstyle="arc3,rad=0.09",
                linewidth=line_width,
                color=palette.edge,
                alpha=alpha,
                zorder=1,
            )
            axes.add_patch(arrow)
        else:
            axes.plot(
                [src_pos[0], dst_pos[0]],
                [src_pos[1], dst_pos[1]],
                linewidth=line_width,
                color=palette.edge,
                alpha=alpha,
                zorder=1,
            )


def _draw_graph_nodes(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str,
) -> None:
    """Render score-sized nodes and RTL pill labels on `axes`."""
    max_score = max((node.score for node in data.nodes), default=1.0)
    scale = max_score if max_score > 0.0 else 1.0
    xs = [data.positions[node.node_id][0] for node in data.nodes]
    ys = [data.positions[node.node_id][1] for node in data.nodes]
    sizes = [240.0 + 960.0 * (node.score / scale) for node in data.nodes]
    colors = [
        palette.clusters[node.group % len(palette.clusters)] for node in data.nodes
    ]

    axes.scatter(
        xs,
        ys,
        s=sizes,
        c=colors,
        edgecolors=palette.figure_bg,
        linewidths=2.0,
        alpha=0.95,
        zorder=3,
    )

    for node in data.nodes:
        x_coord, y_coord = data.positions[node.node_id]
        label = shape_persian_text(node.label)
        axes.text(
            x_coord,
            y_coord + 0.07,
            label,
            fontfamily=font_family,
            fontsize=9.5,
            fontweight="semibold",
            color=palette.text,
            ha="center",
            va="bottom",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": palette.figure_bg,
                "edgecolor": palette.border,
                "alpha": 0.88,
                "linewidth": 0.7,
            },
            zorder=4,
        )


def _format_cluster_members(members: tuple[str, ...], max_shown: int = 3) -> str:
    """Format member phrases into a compact RTL-ready summary string."""
    shown = list(members[:max_shown])
    suffix = f" (+{len(members) - max_shown})" if len(members) > max_shown else ""
    joined = "، ".join(shown)
    return shape_persian_text(joined) + suffix


class MatplotlibKeyphrasePlotter(IKeyphrasePlotter):
    """Renders pure `perke` plot models into Matplotlib RTL figures."""

    def render_keyphrase_bar(
        self,
        data: KeyphraseBarChartData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = resolve_persian_font(style.font_family)
        count = len(data.phrases)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (10.0, max(4.2, 0.56 * count + 1.6))
        )
        figure, axes = _create_figure(figsize=figsize, dpi=style.dpi, palette=palette)

        y_positions = np.arange(count)
        reversed_weights = list(reversed(data.weights))
        reversed_phrases = [
            shape_persian_text(phrase) for phrase in reversed(data.phrases)
        ]
        reversed_freqs = list(reversed(data.frequencies))
        bar_colors = _compute_bar_colors(count, palette)

        bars = axes.barh(
            y_positions,
            reversed_weights,
            height=0.64,
            color=bar_colors,
            edgecolor="none",
            zorder=3,
        )

        max_weight = max(reversed_weights) if reversed_weights else 1.0
        x_limit = max_weight * 1.24 if max_weight > 0.0 else 1.0
        axes.set_xlim(0.0, x_limit)
        axes.set_yticks(y_positions)
        axes.set_yticklabels(
            reversed_phrases, fontfamily=font_family, fontsize=10.5, color=palette.text
        )
        axes.set_xlabel(
            "Keyphrase Weight",
            fontfamily=font_family,
            fontsize=10.5,
            color=palette.muted,
            labelpad=8,
        )
        axes.xaxis.grid(True, linestyle="--", alpha=0.7, color=palette.grid, zorder=0)
        axes.set_axisbelow(True)
        _style_axes_frame(axes, palette)

        for bar, weight, freq in zip(bars, reversed_weights, reversed_freqs):
            y_center = bar.get_y() + bar.get_height() / 2.0
            axes.text(
                weight + x_limit * 0.015,
                y_center,
                f"{weight:.4f}  (×{freq})",
                fontfamily=font_family,
                fontsize=9.2,
                color=palette.muted,
                va="center",
                ha="left",
            )

        title = shape_persian_text(
            style.title if style.title is not None else data.title
        )
        axes.set_title(
            title,
            fontfamily=font_family,
            fontsize=13,
            fontweight="bold",
            color=palette.text,
            pad=14,
            loc="left",
        )
        figure.tight_layout()
        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_graph_network(
        self,
        data: GraphNetworkPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = resolve_persian_font(style.font_family)
        figsize = style.figsize if style.figsize is not None else (10.5, 7.2)
        figure, axes = _create_figure(figsize=figsize, dpi=style.dpi, palette=palette)

        _draw_graph_edges(axes, data, palette)
        _draw_graph_nodes(axes, data, palette, font_family)

        xs = [coord[0] for coord in data.positions.values()]
        ys = [coord[1] for coord in data.positions.values()]
        x_pad = max((max(xs) - min(xs)) * 0.22, 0.25)
        y_pad = max((max(ys) - min(ys)) * 0.24, 0.25)
        axes.set_xlim(min(xs) - x_pad, max(xs) + x_pad)
        axes.set_ylim(min(ys) - y_pad, max(ys) + y_pad)
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_color(palette.border)

        title = shape_persian_text(
            style.title if style.title is not None else data.title
        )
        axes.set_title(
            title,
            fontfamily=font_family,
            fontsize=13,
            fontweight="bold",
            color=palette.text,
            pad=12,
            loc="left",
        )
        axes.text(
            0.99,
            0.02,
            f"Nodes: {len(data.nodes)}  |  Edges: {len(data.edges)}",
            transform=axes.transAxes,
            fontfamily=font_family,
            fontsize=9,
            color=palette.muted,
            ha="right",
            va="bottom",
        )
        figure.tight_layout()
        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_topic_clusters(
        self,
        data: TopicClusterPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = resolve_persian_font(style.font_family)
        count = len(data.clusters)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (11.0, max(4.5, 0.72 * count + 1.6))
        )
        figure, axes = _create_figure(figsize=figsize, dpi=style.dpi, palette=palette)

        reversed_clusters = list(reversed(data.clusters))
        y_positions = np.arange(count)
        scores = [cluster.score for cluster in reversed_clusters]
        labels = [
            shape_persian_text(cluster.representative) for cluster in reversed_clusters
        ]
        colors = [
            palette.clusters[cluster.topic_index % len(palette.clusters)]
            for cluster in reversed_clusters
        ]

        bars = axes.barh(
            y_positions, scores, height=0.58, color=colors, edgecolor="none", zorder=3
        )
        max_score = max(scores) if scores else 1.0
        x_limit = max_score * 1.95 if max_score > 0.0 else 1.0
        axes.set_xlim(0.0, x_limit)
        axes.set_yticks(y_positions)
        axes.set_yticklabels(
            labels,
            fontfamily=font_family,
            fontsize=10.5,
            fontweight="semibold",
            color=palette.text,
        )
        axes.set_xlabel(
            "Aggregate Topic Weight",
            fontfamily=font_family,
            fontsize=10.5,
            color=palette.muted,
            labelpad=8,
        )
        axes.xaxis.grid(True, linestyle="--", alpha=0.7, color=palette.grid, zorder=0)
        axes.set_axisbelow(True)
        _style_axes_frame(axes, palette)

        for bar, cluster in zip(bars, reversed_clusters):
            y_center = bar.get_y() + bar.get_height() / 2.0
            summary = (
                f"{cluster.score:.3f}  |  {_format_cluster_members(cluster.members)}"
            )
            axes.text(
                cluster.score + x_limit * 0.015,
                y_center,
                summary,
                fontfamily=font_family,
                fontsize=9.0,
                color=palette.muted,
                va="center",
                ha="left",
            )

        title = shape_persian_text(
            style.title if style.title is not None else data.title
        )
        axes.set_title(
            title,
            fontfamily=font_family,
            fontsize=13,
            fontweight="bold",
            color=palette.text,
            pad=14,
            loc="left",
        )
        figure.tight_layout()
        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_position_distribution(
        self,
        data: PositionDistributionPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = resolve_persian_font(style.font_family)
        count = len(data.entries)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (10.5, max(4.2, 0.56 * count + 1.6))
        )
        figure, axes = _create_figure(figsize=figsize, dpi=style.dpi, palette=palette)

        axes.axvspan(0.0, 0.25, color=palette.accent_soft, alpha=0.35, zorder=0)
        reversed_entries = list(reversed(data.entries))
        y_positions = np.arange(count)
        max_weight = max((entry.weight for entry in reversed_entries), default=1.0)
        scale = max_weight if max_weight > 0.0 else 1.0

        for idx, entry in enumerate(reversed_entries):
            color = palette.clusters[idx % len(palette.clusters)]
            axes.axhline(idx, color=palette.grid, linewidth=1.0, zorder=1)
            marker_size = 55.0 + 135.0 * (entry.weight / scale)
            axes.scatter(
                list(entry.offsets),
                [idx] * len(entry.offsets),
                s=marker_size,
                color=color,
                edgecolors=palette.figure_bg,
                linewidths=1.2,
                zorder=3,
            )
            axes.text(
                1.02,
                idx,
                f"×{len(entry.offsets)}",
                fontfamily=font_family,
                fontsize=9.0,
                color=palette.muted,
                va="center",
                ha="left",
            )

        axes.set_xlim(-0.03, 1.1)
        axes.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        axes.set_xticklabels(
            ["0%", "25%", "50%", "75%", "100%"], fontfamily=font_family
        )
        axes.set_yticks(y_positions)
        axes.set_yticklabels(
            [shape_persian_text(entry.phrase) for entry in reversed_entries],
            fontfamily=font_family,
            fontsize=10.5,
            color=palette.text,
        )
        axes.set_xlabel(
            f"Normalized Document Position ({data.total_tokens} tokens)",
            fontfamily=font_family,
            fontsize=10.5,
            color=palette.muted,
            labelpad=8,
        )
        axes.xaxis.grid(True, linestyle="--", alpha=0.6, color=palette.grid, zorder=0)
        _style_axes_frame(axes, palette)

        title = shape_persian_text(
            style.title if style.title is not None else data.title
        )
        axes.set_title(
            title,
            fontfamily=font_family,
            fontsize=13,
            fontweight="bold",
            color=palette.text,
            pad=14,
            loc="left",
        )
        figure.tight_layout()
        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_model_comparison(
        self,
        data: ModelComparisonPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = resolve_persian_font(style.font_family)
        row_count = len(data.phrases)
        col_count = len(data.model_names)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (max(8.5, 1.75 * col_count + 2.8), max(4.8, 0.55 * row_count + 2.0))
        )
        figure, axes = _create_figure(figsize=figsize, dpi=style.dpi, palette=palette)

        matrix = np.array(data.scores, dtype=float)
        cmap = LinearSegmentedColormap.from_list(
            "perke_heatmap", list(palette.heatmap_stops)
        )
        image = axes.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

        axes.set_xticks(np.arange(col_count))
        axes.set_xticklabels(
            data.model_names,
            fontfamily=font_family,
            fontsize=10.0,
            fontweight="semibold",
            color=palette.text,
        )
        axes.set_yticks(np.arange(row_count))
        axes.set_yticklabels(
            [shape_persian_text(phrase) for phrase in data.phrases],
            fontfamily=font_family,
            fontsize=10.5,
            color=palette.text,
        )

        for row_idx in range(row_count):
            for col_idx in range(col_count):
                score = data.scores[row_idx][col_idx]
                rank = data.ranks[row_idx][col_idx]
                cell_label = f"#{rank}\n{score:.2f}" if rank > 0 else "—"
                high_contrast = (
                    "#ffffff"
                    if (style.theme == "light" and score >= 0.58)
                    else (
                        "#0f172a"
                        if (style.theme == "dark" and score >= 0.65)
                        else palette.text
                    )
                )
                axes.text(
                    col_idx,
                    row_idx,
                    cell_label,
                    fontfamily=font_family,
                    fontsize=8.8,
                    fontweight="semibold" if rank > 0 else "normal",
                    color=high_contrast if rank > 0 else palette.muted,
                    ha="center",
                    va="center",
                )

        axes.set_xticks(np.arange(-0.5, col_count, 1.0), minor=True)
        axes.set_yticks(np.arange(-0.5, row_count, 1.0), minor=True)
        axes.grid(which="minor", color=palette.figure_bg, linestyle="-", linewidth=2.0)
        axes.tick_params(which="minor", bottom=False, left=False)
        for spine in axes.spines.values():
            spine.set_visible(False)

        colorbar = figure.colorbar(image, ax=axes, fraction=0.035, pad=0.03)
        colorbar.set_label(
            "Normalized Score",
            fontfamily=font_family,
            fontsize=9.5,
            color=palette.muted,
        )
        colorbar.ax.tick_params(colors=palette.muted, labelsize=9)
        colorbar.outline.set_edgecolor(palette.border)

        title = shape_persian_text(
            style.title if style.title is not None else data.title
        )
        axes.set_title(
            title,
            fontfamily=font_family,
            fontsize=13,
            fontweight="bold",
            color=palette.text,
            pad=14,
            loc="left",
        )
        figure.tight_layout()
        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_text_highlights(
        self,
        data: TextHighlightPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = resolve_persian_font(style.font_family)
        estimated_lines = max(4, (len(data.tokens) // 11) + 3)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (11.2, max(4.6, 0.58 * estimated_lines + 1.8))
        )
        figure, axes = _create_figure(figsize=figsize, dpi=style.dpi, palette=palette)

        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_color(palette.border)

        phrase_colors = {
            phrase: palette.clusters[idx % len(palette.clusters)]
            for idx, (phrase, _) in enumerate(data.legend_phrases)
        }

        line_y = 0.91
        legend_x = 0.97
        for phrase, weight in data.legend_phrases[:5]:
            chip_text = shape_persian_text(phrase)
            chip_width = min(max(len(phrase) * 0.0095 + 0.085, 0.125), 0.27)
            if legend_x - chip_width < 0.03:
                break
            chip_color = phrase_colors[phrase]
            patch = FancyBboxPatch(
                (legend_x - chip_width, line_y - 0.032),
                chip_width,
                0.064,
                boxstyle="round,pad=0.006,rounding_size=0.015",
                facecolor=to_rgba(chip_color, 0.18),
                edgecolor=chip_color,
                linewidth=1.1,
                zorder=2,
            )
            axes.add_patch(patch)
            axes.text(
                legend_x - chip_width / 2.0,
                line_y,
                f"{chip_text}  ({weight:.2f})",
                fontfamily=font_family,
                fontsize=8.6,
                fontweight="semibold",
                color=palette.text,
                ha="center",
                va="center",
                zorder=3,
            )
            legend_x -= chip_width + 0.014

        axes.axhline(0.84, color=palette.grid, linewidth=1.0)

        cursor_x = 0.97
        cursor_y = 0.76
        row_step = 0.72 / max(estimated_lines, 5)
        min_y = cursor_y
        for token in data.tokens:
            shaped = shape_persian_text(token.text)
            is_punct = len(token.text) == 1 and not token.text.isalnum()
            token_width = (
                0.014
                if is_punct
                else min(max(len(token.text) * 0.0095 + 0.02, 0.032), 0.26)
            )
            if cursor_x - token_width < 0.03:
                cursor_x = 0.97
                cursor_y -= row_step
                if cursor_y < 0.06:
                    break

            min_y = cursor_y
            if token.phrase is not None and token.score > 0.0:
                highlight_color = phrase_colors.get(token.phrase, palette.accent)
                alpha = 0.16 + 0.24 * token.score
                pill = FancyBboxPatch(
                    (cursor_x - token_width, cursor_y - row_step * 0.34),
                    token_width,
                    row_step * 0.68,
                    boxstyle="round,pad=0.004,rounding_size=0.012",
                    facecolor=to_rgba(highlight_color, alpha),
                    edgecolor=to_rgba(highlight_color, 0.65),
                    linewidth=0.9,
                    zorder=2,
                )
                axes.add_patch(pill)

            axes.text(
                cursor_x - token_width / 2.0,
                cursor_y,
                shaped,
                fontfamily=font_family,
                fontsize=10.2,
                fontweight="semibold" if token.phrase is not None else "normal",
                color=palette.text,
                ha="center",
                va="center",
                zorder=3,
            )
            cursor_x -= token_width + 0.008

        axes.set_ylim(max(0.0, min_y - row_step * 0.9), 1.0)

        title = shape_persian_text(
            style.title if style.title is not None else data.title
        )
        axes.set_title(
            title,
            fontfamily=font_family,
            fontsize=13,
            fontweight="bold",
            color=palette.text,
            pad=12,
            loc="left",
        )
        figure.tight_layout()
        return _finalize_figure(figure, output_path, style.dpi, palette)
