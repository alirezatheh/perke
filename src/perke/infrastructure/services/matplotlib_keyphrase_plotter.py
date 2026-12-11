"""Matplotlib + arabic-reshaper + python-bidi Persian RTL plot renderer."""

import math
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.domain.plotting import (
    GraphEdgeView,
    GraphNetworkPlotData,
    GraphNodeView,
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
    highlight_ring: str
    clusters: tuple[str, ...]
    heatmap_stops: tuple[str, str, str]
    position_stops: tuple[str, str, str]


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
        highlight_ring="#f59e0b",
        clusters=(
            "#0d9488",
            "#4f46e5",
            "#d97706",
            "#db2777",
            "#2563eb",
            "#059669",
            "#7c3aed",
            "#dc2626",
            "#0891b2",
            "#c026d3",
        ),
        heatmap_stops=("#f1f5f9", "#5eead4", "#0f766e"),
        position_stops=("#94a3b8", "#0d9488", "#d97706"),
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
        highlight_ring="#fbbf24",
        clusters=(
            "#2dd4bf",
            "#818cf8",
            "#fbbf24",
            "#f472b6",
            "#60a5fa",
            "#34d399",
            "#a78bfa",
            "#f87171",
            "#22d3ee",
            "#e879f9",
        ),
        heatmap_stops=("#161b22", "#0f766e", "#5eead4"),
        position_stops=("#475569", "#2dd4bf", "#fbbf24"),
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


def _truncate_label(text: str, max_chars: int = 28) -> str:
    """Shorten overly long phrase labels cleanly with an ellipsis."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _resolve_graph_node_colors(
    data: GraphNetworkPlotData,
    palette: ThemePalette,
) -> tuple[
    dict[str, str | tuple[float, float, float, float]],
    tuple[LinearSegmentedColormap, float, float] | None,
]:
    """Compute per-node colors and optional position-bias colormap metadata."""
    if data.mode == "position_biased":
        cmap = LinearSegmentedColormap.from_list(
            "perke_position_bias",
            list(palette.position_stops),
        )
        pos_weights = [
            node.position_weight
            for node in data.nodes
            if node.position_weight is not None
        ]
        min_w = min(pos_weights) if pos_weights else 0.0
        max_w = max(pos_weights) if pos_weights else 1.0
        span = max_w - min_w
        colors: dict[str, str | tuple[float, float, float, float]] = {}
        for node in data.nodes:
            raw = node.position_weight if node.position_weight is not None else min_w
            norm = (raw - min_w) / span if span > 0.0 else 0.75
            rgba = cmap(float(norm))
            colors[node.node_id] = (
                float(rgba[0]),
                float(rgba[1]),
                float(rgba[2]),
                float(rgba[3]),
            )
        return colors, (cmap, min_w, max_w)

    has_groups = bool(data.groups)
    cluster_colors: dict[str, str | tuple[float, float, float, float]] = {}
    for node in data.nodes:
        if data.mode == "word_cooccurrence" and has_groups and node.topic_label is None:
            cluster_colors[node.node_id] = palette.edge
        else:
            cluster_colors[node.node_id] = palette.clusters[
                node.group % len(palette.clusters)
            ]
    return cluster_colors, None


def _choose_badge_position(
    center: tuple[float, float],
    radius: float,
    all_node_coords: list[tuple[float, float]],
) -> tuple[float, float]:
    """Select the highest-clearance rim coordinate for a group badge."""
    cx, cy = center
    dist = math.hypot(cx, cy)
    base_angle = math.atan2(cy, cx) if dist > 1e-6 else math.pi / 2.0
    rim_radius = radius + 0.12

    best_pos = (
        cx + rim_radius * math.cos(base_angle),
        cy + rim_radius * math.sin(base_angle),
    )
    best_score = -1.0
    for step in range(16):
        angle = base_angle + (2.0 * math.pi * step / 16.0)
        cand_x = cx + rim_radius * math.cos(angle)
        cand_y = cy + rim_radius * math.sin(angle)
        min_node_dist = min(
            (math.hypot(cand_x - nx, cand_y - ny) for nx, ny in all_node_coords),
            default=rim_radius,
        )
        outward_bonus = 0.18 * math.cos(angle - base_angle)
        score = min_node_dist + outward_bonus
        if score > best_score:
            best_score = score
            best_pos = (cand_x, cand_y)
    return best_pos


def _draw_group_enclosures(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str,
) -> list[tuple[float, float]]:
    """Draw translucent topic or community zones with color-coded badges."""
    is_topic_mode = data.mode in ("topic_graph", "multipartite")
    all_node_coords = list(data.positions.values())
    badge_positions: list[tuple[float, float]] = []

    for group in data.groups:
        if not is_topic_mode and len(group.node_ids) < 2:
            continue
        color = palette.clusters[group.group_id % len(palette.clusters)]
        fill_alpha = 0.10 if is_topic_mode else 0.075
        edge_alpha = 0.62 if is_topic_mode else 0.42
        linestyle = "--" if is_topic_mode else ":"

        zone = Circle(
            group.center,
            radius=group.radius,
            facecolor=to_rgba(color, fill_alpha),
            edgecolor=to_rgba(color, edge_alpha),
            linewidth=1.5 if is_topic_mode else 1.2,
            linestyle=linestyle,
            zorder=0.5,
        )
        axes.add_patch(zone)

        bx, by = _choose_badge_position(
            center=group.center,
            radius=group.radius,
            all_node_coords=all_node_coords,
        )
        badge_positions.append((bx, by))

        axes.text(
            bx,
            by,
            group.badge,
            fontfamily=font_family,
            fontsize=8.2,
            fontweight="bold",
            color="#ffffff",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": color,
                "edgecolor": palette.figure_bg,
                "linewidth": 1.1,
                "alpha": 0.96,
            },
            zorder=5.2,
        )
    return badge_positions


def _format_edge_weight(weight: float) -> str:
    """Format an edge weight compactly for midpoint pills."""
    if abs(weight - round(weight)) < 1e-3:
        return str(int(round(weight)))
    return f"{weight:.2f}"


def _create_structural_edge_patch(
    src_pos: tuple[float, float],
    dst_pos: tuple[float, float],
    directed: bool,
    highlighted: bool,
    line_width: float,
    stroke_color: str | tuple[float, float, float, float],
    alpha: float,
    zorder: float,
) -> FancyArrowPatch:
    """Create a styled curved directed arrow or undirected chord patch."""
    if directed:
        return FancyArrowPatch(
            src_pos,
            dst_pos,
            arrowstyle="-|>",
            mutation_scale=11 if highlighted else 8,
            shrinkA=14,
            shrinkB=16,
            connectionstyle="arc3,rad=0.11",
            linewidth=line_width,
            color=stroke_color,
            alpha=alpha,
            zorder=zorder,
        )
    return FancyArrowPatch(
        src_pos,
        dst_pos,
        arrowstyle="-",
        shrinkA=12,
        shrinkB=12,
        connectionstyle="arc3,rad=0.06",
        linewidth=line_width,
        color=stroke_color,
        alpha=alpha,
        zorder=zorder,
    )


def _draw_edge_weight_pills(
    axes: Axes,
    data: GraphNetworkPlotData,
    structural_edges: list[GraphEdgeView],
    palette: ThemePalette,
    font_family: str,
    label_anchors: dict[str, tuple[float, float]],
    min_pill_clearance: float,
) -> None:
    """Annotate up to four top highlighted edges with midpoint weight pills."""
    obstacles = list(data.positions.values()) + list(label_anchors.values())
    top_highlighted = sorted(
        (edge for edge in structural_edges if edge.highlighted),
        key=lambda item: item.weight,
        reverse=True,
    )
    labeled_count = 0
    for edge in top_highlighted:
        if labeled_count >= 4:
            break
        src_pos = data.positions[edge.source]
        dst_pos = data.positions[edge.target]
        dx = dst_pos[0] - src_pos[0]
        dy = dst_pos[1] - src_pos[1]
        if math.hypot(dx, dy) < 0.85:
            continue
        curve = 0.08 if data.directed else 0.04
        mx = 0.5 * (src_pos[0] + dst_pos[0]) - curve * dy
        my = 0.5 * (src_pos[1] + dst_pos[1]) + curve * dx
        if any(
            math.hypot(mx - ox, my - oy) < min_pill_clearance for ox, oy in obstacles
        ):
            continue
        axes.text(
            mx,
            my,
            _format_edge_weight(edge.weight),
            fontfamily=font_family,
            fontsize=7.2,
            fontweight="semibold",
            color=palette.muted,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": palette.figure_bg,
                "edgecolor": palette.border,
                "linewidth": 0.6,
                "alpha": 0.90,
            },
            zorder=2.6,
        )
        obstacles.append((mx, my))
        labeled_count += 1


def _draw_graph_edges(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    node_colors: dict[str, str | tuple[float, float, float, float]],
    font_family: str,
    label_anchors: dict[str, tuple[float, float]],
    min_pill_clearance: float,
) -> None:
    """Render membership spokes, curved arrows, and weighted chords."""
    if not data.edges:
        return

    membership_edges = [edge for edge in data.edges if edge.kind == "topic_membership"]
    structural_edges = [edge for edge in data.edges if edge.kind != "topic_membership"]

    for edge in membership_edges:
        src_pos = data.positions[edge.source]
        dst_pos = data.positions[edge.target]
        axes.plot(
            [src_pos[0], dst_pos[0]],
            [src_pos[1], dst_pos[1]],
            linestyle="--",
            linewidth=1.5,
            color=node_colors[edge.source],
            alpha=0.68,
            zorder=1.6,
        )

    if not structural_edges:
        return

    weights = [edge.weight for edge in structural_edges]
    max_weight = max(weights)
    min_weight = min(weights)
    scale = max_weight if max_weight > 0.0 else 1.0

    ordered_edges = sorted(
        structural_edges,
        key=lambda item: (item.highlighted, item.weight),
    )
    for edge in ordered_edges:
        strength = min(max(edge.weight / scale, 0.12), 1.0)
        if edge.highlighted:
            line_width = 1.6 + 1.3 * strength
            alpha = 0.78
            stroke_color: str | tuple[float, float, float, float] = (
                node_colors[edge.target]
                if edge.kind == "multipartite"
                else palette.accent
            )
            zorder = 2.2
        else:
            line_width = 0.65 + 0.85 * strength
            alpha = 0.16 + 0.18 * strength
            stroke_color = palette.edge
            zorder = 1.1
        axes.add_patch(
            _create_structural_edge_patch(
                src_pos=data.positions[edge.source],
                dst_pos=data.positions[edge.target],
                directed=data.directed,
                highlighted=edge.highlighted,
                line_width=line_width,
                stroke_color=stroke_color,
                alpha=alpha,
                zorder=zorder,
            )
        )

    if max_weight > min_weight:
        _draw_edge_weight_pills(
            axes=axes,
            data=data,
            structural_edges=structural_edges,
            palette=palette,
            font_family=font_family,
            label_anchors=label_anchors,
            min_pill_clearance=min_pill_clearance,
        )


def _repel_labels_once(
    node_ids: list[str],
    label_pos: dict[str, list[float]],
    box_sizes: dict[str, tuple[float, float]],
    badge_positions: list[tuple[float, float]],
    badge_size: tuple[float, float],
) -> bool:
    """Perform one overlap-repulsion pass over node labels and group badges."""
    moved = False
    badge_w, badge_h = badge_size
    for i, id_a in enumerate(node_ids):
        ax, ay = label_pos[id_a]
        wa, ha = box_sizes[id_a]
        for bx, by in badge_positions:
            overlap_x = 0.5 * (wa + badge_w) - abs(ax - bx)
            overlap_y = 0.5 * (ha + badge_h) - abs(ay - by)
            if overlap_x > 0.0 and overlap_y > 0.0:
                moved = True
                label_pos[id_a][1] += (1.0 if ay >= by else -1.0) * overlap_y * 0.65
                label_pos[id_a][0] += (1.0 if ax >= bx else -1.0) * overlap_x * 0.35
                ax, ay = label_pos[id_a]
        for id_b in node_ids[i + 1 :]:
            bx, by = label_pos[id_b]
            wb, hb = box_sizes[id_b]
            overlap_x = 0.5 * (wa + wb) - abs(ax - bx)
            overlap_y = 0.5 * (ha + hb) - abs(ay - by)
            if overlap_x > 0.0 and overlap_y > 0.0:
                moved = True
                dy_push = (1.0 if ay >= by else -1.0) * 0.52 * overlap_y
                dx_push = (1.0 if ax >= bx else -1.0) * 0.16 * overlap_x
                label_pos[id_a][1] += dy_push
                label_pos[id_b][1] -= dy_push
                label_pos[id_a][0] += dx_push
                label_pos[id_b][0] -= dx_push
                ax, ay = label_pos[id_a]
    return moved


def _compute_label_positions(
    data: GraphNetworkPlotData,
    x_span: float,
    y_span: float,
    badge_positions: list[tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Compute collision-reduced label anchor coordinates for graph nodes."""
    group_centers = {group.group_id: group.center for group in data.groups}
    base_y_offset = max(y_span * 0.044, 0.16)
    label_pos: dict[str, list[float]] = {}
    box_sizes: dict[str, tuple[float, float]] = {}

    for node in data.nodes:
        nx_coord, ny_coord = data.positions[node.node_id]
        display_len = len(_truncate_label(node.label, 24))
        est_w = max(x_span * 0.072, display_len * x_span * 0.0092)
        est_h = max(y_span * 0.052, 0.28)
        box_sizes[node.node_id] = (est_w, est_h)

        center = group_centers.get(node.group)
        if center is not None and not node.is_representative:
            vx = nx_coord - center[0]
            vy = ny_coord - center[1]
            vlen = math.hypot(vx, vy)
            if vlen > 1e-4:
                label_pos[node.node_id] = [
                    nx_coord + (vx / vlen) * base_y_offset * 1.25,
                    ny_coord + (vy / vlen) * base_y_offset * 1.35,
                ]
                continue

        label_pos[node.node_id] = [nx_coord, ny_coord + base_y_offset * 1.25]

    badge_size = (max(x_span * 0.06, 0.44), max(y_span * 0.052, 0.34))
    node_ids = [node.node_id for node in data.nodes]
    for _ in range(22):
        if not _repel_labels_once(
            node_ids,
            label_pos,
            box_sizes,
            badge_positions,
            badge_size,
        ):
            break

    return {node_id: (coords[0], coords[1]) for node_id, coords in label_pos.items()}


def _node_marker_size(node: GraphNodeView, scale: float) -> float:
    """Compute scatter marker area for `node` according to its role."""
    norm = min(max(node.score / scale, 0.0), 1.0)
    if node.kind == "topic":
        return 460.0 + 720.0 * norm
    if node.kind == "topic_member":
        return 155.0 + 160.0 * norm
    return 230.0 + 780.0 * norm


def _draw_graph_nodes(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    node_colors: dict[str, str | tuple[float, float, float, float]],
    font_family: str,
    label_anchors: dict[str, tuple[float, float]],
    y_span: float,
) -> None:
    """Render role-sized nodes, representative rings, and RTL pill labels."""
    max_score = max((node.score for node in data.nodes), default=1.0)
    scale = max_score if max_score > 0.0 else 1.0

    xs = [data.positions[node.node_id][0] for node in data.nodes]
    ys = [data.positions[node.node_id][1] for node in data.nodes]
    sizes = [_node_marker_size(node, scale) for node in data.nodes]
    colors = [node_colors[node.node_id] for node in data.nodes]

    axes.scatter(
        xs,
        ys,
        s=sizes,
        c=colors,
        edgecolors=palette.figure_bg,
        linewidths=2.0,
        alpha=0.96,
        zorder=3.2,
    )

    rep_xs: list[float] = []
    rep_ys: list[float] = []
    rep_sizes: list[float] = []
    for node, size in zip(data.nodes, sizes):
        if node.is_representative:
            x_coord, y_coord = data.positions[node.node_id]
            rep_xs.append(x_coord)
            rep_ys.append(y_coord)
            rep_sizes.append(size * 1.48 + 90.0)

    if rep_xs:
        axes.scatter(
            rep_xs,
            rep_ys,
            s=rep_sizes,
            facecolors="none",
            edgecolors=palette.highlight_ring,
            linewidths=2.2,
            alpha=0.95,
            zorder=3.6,
        )

    leader_threshold = max(y_span * 0.088, 0.45)

    for node in data.nodes:
        nx_coord, ny_coord = data.positions[node.node_id]
        lx_coord, ly_coord = label_anchors[node.node_id]
        if math.hypot(lx_coord - nx_coord, ly_coord - ny_coord) > leader_threshold:
            axes.plot(
                [nx_coord, lx_coord],
                [ny_coord, ly_coord],
                color=palette.border,
                linewidth=0.75,
                alpha=0.75,
                zorder=2.8,
            )

        text = shape_persian_text(_truncate_label(node.label, 24))
        is_member = node.kind == "topic_member"
        border_color = (
            node_colors[node.node_id] if node.is_representative else palette.border
        )
        axes.text(
            lx_coord,
            ly_coord,
            text,
            fontfamily=font_family,
            fontsize=8.2 if is_member else (9.4 if node.is_representative else 8.7),
            fontweight="bold" if node.is_representative else "medium",
            color=palette.text,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": palette.figure_bg,
                "edgecolor": border_color,
                "alpha": 0.92,
                "linewidth": 1.15 if node.is_representative else 0.7,
            },
            zorder=4.8 if node.is_representative else 4.4,
        )


def _draw_panel_legend(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str,
    y_top: float,
) -> None:
    """Draw a compact visual-encoding legend at the bottom of the panel."""
    axes.plot(
        [0.05, 0.95],
        [y_top, y_top],
        color=palette.grid,
        linewidth=1.0,
    )
    axes.text(
        0.05,
        y_top - 0.025,
        "VISUAL ENCODING",
        fontfamily=font_family,
        fontsize=7.8,
        fontweight="bold",
        color=palette.muted,
        va="top",
        ha="left",
    )

    if data.mode == "topic_graph":
        entries = (
            ("Node size", "Topic PageRank weight"),
            ("Gold ring", "Selected topic representative"),
            ("Dashed spoke", "Candidate clustered in topic"),
            ("Solid chord", "Inter-topic semantic proximity"),
        )
    elif data.mode == "multipartite":
        entries = (
            ("Node size", "Candidate PageRank weight"),
            ("Gold ring", "First-occurring alpha-boosted lead"),
            ("Dashed zone", "Topic partition (no inner edges)"),
            ("Colored arrow", "Top boosted incoming edge"),
        )
    elif data.mode == "position_biased":
        entries = (
            ("Node size", "Personalized PageRank score"),
            ("Node color", "Early-document bias p(w)"),
            ("Gold ring", "Word inside top-5 keyphrases"),
            ("Line width", "Co-occurrence edge weight"),
        )
    else:
        entries = (
            ("Node size", "Word PageRank importance"),
            ("Gold ring", "Word inside top-5 keyphrases"),
            ("Dotted zone", "Co-occurrence community"),
            ("Line width", "Co-occurrence edge weight"),
        )

    cursor = y_top - 0.062
    for key_text, desc_text in entries:
        axes.text(
            0.05,
            cursor,
            f"• {key_text}:",
            fontfamily=font_family,
            fontsize=7.8,
            fontweight="semibold",
            color=palette.text,
            va="top",
            ha="left",
        )
        axes.text(
            0.38,
            cursor,
            desc_text,
            fontfamily=font_family,
            fontsize=7.8,
            color=palette.muted,
            va="top",
            ha="left",
        )
        cursor -= 0.036


def _draw_topic_inspector_panel(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str,
) -> None:
    """Render TopicRank or MultipartiteRank topic cards in the right panel."""
    total_topics = data.total_topics if data.total_topics > 0 else len(data.groups)
    axes.text(
        0.05,
        0.96,
        f"TOPICS SHOWN ({len(data.groups)} OF {total_topics})",
        fontfamily=font_family,
        fontsize=8.5,
        fontweight="bold",
        color=palette.muted,
        va="top",
        ha="left",
    )

    shown_groups = data.groups[:9]
    available_height = 0.68
    row_step = min(0.088, available_height / max(len(shown_groups), 1))
    cursor = 0.905

    for group in shown_groups:
        color = palette.clusters[group.group_id % len(palette.clusters)]
        axes.text(
            0.085,
            cursor,
            group.badge,
            fontfamily=font_family,
            fontsize=7.8,
            fontweight="bold",
            color="#ffffff",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": color,
                "edgecolor": "none",
            },
        )
        title_text = shape_persian_text(_truncate_label(group.title, 22))
        axes.text(
            0.16,
            cursor,
            title_text,
            fontfamily=font_family,
            fontsize=9.2,
            fontweight="semibold",
            color=palette.text,
            ha="left",
            va="center",
        )
        axes.text(
            0.95,
            cursor,
            f"{group.score:.3f}",
            fontfamily=font_family,
            fontsize=8.2,
            color=palette.muted,
            ha="right",
            va="center",
        )

        if group.total_members > 1:
            others = group.member_labels[1:]
            detail = shape_persian_text(
                "، ".join(_truncate_label(m, 22) for m in others[:2])
            )
            extra = (
                f"{group.total_members} phrases"
                if len(others) <= 2
                else f"{group.total_members} phrases (+{len(others) - 2})"
            )
            axes.text(
                0.16,
                cursor - row_step * 0.42,
                detail,
                fontfamily=font_family,
                fontsize=7.6,
                color=palette.muted,
                ha="left",
                va="center",
            )
            axes.text(
                0.95,
                cursor - row_step * 0.42,
                extra,
                fontfamily=font_family,
                fontsize=7.1,
                color=palette.muted,
                ha="right",
                va="center",
            )
        else:
            axes.text(
                0.16,
                cursor - row_step * 0.40,
                "Singleton topic (1 candidate)",
                fontfamily=font_family,
                fontsize=7.3,
                color=palette.muted,
                ha="left",
                va="center",
            )
        cursor -= row_step

    _draw_panel_legend(axes, data, palette, font_family, y_top=0.225)


def _draw_word_inspector_panel(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str,
    pos_cmap_info: tuple[LinearSegmentedColormap, float, float] | None,
) -> None:
    """Render community/position summary and top keyphrases in right panel."""
    cursor = 0.96
    if pos_cmap_info is not None:
        cmap, min_w, max_w = pos_cmap_info
        axes.text(
            0.05,
            cursor,
            "EARLY-POSITION BIAS p(w)",
            fontfamily=font_family,
            fontsize=8.4,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
        )
        gradient = np.linspace(0.0, 1.0, 128).reshape(1, -1)
        axes.imshow(
            gradient,
            cmap=cmap,
            aspect="auto",
            extent=(0.05, 0.95, 0.895, 0.922),
            zorder=2,
        )
        axes.text(
            0.05,
            0.885,
            f"Late ({min_w:.3f})",
            fontfamily=font_family,
            fontsize=7.6,
            color=palette.muted,
            va="top",
            ha="left",
        )
        axes.text(
            0.95,
            0.885,
            f"Early ({max_w:.3f})",
            fontfamily=font_family,
            fontsize=7.6,
            color=palette.muted,
            va="top",
            ha="right",
        )
        axes.text(
            0.05,
            0.835,
            "TOP PERSONALIZED HUB WORDS",
            fontfamily=font_family,
            fontsize=8.3,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
        )
        cursor = 0.785
        for node in data.nodes[:6]:
            pw = node.position_weight if node.position_weight is not None else 0.0
            norm = (pw - min_w) / (max_w - min_w) if max_w > min_w else 0.75
            dot_color = cmap(float(norm))
            axes.scatter([0.075], [cursor], s=55, color=[dot_color], zorder=3)
            axes.text(
                0.13,
                cursor,
                shape_persian_text(_truncate_label(node.label, 20)),
                fontfamily=font_family,
                fontsize=9.0,
                fontweight="semibold",
                color=palette.text,
                va="center",
                ha="left",
            )
            axes.text(
                0.95,
                cursor,
                f"PR {node.score:.3f} · p {pw:.3f}",
                fontfamily=font_family,
                fontsize=7.6,
                color=palette.muted,
                va="center",
                ha="right",
            )
            cursor -= 0.048
    elif data.groups:
        axes.text(
            0.05,
            cursor,
            f"CO-OCCURRENCE COMMUNITIES ({len(data.groups)})",
            fontfamily=font_family,
            fontsize=8.4,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
        )
        cursor = 0.905
        for group in data.groups[:5]:
            color = palette.clusters[group.group_id % len(palette.clusters)]
            axes.text(
                0.085,
                cursor,
                group.badge,
                fontfamily=font_family,
                fontsize=7.8,
                fontweight="bold",
                color="#ffffff",
                ha="center",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": color,
                    "edgecolor": "none",
                },
            )
            shown = group.member_labels[:3]
            summary = shape_persian_text("، ".join(shown))
            axes.text(
                0.16,
                cursor,
                summary,
                fontfamily=font_family,
                fontsize=8.3,
                color=palette.text,
                va="center",
                ha="left",
            )
            axes.text(
                0.95,
                cursor,
                f"{group.total_members}w",
                fontfamily=font_family,
                fontsize=7.6,
                color=palette.muted,
                va="center",
                ha="right",
            )
            cursor -= 0.068

    if data.top_keyphrases:
        kp_header_y = min(cursor - 0.025, 0.505)
        axes.plot(
            [0.05, 0.95],
            [kp_header_y + 0.02, kp_header_y + 0.02],
            color=palette.grid,
            linewidth=1.0,
        )
        axes.text(
            0.05,
            kp_header_y,
            "TOP EXTRACTED KEYPHRASES",
            fontfamily=font_family,
            fontsize=8.3,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
        )
        kp_cursor = kp_header_y - 0.044
        for rank, (phrase, weight) in enumerate(data.top_keyphrases[:5], start=1):
            axes.text(
                0.05,
                kp_cursor,
                f"{rank}.",
                fontfamily=font_family,
                fontsize=8.3,
                fontweight="bold",
                color=palette.accent,
                va="center",
                ha="left",
            )
            axes.text(
                0.12,
                kp_cursor,
                shape_persian_text(_truncate_label(phrase, 24)),
                fontfamily=font_family,
                fontsize=8.7,
                color=palette.text,
                va="center",
                ha="left",
            )
            axes.text(
                0.95,
                kp_cursor,
                f"{weight:.3f}",
                fontfamily=font_family,
                fontsize=7.9,
                color=palette.muted,
                va="center",
                ha="right",
            )
            kp_cursor -= 0.044

    _draw_panel_legend(axes, data, palette, font_family, y_top=0.225)


def _format_graph_telemetry(data: GraphNetworkPlotData) -> str:
    """Build the bottom-right telemetry summary line for a network plot."""
    if data.total_graph_nodes <= 0:
        return f"Nodes: {len(data.nodes)}  |  Edges: {len(data.edges)}"

    structural_edges = sum(1 for edge in data.edges if edge.kind != "topic_membership")
    if data.mode == "topic_graph":
        return (
            f"Topics shown: {len(data.groups)}/{data.total_topics}  ·  "
            f"Nodes: {len(data.nodes)}  ·  "
            f"Inter-topic edges: {structural_edges}/{data.total_graph_edges:,}"
        )
    if data.mode == "multipartite":
        return (
            f"Candidates: {len(data.nodes)}/{data.total_graph_nodes}  ·  "
            f"Topics: {len(data.groups)}/{data.total_topics}  ·  "
            f"Directed edges: {structural_edges}/{data.total_graph_edges:,}"
        )
    return (
        f"Words: {len(data.nodes)}/{data.total_graph_nodes}  ·  "
        f"Edges shown: {structural_edges}/{data.total_graph_edges:,}"
    )


def _configure_graph_canvas_limits(
    axes: Axes,
    all_xs: list[float],
    all_ys: list[float],
    figsize: tuple[float, float],
    show_panel: bool,
    has_subtitle: bool,
    palette: ThemePalette,
) -> None:
    """Set aspect-matched axis limits and clean border styling on `axes`."""
    x_min, x_max = min(all_xs), max(all_xs)
    y_min, y_max = min(all_ys), max(all_ys)
    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - y_min, 1.0)
    x_pad = max(x_span * 0.14, 0.55)
    y_pad = max(y_span * 0.14, 0.50)

    plot_w = x_span + 2.0 * x_pad
    plot_h = y_span + 2.0 * y_pad
    canvas_aspect = (
        (figsize[0] * (1.62 / 2.50) if show_panel else figsize[0]) * 0.94
    ) / (figsize[1] * (0.85 if has_subtitle else 0.90))
    if plot_w / plot_h < canvas_aspect:
        x_pad += 0.5 * (plot_h * canvas_aspect - plot_w)
    else:
        y_pad += 0.5 * (plot_w / canvas_aspect - plot_h)

    axes.set_xlim(x_min - x_pad, x_max + x_pad)
    axes.set_ylim(y_min - y_pad, y_max + y_pad)
    axes.set_aspect("equal", adjustable="box")
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_color(palette.border)


def _configure_inspector_panel(
    panel_axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str,
    pos_cmap_info: tuple[LinearSegmentedColormap, float, float] | None,
) -> None:
    """Style and populate the right-hand network inspector panel."""
    panel_axes.set_facecolor(palette.axes_bg)
    panel_axes.set_xlim(0.0, 1.0)
    panel_axes.set_ylim(0.0, 1.0)
    panel_axes.set_xticks([])
    panel_axes.set_yticks([])
    for spine in panel_axes.spines.values():
        spine.set_color(palette.border)
    if data.mode in ("topic_graph", "multipartite"):
        _draw_topic_inspector_panel(panel_axes, data, palette, font_family)
    else:
        _draw_word_inspector_panel(
            panel_axes,
            data,
            palette,
            font_family,
            pos_cmap_info=pos_cmap_info,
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
        show_panel = bool(
            data.groups or data.top_keyphrases or data.mode == "position_biased"
        )
        default_size = (13.8, 8.2) if show_panel else (10.5, 7.2)
        figsize = style.figsize if style.figsize is not None else default_size

        figure = Figure(figsize=figsize, dpi=style.dpi, facecolor=palette.figure_bg)
        FigureCanvasAgg(figure)

        if show_panel:
            grid = figure.add_gridspec(1, 2, width_ratios=[1.62, 0.88], wspace=0.05)
            axes = figure.add_subplot(grid[0, 0])
            panel_axes: Axes | None = figure.add_subplot(grid[0, 1])
        else:
            axes = figure.add_subplot(111)
            panel_axes = None

        axes.set_facecolor(palette.axes_bg)
        node_colors, pos_cmap_info = _resolve_graph_node_colors(data, palette)

        all_xs = [coord[0] for coord in data.positions.values()]
        all_ys = [coord[1] for coord in data.positions.values()]
        for group in data.groups:
            all_xs.extend(
                [group.center[0] - group.radius, group.center[0] + group.radius]
            )
            all_ys.extend(
                [group.center[1] - group.radius, group.center[1] + group.radius]
            )

        x_span = max(max(all_xs) - min(all_xs), 1.0)
        y_span = max(max(all_ys) - min(all_ys), 1.0)

        badge_positions = _draw_group_enclosures(axes, data, palette, font_family)
        label_anchors = _compute_label_positions(
            data,
            x_span=x_span,
            y_span=y_span,
            badge_positions=badge_positions,
        )
        _draw_graph_edges(
            axes,
            data,
            palette,
            node_colors,
            font_family,
            label_anchors=label_anchors,
            min_pill_clearance=max(y_span * 0.075, 0.48),
        )
        _draw_graph_nodes(
            axes,
            data,
            palette,
            node_colors,
            font_family,
            label_anchors=label_anchors,
            y_span=y_span,
        )

        all_xs.extend(coord[0] for coord in badge_positions)
        all_ys.extend(coord[1] for coord in badge_positions)
        all_xs.extend(coord[0] for coord in label_anchors.values())
        all_ys.extend(coord[1] for coord in label_anchors.values())
        _configure_graph_canvas_limits(
            axes=axes,
            all_xs=all_xs,
            all_ys=all_ys,
            figsize=figsize,
            show_panel=show_panel,
            has_subtitle=bool(data.subtitle),
            palette=palette,
        )

        title = shape_persian_text(
            style.title if style.title is not None else data.title
        )
        if data.subtitle:
            figure.suptitle(
                title,
                x=0.032,
                y=0.972,
                ha="left",
                fontfamily=font_family,
                fontsize=13.5,
                fontweight="bold",
                color=palette.text,
            )
            figure.text(
                0.032,
                0.927,
                shape_persian_text(data.subtitle),
                ha="left",
                fontfamily=font_family,
                fontsize=9.2,
                color=palette.muted,
            )
        else:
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
            0.985,
            0.018,
            _format_graph_telemetry(data),
            transform=axes.transAxes,
            fontfamily=font_family,
            fontsize=8.4,
            color=palette.muted,
            ha="right",
            va="bottom",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": palette.figure_bg,
                "edgecolor": palette.grid,
                "alpha": 0.85,
                "linewidth": 0.6,
            },
            zorder=6,
        )

        if panel_axes is not None:
            _configure_inspector_panel(
                panel_axes=panel_axes,
                data=data,
                palette=palette,
                font_family=font_family,
                pos_cmap_info=pos_cmap_info,
            )

        figure.subplots_adjust(
            left=0.03,
            right=0.98,
            top=0.892 if data.subtitle else 0.935,
            bottom=0.04,
            wspace=0.04,
        )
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
