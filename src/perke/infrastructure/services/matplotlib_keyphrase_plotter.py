"""Matplotlib + arabic-reshaper + python-bidi Persian RTL plot renderer."""

import math
import re
import unicodedata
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
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.domain.plotting import (
    GraphEdgeView,
    GraphNetworkPlotData,
    GraphNodeView,
    HighlightToken,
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
    ".SF Arabic",
    "Vazir",
    "Noto Naskh Arabic",
    "Noto Sans Arabic",
    "DejaVu Sans",
)
SCRIPT_ONLY_PERSIAN_FONTS: frozenset[str] = frozenset(
    {
        ".SF Arabic",
        ".SF Arabic Rounded",
        "Geeza Pro",
    }
)
LATIN_PAIR_FONTS: tuple[str, ...] = (
    "Helvetica Neue",
    "Helvetica",
)
MONO_FONT = "DejaVu Sans Mono"
CLOSING_PUNCT = frozenset({"،", ".", "؛", ":", ")", "»", "]", "؟", "!", ","})
OPENING_PUNCT = frozenset({"(", "«", "["})
RTL_BRACKET_MIRROR: dict[str, str] = {
    "(": ")",
    ")": "(",
    "[": "]",
    "]": "[",
    "«": "»",
    "»": "«",
}
MODEL_BADGE_NAMES: dict[str, str] = {
    "text_rank": "TEXTRANK",
    "single_rank": "SINGLERANK",
    "topic_rank": "TOPICRANK",
    "position_rank": "POSITIONRANK",
    "multipartite_rank": "MULTIPARTITERANK",
}


@dataclass(frozen=True)
class ThemePalette:
    """Color tokens for light and dark plot themes."""

    theme: PlotTheme
    figure_bg: str
    axes_bg: str
    card_bg: str
    track_bg: str
    text: str
    muted: str
    grid: str
    border: str
    accent: str
    accent_soft: str
    secondary: str
    edge: str
    highlight_ring: str
    bar_stops: tuple[str, ...]
    clusters: tuple[str, ...]
    heatmap_stops: tuple[str, str, str]
    position_stops: tuple[str, str, str]
    glow_primary: str
    glow_secondary: str


@dataclass(frozen=True)
class _TextSpan:
    """Merged RTL text span for continuous keyphrase highlighting."""

    text: str
    score: float
    phrase: str | None
    attach_prev: bool = False
    attach_next: bool = False


THEME_PALETTES: dict[PlotTheme, ThemePalette] = {
    "light": ThemePalette(
        theme="light",
        figure_bg="#faf8f6",
        axes_bg="#ffffff",
        card_bg="#fdfbfa",
        track_bg="#efeae4",
        text="#181210",
        muted="#57534e",
        grid="#ebe5de",
        border="#dfd7ce",
        accent="#b91c1c",
        accent_soft="#fee2e2",
        secondary="#d97706",
        edge="#9c938b",
        highlight_ring="#f59e0b",
        bar_stops=("#d97706", "#ea580c", "#dc2626", "#b91c1c", "#991b1b"),
        clusters=(
            "#b91c1c",
            "#1d4ed8",
            "#c2410c",
            "#0f766e",
            "#7c3aed",
            "#b45309",
            "#be185d",
            "#0369a1",
            "#4d7c0f",
            "#4338ca",
        ),
        heatmap_stops=("#f5efe9", "#f87171", "#991b1b"),
        position_stops=("#a8a29e", "#dc2626", "#d97706"),
        glow_primary="#dc2626",
        glow_secondary="#d97706",
    ),
    "dark": ThemePalette(
        theme="dark",
        figure_bg="#0c101b",
        axes_bg="#121726",
        card_bg="#171e30",
        track_bg="#0c111d",
        text="#f8fafc",
        muted="#94a3b8",
        grid="#1c2438",
        border="#29344d",
        accent="#f87171",
        accent_soft="#361419",
        secondary="#fbbf24",
        edge="#475569",
        highlight_ring="#fbbf24",
        bar_stops=("#fbbf24", "#fb923c", "#f97316", "#f87171", "#ef4444"),
        clusters=(
            "#f87171",
            "#60a5fa",
            "#fb923c",
            "#2dd4bf",
            "#a78bfa",
            "#fbbf24",
            "#f472b6",
            "#38bdf8",
            "#a3e635",
            "#818cf8",
        ),
        heatmap_stops=("#1c2030", "#991b1b", "#f87171"),
        position_stops=("#475569", "#f87171", "#fbbf24"),
        glow_primary="#dc2626",
        glow_secondary="#d97706",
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


def _resolve_font_stack(preferred: str | None = None) -> list[str]:
    """Build a Matplotlib font fallback chain with Latin and Persian glyphs."""
    primary = resolve_persian_font(preferred)
    if primary not in SCRIPT_ONLY_PERSIAN_FONTS:
        return [primary]
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    latin_fonts = [name for name in LATIN_PAIR_FONTS if name in installed]
    return [*latin_fonts, primary, "DejaVu Sans"]


def _get_palette(theme: PlotTheme) -> ThemePalette:
    """Return the `ThemePalette` for `theme`."""
    return THEME_PALETTES[theme]


def _truncate_label(text: str, max_chars: int = 28) -> str:
    """Shorten overly long phrase labels cleanly with an ellipsis."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _format_edge_weight(weight: float) -> str:
    """Format an edge weight compactly for midpoint pills."""
    if abs(weight - round(weight)) < 1e-3:
        return str(int(round(weight)))
    return f"{weight:.2f}"


def _format_cluster_members(members: tuple[str, ...], max_shown: int = 3) -> str:
    """Format member phrases into a compact RTL-ready summary string."""
    shown = list(members[:max_shown])
    suffix = f" (+{len(members) - max_shown})" if len(members) > max_shown else ""
    joined = "، ".join(shown)
    return shape_persian_text(f"{joined}{suffix}")


def _model_badge_label(model_name: str) -> str:
    """Return an uppercase badge tag for `model_name`."""
    return MODEL_BADGE_NAMES.get(model_name, model_name.upper())


def _badge_contrast_text(palette: ThemePalette) -> str:
    """Return high-contrast text color for vibrant cluster badges."""
    return "#08101e" if palette.theme == "dark" else "#ffffff"


def _compute_bar_colors(
    count: int, palette: ThemePalette
) -> list[tuple[float, float, float, float]]:
    """Build a smooth gradient across `palette.bar_stops`."""
    cmap = LinearSegmentedColormap.from_list("perke_bars", list(palette.bar_stops))
    positions = np.linspace(0.05, 0.98, count) if count > 1 else np.array([0.92])
    colors: list[tuple[float, float, float, float]] = []
    for pos in positions:
        rgba = cmap(float(pos))
        colors.append((float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])))
    return colors


def _draw_rounded_rect(
    axes: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    radius: float,
    facecolor: str | tuple[float, float, float, float],
    edgecolor: str | tuple[float, float, float, float] = "none",
    linewidth: float = 0.0,
    zorder: float = 1.0,
) -> FancyBboxPatch:
    """Add an exact-geometry rounded rectangle patch to `axes`."""
    safe_r = max(min(radius, width * 0.48, height * 0.48), 0.0)
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.0,rounding_size={safe_r:.4f}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    axes.add_patch(patch)
    return patch


def _measure_text_inches(
    canvas: FigureCanvasAgg,
    text: str,
    font_family: str | list[str],
    fontsize: float,
    dpi: int,
    fontweight: str = "normal",
) -> float:
    """Measure exact rendered width of `text` in inches."""
    get_renderer = getattr(canvas, "get_renderer")
    renderer = get_renderer()
    prop = FontProperties(family=font_family, size=fontsize, weight=fontweight)
    width_px, _, _ = renderer.get_text_width_height_descent(text, prop, ismath=False)
    return float(width_px) / float(dpi)


def _create_editorial_canvas(
    figsize: tuple[float, float],
    dpi: int,
    palette: ThemePalette,
    font_family: str | list[str],
    badge_text: str,
    title: str,
    subtitle: str,
    right_pill: str,
    footer_right: str = "",
) -> tuple[Figure, FigureCanvasAgg, Axes, tuple[float, float, float, float]]:
    """Build an ambient-glow editorial figure and return its content box."""
    fig_w, fig_h = figsize
    figure = Figure(figsize=figsize, dpi=dpi, facecolor=palette.figure_bg)
    canvas = FigureCanvasAgg(figure)

    bg = figure.add_axes((0.0, 0.0, 1.0, 1.0), zorder=0)
    bg.set_xlim(0.0, fig_w)
    bg.set_ylim(0.0, fig_h)
    bg.axis("off")

    gx = np.linspace(0.0, 1.0, 144)
    gy = np.linspace(0.0, 1.0, 96)
    mesh_x, mesh_y = np.meshgrid(gx, gy)

    base_rgb = np.array(to_rgba(palette.figure_bg)[:3], dtype=float)
    g1_rgb = np.array(to_rgba(palette.glow_primary)[:3], dtype=float)
    g2_rgb = np.array(to_rgba(palette.glow_secondary)[:3], dtype=float)

    g1_strength = 0.16 if palette.theme == "dark" else 0.06
    g2_strength = 0.14 if palette.theme == "dark" else 0.05
    d1 = np.exp(-(((mesh_x - 0.08) ** 2) / 0.14 + ((mesh_y - 0.92) ** 2) / 0.22))
    d2 = np.exp(-(((mesh_x - 0.94) ** 2) / 0.16 + ((mesh_y - 0.10) ** 2) / 0.22))

    rgb = (
        base_rgb[None, None, :]
        + (g1_rgb - base_rgb)[None, None, :] * (g1_strength * d1[:, :, None])
        + (g2_rgb - base_rgb)[None, None, :] * (g2_strength * d2[:, :, None])
    )
    bg.imshow(
        np.clip(rgb, 0.0, 1.0),
        origin="lower",
        extent=(0.0, fig_w, 0.0, fig_h),
        aspect="auto",
        interpolation="bilinear",
        zorder=0.1,
    )

    grid_step = 0.42
    grid_alpha = 0.42 if palette.theme == "dark" else 0.50
    for x_pos in np.arange(grid_step, fig_w, grid_step):
        bg.plot(
            [x_pos, x_pos],
            [0.0, fig_h],
            color=palette.grid,
            linewidth=0.5,
            alpha=grid_alpha,
            zorder=0.2,
        )
    for y_pos in np.arange(grid_step, fig_h, grid_step):
        bg.plot(
            [0.0, fig_w],
            [y_pos, y_pos],
            color=palette.grid,
            linewidth=0.5,
            alpha=grid_alpha,
            zorder=0.2,
        )

    margin_x = 0.36
    pill_y = fig_h - 0.50
    pill_h = 0.26
    badge_w = (
        _measure_text_inches(canvas, badge_text, MONO_FONT, 7.6, dpi, "bold") + 0.38
    )
    _draw_rounded_rect(
        bg,
        margin_x,
        pill_y,
        badge_w,
        pill_h,
        radius=pill_h / 2.0,
        facecolor=to_rgba(palette.accent, 0.12),
        edgecolor=to_rgba(palette.accent, 0.48),
        linewidth=0.95,
        zorder=1.0,
    )
    bg.scatter(
        [margin_x + 0.13],
        [pill_y + pill_h / 2.0],
        s=22,
        color=palette.accent,
        zorder=1.2,
    )
    bg.text(
        margin_x + 0.22,
        pill_y + pill_h / 2.0,
        badge_text,
        fontfamily=MONO_FONT,
        fontsize=7.6,
        fontweight="bold",
        color=palette.accent,
        va="center",
        ha="left",
        zorder=1.3,
    )

    rp_w = _measure_text_inches(canvas, right_pill, MONO_FONT, 7.6, dpi) + 0.28
    _draw_rounded_rect(
        bg,
        fig_w - margin_x - rp_w,
        pill_y,
        rp_w,
        pill_h,
        radius=pill_h / 2.0,
        facecolor=palette.card_bg,
        edgecolor=palette.border,
        linewidth=0.9,
        zorder=1.0,
    )
    bg.text(
        fig_w - margin_x - rp_w / 2.0,
        pill_y + pill_h / 2.0,
        right_pill,
        fontfamily=MONO_FONT,
        fontsize=7.6,
        color=palette.muted,
        va="center",
        ha="center",
        zorder=1.3,
    )

    bg.text(
        margin_x,
        fig_h - 0.72,
        shape_persian_text(title),
        fontfamily=font_family,
        fontsize=14.0,
        fontweight="bold",
        color=palette.text,
        va="top",
        ha="left",
        zorder=1.2,
    )
    if subtitle:
        bg.text(
            margin_x,
            fig_h - 1.07,
            subtitle,
            fontfamily=font_family,
            fontsize=8.9,
            color=palette.muted,
            va="top",
            ha="left",
            zorder=1.2,
        )

    bg.text(
        margin_x,
        0.18,
        "perke  ·  Persian NLP & RTL Visualization",
        fontfamily=MONO_FONT,
        fontsize=7.4,
        color=palette.muted,
        alpha=0.80,
        va="center",
        ha="left",
        zorder=1.2,
    )
    if footer_right:
        bg.text(
            fig_w - margin_x,
            0.18,
            footer_right,
            fontfamily=MONO_FONT,
            fontsize=7.4,
            color=palette.muted,
            alpha=0.85,
            va="center",
            ha="right",
            zorder=1.2,
        )

    top_offset = 1.38 if subtitle else 1.12
    bottom_offset = 0.36
    content_box = (
        margin_x,
        bottom_offset,
        fig_w - 2.0 * margin_x,
        fig_h - top_offset - bottom_offset,
    )
    return figure, canvas, bg, content_box


def _add_glass_card(
    figure: Figure,
    bg: Axes,
    rect_in: tuple[float, float, float, float],
    palette: ThemePalette,
    inch_coords: bool = True,
    radius: float = 0.16,
) -> Axes:
    """Draw a rounded glass card onto `bg` and return its foreground Axes."""
    fig_w, fig_h = figure.get_size_inches()
    x, y, width, height = rect_in
    _draw_rounded_rect(
        bg,
        x,
        y,
        width,
        height,
        radius=radius,
        facecolor=palette.axes_bg,
        edgecolor=palette.border,
        linewidth=1.15,
        zorder=1.0,
    )
    axes = figure.add_axes(
        (x / fig_w, y / fig_h, width / fig_w, height / fig_h),
        zorder=2,
    )
    axes.set_facecolor("none")
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_xticks([])
    axes.set_yticks([])
    if inch_coords:
        axes.set_xlim(0.0, width)
        axes.set_ylim(0.0, height)
    return axes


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
            facecolor=palette.figure_bg,
            edgecolor="none",
        )
    return figure


def _draw_capsule_progress_bar(
    axes: Axes,
    x: float,
    y_center: float,
    track_w: float,
    bar_h: float,
    ratio: float,
    color: str | tuple[float, float, float, float],
    palette: ThemePalette,
) -> None:
    """Draw a recessed track rail and luminous rounded capsule bar."""
    _draw_rounded_rect(
        axes,
        x,
        y_center - bar_h / 2.0,
        track_w,
        bar_h,
        radius=bar_h / 2.0,
        facecolor=palette.track_bg,
        edgecolor=to_rgba(palette.border, 0.55),
        linewidth=0.65,
        zorder=2.1,
    )
    clamped = min(max(ratio, 0.0), 1.0)
    fill_w = max(track_w * clamped, bar_h)
    glow_h = bar_h + 0.045
    _draw_rounded_rect(
        axes,
        x,
        y_center - glow_h / 2.0,
        fill_w,
        glow_h,
        radius=glow_h / 2.0,
        facecolor=to_rgba(color, 0.22 if palette.theme == "dark" else 0.14),
        zorder=2.2,
    )
    _draw_rounded_rect(
        axes,
        x,
        y_center - bar_h / 2.0,
        fill_w,
        bar_h,
        radius=bar_h / 2.0,
        facecolor=color,
        zorder=2.4,
    )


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
    rim_radius = radius + 0.14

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
    font_family: str | list[str],
) -> list[tuple[float, float]]:
    """Draw translucent topic or community zones with color-coded badges."""
    is_topic_mode = data.mode in ("topic_graph", "multipartite")
    all_node_coords = list(data.positions.values())
    badge_positions: list[tuple[float, float]] = []
    badge_fg = _badge_contrast_text(palette)

    for group in data.groups:
        if not is_topic_mode and len(group.node_ids) < 2:
            continue
        color = palette.clusters[group.group_id % len(palette.clusters)]
        fill_alpha = (
            (0.12 if palette.theme == "dark" else 0.09)
            if is_topic_mode
            else (0.09 if palette.theme == "dark" else 0.065)
        )
        edge_alpha = 0.70 if is_topic_mode else 0.48
        linestyle = "--" if is_topic_mode else ":"

        zone = Circle(
            group.center,
            radius=group.radius,
            facecolor=to_rgba(color, fill_alpha),
            edgecolor=to_rgba(color, edge_alpha),
            linewidth=1.5 if is_topic_mode else 1.2,
            linestyle=linestyle,
            zorder=0.6,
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
            fontfamily=MONO_FONT,
            fontsize=7.8,
            fontweight="bold",
            color=badge_fg,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.26,rounding_size=0.35",
                "facecolor": color,
                "edgecolor": palette.axes_bg,
                "linewidth": 1.2,
                "alpha": 0.96,
            },
            zorder=5.2,
        )
    return badge_positions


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
    """Create a curved Matplotlib arrow or chord patch for a graph edge."""
    arrow_style = "-|>" if directed else "-"
    rad = 0.16 if directed else 0.08
    shrink = 14 if (directed and highlighted) else (12 if directed else 8)
    return FancyArrowPatch(
        posA=src_pos,
        posB=dst_pos,
        arrowstyle=arrow_style,
        mutation_scale=12 if highlighted else 9,
        linewidth=line_width,
        color=stroke_color,
        alpha=alpha,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=shrink,
        shrinkB=shrink,
        zorder=zorder,
    )


def _draw_edge_weight_pills(
    axes: Axes,
    data: GraphNetworkPlotData,
    structural_edges: list[GraphEdgeView],
    palette: ThemePalette,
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
            fontfamily=MONO_FONT,
            fontsize=7.0,
            fontweight="bold",
            color=palette.muted,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.20,rounding_size=0.35",
                "facecolor": palette.card_bg,
                "edgecolor": palette.border,
                "linewidth": 0.7,
                "alpha": 0.94,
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
            alpha=0.72,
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
            line_width = 1.65 + 1.35 * strength
            alpha = 0.85
            stroke_color: str | tuple[float, float, float, float] = (
                node_colors[edge.target]
                if edge.kind == "multipartite"
                else palette.accent
            )
            zorder = 2.2
        else:
            line_width = 0.65 + 0.80 * strength
            alpha = 0.16 + 0.16 * strength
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
    base_y_offset = max(y_span * 0.046, 0.17)
    label_pos: dict[str, list[float]] = {}
    box_sizes: dict[str, tuple[float, float]] = {}

    for node in data.nodes:
        nx_coord, ny_coord = data.positions[node.node_id]
        display_len = len(_truncate_label(node.label, 24))
        est_w = max(x_span * 0.074, display_len * x_span * 0.0094)
        est_h = max(y_span * 0.054, 0.29)
        box_sizes[node.node_id] = (est_w, est_h)

        center = group_centers.get(node.group)
        if center is not None and not node.is_representative:
            vx = nx_coord - center[0]
            vy = ny_coord - center[1]
            vlen = math.hypot(vx, vy)
            if vlen > 1e-4:
                label_pos[node.node_id] = [
                    nx_coord + (vx / vlen) * base_y_offset * 1.28,
                    ny_coord + (vy / vlen) * base_y_offset * 1.38,
                ]
                continue

        label_pos[node.node_id] = [nx_coord, ny_coord + base_y_offset * 1.28]

    badge_size = (max(x_span * 0.062, 0.45), max(y_span * 0.054, 0.35))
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
        return 460.0 + 700.0 * norm
    if node.kind == "topic_member":
        return 145.0 + 150.0 * norm
    return 225.0 + 750.0 * norm


def _draw_graph_nodes(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    node_colors: dict[str, str | tuple[float, float, float, float]],
    font_family: str | list[str],
    label_anchors: dict[str, tuple[float, float]],
    y_span: float,
) -> None:
    """Render luminous nodes, representative rings, and RTL pill labels."""
    max_score = max((node.score for node in data.nodes), default=1.0)
    scale = max_score if max_score > 0.0 else 1.0

    xs = [data.positions[node.node_id][0] for node in data.nodes]
    ys = [data.positions[node.node_id][1] for node in data.nodes]
    sizes = [_node_marker_size(node, scale) for node in data.nodes]
    colors = [node_colors[node.node_id] for node in data.nodes]

    axes.scatter(
        xs,
        ys,
        s=[size * 2.1 for size in sizes],
        c=colors,
        edgecolors="none",
        alpha=0.16 if palette.theme == "dark" else 0.11,
        zorder=2.9,
    )
    axes.scatter(
        xs,
        ys,
        s=sizes,
        c=colors,
        edgecolors=palette.axes_bg,
        linewidths=2.0,
        alpha=0.97,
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
            rep_sizes.append(size * 1.48 + 95.0)

    if rep_xs:
        axes.scatter(
            rep_xs,
            rep_ys,
            s=rep_sizes,
            facecolors="none",
            edgecolors=palette.highlight_ring,
            linewidths=2.2,
            alpha=0.96,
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
                linewidth=0.8,
                alpha=0.8,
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
            fontsize=8.1 if is_member else 9.0,
            fontweight="semibold" if node.is_representative else "normal",
            color=palette.muted if is_member else palette.text,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.28,rounding_size=0.35",
                "facecolor": palette.card_bg,
                "edgecolor": border_color,
                "linewidth": 1.15 if node.is_representative else 0.75,
                "alpha": 0.94,
            },
            zorder=4.4 if node.is_representative else 4.0,
        )


def _draw_panel_legend(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str | list[str],
    panel_w: float,
    card_bottom: float,
    card_height: float,
) -> None:
    """Draw a compact visual-encoding card at the bottom of the panel."""
    pad_x = 0.20
    _draw_rounded_rect(
        axes,
        pad_x,
        card_bottom,
        panel_w - 2.0 * pad_x,
        card_height,
        radius=0.10,
        facecolor=palette.card_bg,
        edgecolor=palette.border,
        linewidth=0.85,
        zorder=1.0,
    )
    axes.text(
        pad_x + 0.16,
        card_bottom + card_height - 0.16,
        "VISUAL ENCODING",
        fontfamily=MONO_FONT,
        fontsize=7.3,
        fontweight="bold",
        color=palette.muted,
        va="top",
        ha="left",
        zorder=2.0,
    )

    if data.mode == "topic_graph":
        entries = (
            (palette.accent, "Node size", "Topic PageRank weight"),
            (palette.highlight_ring, "Gold ring", "Selected topic representative"),
            (palette.secondary, "Dashed spoke", "Candidate clustered in topic"),
            (palette.accent, "Solid chord", "Inter-topic semantic proximity"),
        )
    elif data.mode == "multipartite":
        entries = (
            (palette.accent, "Node size", "Candidate PageRank weight"),
            (palette.highlight_ring, "Gold ring", "First-occurring alpha-boosted lead"),
            (palette.secondary, "Dashed zone", "Topic partition (no inner edges)"),
            (palette.accent, "Colored arrow", "Top boosted incoming edge"),
        )
    elif data.mode == "position_biased":
        entries = (
            (palette.accent, "Node size", "Personalized PageRank score"),
            (palette.highlight_ring, "Node color", "Early-document bias p(w)"),
            (palette.highlight_ring, "Gold ring", "Word inside top-5 keyphrases"),
            (palette.secondary, "Line width", "Co-occurrence edge weight"),
        )
    else:
        entries = (
            (palette.accent, "Node size", "Word PageRank importance"),
            (palette.highlight_ring, "Gold ring", "Word inside top-5 keyphrases"),
            (palette.secondary, "Dotted zone", "Co-occurrence community"),
            (palette.accent, "Line width", "Co-occurrence edge weight"),
        )

    row_start = card_bottom + card_height - 0.44
    row_step = (card_height - 0.56) / 4.0
    for idx, (swatch_color, key_text, desc_text) in enumerate(entries):
        y_pos = row_start - idx * row_step
        axes.scatter(
            [pad_x + 0.22],
            [y_pos],
            s=28,
            color=swatch_color,
            zorder=2.2,
        )
        axes.text(
            pad_x + 0.36,
            y_pos,
            key_text,
            fontfamily=font_family,
            fontsize=7.8,
            fontweight="semibold",
            color=palette.text,
            va="center",
            ha="left",
            zorder=2.2,
        )
        axes.text(
            pad_x + 1.56,
            y_pos,
            desc_text,
            fontfamily=font_family,
            fontsize=7.7,
            color=palette.muted,
            va="center",
            ha="left",
            zorder=2.2,
        )


def _draw_topic_inspector_panel(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str | list[str],
    panel_w: float,
    panel_h: float,
) -> None:
    """Render topic inspector sub-cards in the right-hand network panel."""
    pad_x = 0.20
    total_topics = data.total_topics if data.total_topics > 0 else len(data.groups)
    axes.text(
        pad_x,
        panel_h - 0.22,
        f"TOPICS SHOWN ({len(data.groups)} OF {total_topics})",
        fontfamily=MONO_FONT,
        fontsize=7.6,
        fontweight="bold",
        color=palette.muted,
        va="top",
        ha="left",
        zorder=2.0,
    )

    legend_h = 1.48
    legend_bottom = 0.18
    list_bottom = legend_bottom + legend_h + 0.16
    list_top = panel_h - 0.52
    shown_groups = data.groups[:8]
    count = max(len(shown_groups), 1)
    gap = 0.08
    card_h = min(0.64, (list_top - list_bottom - gap * (count - 1)) / count)
    badge_fg = _badge_contrast_text(palette)

    for idx, group in enumerate(shown_groups):
        card_top = list_top - idx * (card_h + gap)
        card_y = card_top - card_h
        color = palette.clusters[group.group_id % len(palette.clusters)]
        _draw_rounded_rect(
            axes,
            pad_x,
            card_y,
            panel_w - 2.0 * pad_x,
            card_h,
            radius=0.09,
            facecolor=palette.card_bg,
            edgecolor=palette.border,
            linewidth=0.85,
            zorder=1.0,
        )
        _draw_rounded_rect(
            axes,
            pad_x + 0.12,
            card_y + card_h * 0.52 - 0.11,
            0.38,
            0.22,
            radius=0.06,
            facecolor=color,
            zorder=2.0,
        )
        axes.text(
            pad_x + 0.31,
            card_y + card_h * 0.52,
            group.badge,
            fontfamily=MONO_FONT,
            fontsize=7.6,
            fontweight="bold",
            color=badge_fg,
            ha="center",
            va="center",
            zorder=2.2,
        )
        axes.text(
            pad_x + 0.62,
            card_y + card_h * 0.67,
            f"{group.score:.3f}",
            fontfamily=MONO_FONT,
            fontsize=8.2,
            fontweight="bold",
            color=palette.text,
            ha="left",
            va="center",
            zorder=2.2,
        )
        phrase_note = (
            "1 phrase" if group.total_members == 1 else f"{group.total_members} phrases"
        )
        axes.text(
            pad_x + 0.62,
            card_y + card_h * 0.30,
            phrase_note,
            fontfamily=MONO_FONT,
            fontsize=7.0,
            color=palette.muted,
            ha="left",
            va="center",
            zorder=2.2,
        )
        axes.text(
            panel_w - pad_x - 0.14,
            card_y + card_h * 0.68,
            shape_persian_text(_truncate_label(group.title, 28)),
            fontfamily=font_family,
            fontsize=9.2,
            fontweight="semibold",
            color=palette.text,
            ha="right",
            va="center",
            zorder=2.2,
        )
        if group.total_members > 1:
            others = group.member_labels[1:3]
            member_text = shape_persian_text(
                "، ".join(_truncate_label(m, 20) for m in others)
            )
            axes.text(
                panel_w - pad_x - 0.14,
                card_y + card_h * 0.28,
                member_text,
                fontfamily=font_family,
                fontsize=7.5,
                color=palette.muted,
                ha="right",
                va="center",
                zorder=2.2,
            )
        else:
            axes.text(
                panel_w - pad_x - 0.14,
                card_y + card_h * 0.28,
                "Singleton topic",
                fontfamily=font_family,
                fontsize=7.3,
                color=palette.muted,
                ha="right",
                va="center",
                zorder=2.2,
            )

    _draw_panel_legend(
        axes,
        data,
        palette,
        font_family,
        panel_w=panel_w,
        card_bottom=legend_bottom,
        card_height=legend_h,
    )


def _draw_word_inspector_panel(
    axes: Axes,
    data: GraphNetworkPlotData,
    palette: ThemePalette,
    font_family: str | list[str],
    panel_w: float,
    panel_h: float,
    pos_cmap_info: tuple[LinearSegmentedColormap, float, float] | None,
) -> None:
    """Render community/position summary and top keyphrases in right panel."""
    pad_x = 0.20
    cursor = panel_h - 0.22
    badge_fg = _badge_contrast_text(palette)

    if pos_cmap_info is not None:
        cmap, min_w, max_w = pos_cmap_info
        axes.text(
            pad_x,
            cursor,
            "EARLY-POSITION BIAS p(w)",
            fontfamily=MONO_FONT,
            fontsize=7.5,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
            zorder=2.0,
        )
        gradient = np.linspace(0.0, 1.0, 128).reshape(1, -1)
        axes.imshow(
            gradient,
            cmap=cmap,
            aspect="auto",
            extent=(pad_x, panel_w - pad_x, cursor - 0.40, cursor - 0.24),
            zorder=2.0,
        )
        axes.text(
            pad_x,
            cursor - 0.48,
            f"Late ({min_w:.3f})",
            fontfamily=MONO_FONT,
            fontsize=7.1,
            color=palette.muted,
            va="top",
            ha="left",
        )
        axes.text(
            panel_w - pad_x,
            cursor - 0.48,
            f"Early ({max_w:.3f})",
            fontfamily=MONO_FONT,
            fontsize=7.1,
            color=palette.muted,
            va="top",
            ha="right",
        )
        cursor -= 0.78
        axes.text(
            pad_x,
            cursor,
            "TOP PERSONALIZED HUB WORDS",
            fontfamily=MONO_FONT,
            fontsize=7.5,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
        )
        cursor -= 0.24
        for node in data.nodes[:5]:
            pw = node.position_weight if node.position_weight is not None else 0.0
            norm = (pw - min_w) / (max_w - min_w) if max_w > min_w else 0.75
            dot_color = cmap(float(norm))
            _draw_rounded_rect(
                axes,
                pad_x,
                cursor - 0.27,
                panel_w - 2.0 * pad_x,
                0.29,
                radius=0.07,
                facecolor=palette.card_bg,
                edgecolor=palette.border,
                linewidth=0.75,
                zorder=1.0,
            )
            mid_y = cursor - 0.125
            axes.scatter([pad_x + 0.18], [mid_y], s=40, color=[dot_color], zorder=2.2)
            axes.text(
                pad_x + 0.34,
                mid_y,
                f"PR {node.score:.3f} · p {pw:.3f}",
                fontfamily=MONO_FONT,
                fontsize=7.1,
                color=palette.muted,
                va="center",
                ha="left",
                zorder=2.2,
            )
            axes.text(
                panel_w - pad_x - 0.14,
                mid_y,
                shape_persian_text(_truncate_label(node.label, 20)),
                fontfamily=font_family,
                fontsize=8.7,
                fontweight="semibold",
                color=palette.text,
                va="center",
                ha="right",
                zorder=2.2,
            )
            cursor -= 0.34
    elif data.groups:
        axes.text(
            pad_x,
            cursor,
            f"CO-OCCURRENCE COMMUNITIES ({len(data.groups)})",
            fontfamily=MONO_FONT,
            fontsize=7.5,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
        )
        cursor -= 0.28
        for group in data.groups[:5]:
            color = palette.clusters[group.group_id % len(palette.clusters)]
            _draw_rounded_rect(
                axes,
                pad_x,
                cursor - 0.36,
                panel_w - 2.0 * pad_x,
                0.38,
                radius=0.08,
                facecolor=palette.card_bg,
                edgecolor=palette.border,
                linewidth=0.75,
                zorder=1.0,
            )
            mid_y = cursor - 0.17
            _draw_rounded_rect(
                axes,
                pad_x + 0.10,
                mid_y - 0.10,
                0.36,
                0.20,
                radius=0.05,
                facecolor=color,
                zorder=2.0,
            )
            axes.text(
                pad_x + 0.28,
                mid_y,
                group.badge,
                fontfamily=MONO_FONT,
                fontsize=7.4,
                fontweight="bold",
                color=badge_fg,
                ha="center",
                va="center",
                zorder=2.2,
            )
            axes.text(
                pad_x + 0.56,
                mid_y,
                f"{group.total_members}w",
                fontfamily=MONO_FONT,
                fontsize=7.4,
                color=palette.muted,
                va="center",
                ha="left",
                zorder=2.2,
            )
            summary = shape_persian_text("، ".join(group.member_labels[:3]))
            axes.text(
                panel_w - pad_x - 0.14,
                mid_y,
                summary,
                fontfamily=font_family,
                fontsize=8.2,
                color=palette.text,
                va="center",
                ha="right",
                zorder=2.2,
            )
            cursor -= 0.44

    legend_h = 1.40
    legend_bottom = 0.18
    if data.top_keyphrases:
        kp_top = min(cursor - 0.14, legend_bottom + legend_h + 1.94)
        axes.text(
            pad_x,
            kp_top,
            "TOP EXTRACTED KEYPHRASES",
            fontfamily=MONO_FONT,
            fontsize=7.5,
            fontweight="bold",
            color=palette.muted,
            va="top",
            ha="left",
        )
        kp_cursor = kp_top - 0.24
        for rank, (phrase, weight) in enumerate(data.top_keyphrases[:5], start=1):
            _draw_rounded_rect(
                axes,
                pad_x,
                kp_cursor - 0.24,
                panel_w - 2.0 * pad_x,
                0.26,
                radius=0.07,
                facecolor=palette.card_bg,
                edgecolor=palette.border,
                linewidth=0.7,
                zorder=1.0,
            )
            mid_y = kp_cursor - 0.11
            axes.text(
                pad_x + 0.12,
                mid_y,
                f"#{rank}",
                fontfamily=MONO_FONT,
                fontsize=7.5,
                fontweight="bold",
                color=palette.accent,
                va="center",
                ha="left",
                zorder=2.2,
            )
            axes.text(
                pad_x + 0.46,
                mid_y,
                f"{weight:.3f}",
                fontfamily=MONO_FONT,
                fontsize=7.3,
                color=palette.muted,
                va="center",
                ha="left",
                zorder=2.2,
            )
            axes.text(
                panel_w - pad_x - 0.14,
                mid_y,
                shape_persian_text(_truncate_label(phrase, 24)),
                fontfamily=font_family,
                fontsize=8.4,
                color=palette.text,
                va="center",
                ha="right",
                zorder=2.2,
            )
            kp_cursor -= 0.31

    _draw_panel_legend(
        axes,
        data,
        palette,
        font_family,
        panel_w=panel_w,
        card_bottom=legend_bottom,
        card_height=legend_h,
    )


def _format_graph_telemetry(data: GraphNetworkPlotData) -> str:
    """Build the top-right telemetry pill text for a network plot."""
    if data.total_graph_nodes <= 0:
        return f"{len(data.nodes)} Nodes  ·  {len(data.edges)} Edges"

    structural_edges = sum(1 for edge in data.edges if edge.kind != "topic_membership")
    if data.mode == "topic_graph":
        return (
            f"{len(data.groups)}/{data.total_topics} Topics  ·  "
            f"{len(data.nodes)} Nodes  ·  "
            f"{structural_edges}/{data.total_graph_edges:,} Edges"
        )
    if data.mode == "multipartite":
        return (
            f"{len(data.nodes)}/{data.total_graph_nodes} Candidates  ·  "
            f"{len(data.groups)}/{data.total_topics} Topics  ·  "
            f"{structural_edges}/{data.total_graph_edges:,} Edges"
        )
    return (
        f"{len(data.nodes)}/{data.total_graph_nodes} Words  ·  "
        f"{structural_edges}/{data.total_graph_edges:,} Edges"
    )


def _configure_graph_canvas_limits(
    axes: Axes,
    all_xs: list[float],
    all_ys: list[float],
    card_w: float,
    card_h: float,
) -> None:
    """Set aspect-matched axis limits so circles remain geometric."""
    x_min, x_max = min(all_xs), max(all_xs)
    y_min, y_max = min(all_ys), max(all_ys)
    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - y_min, 1.0)
    x_pad = max(x_span * 0.14, 0.55)
    y_pad = max(y_span * 0.14, 0.50)

    plot_w = x_span + 2.0 * x_pad
    plot_h = y_span + 2.0 * y_pad
    canvas_aspect = card_w / card_h
    if plot_w / plot_h < canvas_aspect:
        x_pad += 0.5 * (plot_h * canvas_aspect - plot_w)
    else:
        y_pad += 0.5 * (plot_w / canvas_aspect - plot_h)

    axes.set_xlim(x_min - x_pad, x_max + x_pad)
    axes.set_ylim(y_min - y_pad, y_max + y_pad)
    axes.set_aspect("equal", adjustable="box")


def _merge_highlight_spans(tokens: tuple[HighlightToken, ...]) -> list[_TextSpan]:
    """Merge adjacent tokens of the same keyphrase into continuous spans."""
    spans: list[_TextSpan] = []
    for token in tokens:
        text = token.text
        is_closing = text in CLOSING_PUNCT
        is_opening = text in OPENING_PUNCT
        if (
            spans
            and token.phrase is not None
            and token.score > 0.0
            and spans[-1].phrase == token.phrase
        ):
            prev = spans[-1]
            spans[-1] = _TextSpan(
                text=f"{prev.text} {text}",
                score=max(prev.score, token.score),
                phrase=prev.phrase,
            )
            continue
        spans.append(
            _TextSpan(
                text=text,
                score=token.score,
                phrase=token.phrase if token.score > 0.0 else None,
                attach_prev=is_closing,
                attach_next=is_opening,
            )
        )
    return spans


def _layout_rtl_highlight_lines(
    spans: list[_TextSpan],
    canvas: FigureCanvasAgg,
    font_family: str | list[str],
    fontsize: float,
    dpi: int,
    max_line_w: float,
) -> list[list[tuple[_TextSpan, float, float]]]:
    """Wrap RTL spans into pixel-measured lines with exact Persian kerning."""
    word_gap = 0.095
    pill_punct_gap = 0.035
    pill_pad = 0.11
    lines: list[list[tuple[_TextSpan, float, float]]] = []
    current_line: list[tuple[_TextSpan, float, float]] = []
    used_w = 0.0
    prev_span: _TextSpan | None = None

    for span in spans:
        weight = "semibold" if span.phrase is not None else "normal"
        display_text = RTL_BRACKET_MIRROR.get(span.text, span.text)
        shaped = shape_persian_text(display_text)
        text_w = _measure_text_inches(
            canvas, shaped, font_family, fontsize, dpi, weight
        )
        box_w = text_w + (2.0 * pill_pad if span.phrase is not None else 0.0)
        touches_pill = span.phrase is not None or (
            prev_span is not None and prev_span.phrase is not None
        )
        attached = span.attach_prev or (prev_span is not None and prev_span.attach_next)
        if not current_line:
            gap = 0.0
        elif attached:
            gap = pill_punct_gap if touches_pill else 0.012
        else:
            gap = word_gap

        if current_line and used_w + gap + box_w > max_line_w:
            carry: list[tuple[_TextSpan, float, float]] = []
            if len(current_line) > 1 and current_line[-1][0].attach_next:
                carried_span, carried_w, _ = current_line.pop()
                carry.append((carried_span, carried_w, 0.0))
            lines.append(current_line)
            current_line = carry
            used_w = sum(item[1] for item in current_line)
            gap = (
                (pill_punct_gap if span.phrase is not None else 0.012)
                if current_line
                else 0.0
            )

        current_line.append((span, box_w, gap))
        used_w += gap + box_w
        prev_span = span

    lines.append(current_line)
    return lines


def _bidi_classes(text: str) -> set[str]:
    """Return the Unicode bidirectional classes of the characters in `text`."""
    return {unicodedata.bidirectional(character) for character in text}


def _has_rtl(text: str) -> bool:
    """Return whether `text` contains a strong RTL character."""
    return bool(_bidi_classes(text) & {"R", "AL"})


def _is_strong_ltr(text: str) -> bool:
    """Return whether `text` has a strong LTR character and no RTL ones."""
    return "L" in _bidi_classes(text) and not _has_rtl(text)


def _reorder_ltr_runs(
    line: list[tuple[_TextSpan, float, float]],
) -> list[tuple[_TextSpan, float, float]]:
    """Reverse LTR runs in a logical RTL line so they read left to right.

    Following UAX #9, a run starts and ends with a strong LTR span and may
    contain neutral spans such as digits or punctuation, but no RTL span.

    Args:
        line: Logical-order `(span, box width, preceding gap)` entries.

    Returns:
        Entries in RTL placement order, with each gap reassigned so the
        spacing still matches the logical neighbours.
    """
    reordered = list(line)
    start = 0
    while start < len(line):
        if not _is_strong_ltr(line[start][0].text):
            start += 1
            continue
        end = start
        probe = start + 1
        while probe < len(line) and not _has_rtl(line[probe][0].text):
            if _is_strong_ltr(line[probe][0].text):
                end = probe
            probe += 1
        run = line[start : end + 1]
        gaps = [run[0][2]] + [gap for _, _, gap in run[:0:-1]]
        reordered[start : end + 1] = [
            (span, width, gap)
            for (span, width, _), gap in zip(run[::-1], gaps, strict=True)
        ]
        start = end + 1
    return reordered


def _draw_highlight_legend_bar(
    axes: Axes,
    canvas: FigureCanvasAgg,
    data: TextHighlightPlotData,
    phrase_colors: dict[str, str],
    palette: ThemePalette,
    font_family: str | list[str],
    dpi: int,
    card_w: float,
    legend_y: float,
) -> None:
    """Draw a sleek compact RTL legend strip of top highlighted phrases."""
    pill_h = 0.30
    cursor_x = card_w - 0.22
    for phrase, weight in data.legend_phrases:
        shaped = shape_persian_text(_truncate_label(phrase, 24))
        score_text = f"{weight:.2f}"
        text_w = _measure_text_inches(canvas, shaped, font_family, 8.6, dpi, "semibold")
        score_w = _measure_text_inches(canvas, score_text, MONO_FONT, 7.6, dpi)
        chip_w = text_w + score_w + 0.44
        if cursor_x - chip_w < 0.22:
            break
        chip_x = cursor_x - chip_w
        color = phrase_colors[phrase]
        _draw_rounded_rect(
            axes,
            chip_x,
            legend_y - pill_h / 2.0,
            chip_w,
            pill_h,
            radius=pill_h / 2.0,
            facecolor=to_rgba(color, 0.16 if palette.theme == "dark" else 0.13),
            edgecolor=to_rgba(color, 0.65),
            linewidth=0.95,
            zorder=2.0,
        )
        axes.scatter(
            [cursor_x - 0.13],
            [legend_y],
            s=26,
            color=color,
            zorder=2.2,
        )
        axes.text(
            cursor_x - 0.23,
            legend_y,
            shaped,
            fontfamily=font_family,
            fontsize=8.6,
            fontweight="semibold",
            color=palette.text,
            ha="right",
            va="center",
            zorder=2.3,
        )
        axes.text(
            chip_x + 0.13,
            legend_y,
            score_text,
            fontfamily=MONO_FONT,
            fontsize=7.6,
            color=palette.muted,
            ha="left",
            va="center",
            zorder=2.3,
        )
        cursor_x = chip_x - 0.12


class MatplotlibKeyphrasePlotter(IKeyphrasePlotter):
    """Render editorial Persian RTL keyphrase plots using Matplotlib."""

    def render_keyphrase_bar(
        self,
        data: KeyphraseBarChartData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = _resolve_font_stack(style.font_family)
        count = len(data.phrases)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (11.2, max(5.2, 0.56 * count + 2.2))
        )
        title = style.title if style.title is not None else data.title
        figure, _, bg, content_box = _create_editorial_canvas(
            figsize=figsize,
            dpi=style.dpi,
            palette=palette,
            font_family=font_family,
            badge_text=f"{_model_badge_label(data.model_name)}  ·  KEYPHRASES",
            title=title,
            subtitle=(
                "Ranked Persian keyphrases by normalized graph weight and document"
                " frequency"
            ),
            right_pill=f"{count} Keyphrases  ·  Persian RTL",
            footer_right=f"Top weight {max(data.weights, default=0.0):.4f}",
        )
        axes = _add_glass_card(figure, bg, content_box, palette)
        card_w, card_h = content_box[2], content_box[3]

        header_y = card_h - 0.24
        col_headers = (
            (0.24, "RANK", "left"),
            (0.84, "SCORE", "left"),
            (1.68, "FREQ", "left"),
            (2.38, "RELATIVE WEIGHT", "left"),
            (card_w - 0.24, "PERSIAN KEYPHRASE", "right"),
        )
        for hx, label, align in col_headers:
            axes.text(
                hx,
                header_y,
                label,
                fontfamily=MONO_FONT,
                fontsize=7.1,
                fontweight="bold",
                color=palette.muted,
                va="center",
                ha=align,
                zorder=2.0,
            )

        rows_top = card_h - 0.44
        rows_bottom = 0.20
        gap = 0.08
        row_h = (rows_top - rows_bottom - gap * max(count - 1, 0)) / max(count, 1)
        bar_colors = list(reversed(_compute_bar_colors(count, palette)))
        max_weight = max(data.weights) if data.weights else 1.0
        scale = max_weight if max_weight > 0.0 else 1.0
        track_x = 2.38
        track_w = max(card_w - 5.45, 2.0)
        bar_h = min(0.12, row_h * 0.28)

        for idx, (phrase, weight, freq, color) in enumerate(
            zip(data.phrases, data.weights, data.frequencies, bar_colors)
        ):
            row_y = rows_top - (idx + 1) * row_h - idx * gap
            mid_y = row_y + row_h / 2.0
            _draw_rounded_rect(
                axes,
                0.18,
                row_y,
                card_w - 0.36,
                row_h,
                radius=min(0.10, row_h * 0.25),
                facecolor=palette.card_bg,
                edgecolor=palette.border,
                linewidth=0.85,
                zorder=1.0,
            )
            pill_h = min(0.26, row_h * 0.62)
            _draw_rounded_rect(
                axes,
                0.28,
                mid_y - pill_h / 2.0,
                0.42,
                pill_h,
                radius=pill_h * 0.35,
                facecolor=to_rgba(color, 0.16),
                edgecolor=to_rgba(color, 0.45),
                linewidth=0.8,
                zorder=2.0,
            )
            axes.text(
                0.49,
                mid_y,
                f"#{idx + 1}",
                fontfamily=MONO_FONT,
                fontsize=7.8,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                zorder=2.3,
            )
            axes.text(
                0.84,
                mid_y,
                f"{weight:.4f}",
                fontfamily=MONO_FONT,
                fontsize=9.1,
                fontweight="bold",
                color=palette.text,
                ha="left",
                va="center",
                zorder=2.3,
            )
            _draw_rounded_rect(
                axes,
                1.66,
                mid_y - pill_h / 2.0,
                0.48,
                pill_h,
                radius=pill_h * 0.35,
                facecolor=palette.track_bg,
                edgecolor=palette.border,
                linewidth=0.7,
                zorder=2.0,
            )
            axes.text(
                1.90,
                mid_y,
                f"×{freq}",
                fontfamily=MONO_FONT,
                fontsize=7.8,
                color=palette.muted,
                ha="center",
                va="center",
                zorder=2.3,
            )
            _draw_capsule_progress_bar(
                axes,
                x=track_x,
                y_center=mid_y,
                track_w=track_w,
                bar_h=bar_h,
                ratio=weight / scale,
                color=color,
                palette=palette,
            )
            axes.text(
                card_w - 0.28,
                mid_y,
                shape_persian_text(_truncate_label(phrase, 32)),
                fontfamily=font_family,
                fontsize=10.6,
                fontweight="semibold",
                color=palette.text,
                ha="right",
                va="center",
                zorder=2.3,
            )

        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_graph_network(
        self,
        data: GraphNetworkPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = _resolve_font_stack(style.font_family)
        show_panel = bool(
            data.groups or data.top_keyphrases or data.mode == "position_biased"
        )
        default_size = (14.4, 8.6) if show_panel else (10.8, 7.6)
        figsize = style.figsize if style.figsize is not None else default_size

        mode_badges = {
            "topic_graph": "TOPIC NETWORK",
            "multipartite": "K-PARTITE NETWORK",
            "position_biased": "POSITION-BIASED GRAPH",
            "word_cooccurrence": "CO-OCCURRENCE GRAPH",
        }
        badge_text = (
            f"{_model_badge_label(data.model_name)}  ·  {mode_badges[data.mode]}"
        )
        title = style.title if style.title is not None else data.title
        figure, _, bg, content_box = _create_editorial_canvas(
            figsize=figsize,
            dpi=style.dpi,
            palette=palette,
            font_family=font_family,
            badge_text=badge_text,
            title=title,
            subtitle=data.subtitle,
            right_pill=_format_graph_telemetry(data),
        )

        cx, cy, cw, ch = content_box
        if show_panel:
            gutter = 0.26
            graph_w = cw * 0.64 - gutter / 2.0
            panel_w = cw - graph_w - gutter
            axes = _add_glass_card(
                figure, bg, (cx, cy, graph_w, ch), palette, inch_coords=False
            )
            panel_axes: Axes | None = _add_glass_card(
                figure,
                bg,
                (cx + graph_w + gutter, cy, panel_w, ch),
                palette,
                inch_coords=True,
            )
        else:
            graph_w = cw
            panel_w = 0.0
            axes = _add_glass_card(
                figure, bg, (cx, cy, graph_w, ch), palette, inch_coords=False
            )
            panel_axes = None

        node_colors, pos_cmap_info = _resolve_graph_node_colors(data, palette)
        badge_positions = _draw_group_enclosures(axes, data, palette, font_family)

        raw_xs = [coord[0] for coord in data.positions.values()]
        raw_ys = [coord[1] for coord in data.positions.values()]
        x_span = max(max(raw_xs) - min(raw_xs), 1.0)
        y_span = max(max(raw_ys) - min(raw_ys), 1.0)
        label_anchors = _compute_label_positions(data, x_span, y_span, badge_positions)

        _draw_graph_edges(
            axes=axes,
            data=data,
            palette=palette,
            node_colors=node_colors,
            label_anchors=label_anchors,
            min_pill_clearance=max(min(x_span, y_span) * 0.075, 0.36),
        )
        _draw_graph_nodes(
            axes=axes,
            data=data,
            palette=palette,
            node_colors=node_colors,
            font_family=font_family,
            label_anchors=label_anchors,
            y_span=y_span,
        )

        all_xs = list(raw_xs) + [coord[0] for coord in label_anchors.values()]
        all_ys = list(raw_ys) + [coord[1] for coord in label_anchors.values()]
        for group in data.groups:
            all_xs.extend(
                [group.center[0] - group.radius, group.center[0] + group.radius]
            )
            all_ys.extend(
                [group.center[1] - group.radius, group.center[1] + group.radius]
            )
        for bx, by in badge_positions:
            all_xs.append(bx)
            all_ys.append(by)

        _configure_graph_canvas_limits(
            axes=axes,
            all_xs=all_xs,
            all_ys=all_ys,
            card_w=graph_w,
            card_h=ch,
        )

        if panel_axes is not None:
            if data.mode in ("topic_graph", "multipartite"):
                _draw_topic_inspector_panel(
                    panel_axes, data, palette, font_family, panel_w, ch
                )
            else:
                _draw_word_inspector_panel(
                    panel_axes,
                    data,
                    palette,
                    font_family,
                    panel_w,
                    ch,
                    pos_cmap_info=pos_cmap_info,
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
        font_family = _resolve_font_stack(style.font_family)
        count = len(data.clusters)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (11.8, max(5.4, 0.72 * count + 2.25))
        )
        title = style.title if style.title is not None else data.title
        total_members = sum(len(cluster.members) for cluster in data.clusters)
        figure, _, bg, content_box = _create_editorial_canvas(
            figsize=figsize,
            dpi=style.dpi,
            palette=palette,
            font_family=font_family,
            badge_text=f"{_model_badge_label(data.model_name)}  ·  TOPIC CLUSTERS",
            title=title,
            subtitle=(
                "Hierarchical agglomerative topic clusters ranked by aggregate"
                " candidate PageRank"
            ),
            right_pill=f"{count} Topics  ·  {total_members} Phrases",
        )
        axes = _add_glass_card(figure, bg, content_box, palette)
        card_w, card_h = content_box[2], content_box[3]

        header_y = card_h - 0.24
        for hx, label, align in (
            (0.24, "TOPIC", "left"),
            (0.84, "WEIGHT", "left"),
            (1.94, "CLUSTER STRENGTH", "left"),
            (card_w - 0.24, "REPRESENTATIVE & CLUSTERED PHRASES", "right"),
        ):
            axes.text(
                hx,
                header_y,
                label,
                fontfamily=MONO_FONT,
                fontsize=7.1,
                fontweight="bold",
                color=palette.muted,
                va="center",
                ha=align,
                zorder=2.0,
            )

        rows_top = card_h - 0.44
        rows_bottom = 0.20
        gap = 0.09
        row_h = (rows_top - rows_bottom - gap * max(count - 1, 0)) / max(count, 1)
        max_score = max((c.score for c in data.clusters), default=1.0)
        scale = max_score if max_score > 0.0 else 1.0
        track_x = 1.94
        track_w = max(card_w - 6.15, 2.0)
        bar_h = min(0.12, row_h * 0.22)
        badge_fg = _badge_contrast_text(palette)

        for idx, cluster in enumerate(data.clusters):
            row_y = rows_top - (idx + 1) * row_h - idx * gap
            mid_y = row_y + row_h / 2.0
            color = palette.clusters[idx % len(palette.clusters)]
            _draw_rounded_rect(
                axes,
                0.18,
                row_y,
                card_w - 0.36,
                row_h,
                radius=min(0.11, row_h * 0.24),
                facecolor=palette.card_bg,
                edgecolor=palette.border,
                linewidth=0.85,
                zorder=1.0,
            )
            badge_h = min(0.28, row_h * 0.50)
            _draw_rounded_rect(
                axes,
                0.28,
                mid_y - badge_h / 2.0,
                0.42,
                badge_h,
                radius=badge_h * 0.32,
                facecolor=color,
                zorder=2.0,
            )
            axes.text(
                0.49,
                mid_y,
                f"T{idx + 1}",
                fontfamily=MONO_FONT,
                fontsize=8.0,
                fontweight="bold",
                color=badge_fg,
                ha="center",
                va="center",
                zorder=2.3,
            )
            axes.text(
                0.84,
                row_y + row_h * 0.65,
                f"{cluster.score:.3f}",
                fontfamily=MONO_FONT,
                fontsize=9.1,
                fontweight="bold",
                color=palette.text,
                ha="left",
                va="center",
                zorder=2.3,
            )
            member_count = len(cluster.members)
            count_label = "1 phrase" if member_count == 1 else f"{member_count} phrases"
            axes.text(
                0.84,
                row_y + row_h * 0.29,
                count_label,
                fontfamily=MONO_FONT,
                fontsize=7.3,
                color=palette.muted,
                ha="left",
                va="center",
                zorder=2.3,
            )
            _draw_capsule_progress_bar(
                axes,
                x=track_x,
                y_center=mid_y,
                track_w=track_w,
                bar_h=bar_h,
                ratio=cluster.score / scale,
                color=color,
                palette=palette,
            )
            axes.text(
                card_w - 0.28,
                row_y + row_h * 0.67,
                shape_persian_text(_truncate_label(cluster.representative, 30)),
                fontfamily=font_family,
                fontsize=10.6,
                fontweight="semibold",
                color=palette.text,
                ha="right",
                va="center",
                zorder=2.3,
            )
            member_preview = (
                shape_persian_text(
                    "، ".join(_truncate_label(m, 24) for m in cluster.members[1:4])
                )
                if member_count > 1
                else "Singleton topic"
            )
            axes.text(
                card_w - 0.28,
                row_y + row_h * 0.28,
                member_preview,
                fontfamily=font_family,
                fontsize=8.1,
                color=palette.muted,
                ha="right",
                va="center",
                zorder=2.3,
            )

        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_position_distribution(
        self,
        data: PositionDistributionPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = _resolve_font_stack(style.font_family)
        count = len(data.entries)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (11.4, max(5.2, 0.56 * count + 2.35))
        )
        title = style.title if style.title is not None else data.title
        figure, _, bg, content_box = _create_editorial_canvas(
            figsize=figsize,
            dpi=style.dpi,
            palette=palette,
            font_family=font_family,
            badge_text=f"{_model_badge_label(data.model_name)}  ·  POSITIONS",
            title=title,
            subtitle=(
                "Occurrence offsets across normalized document length (dot size ="
                " keyphrase weight)"
            ),
            right_pill=f"{count} Phrases  ·  {data.total_tokens} Tokens",
        )
        axes = _add_glass_card(figure, bg, content_box, palette)
        card_w, card_h = content_box[2], content_box[3]

        plot_left = 0.86
        plot_right = card_w - 3.10
        plot_w = max(plot_right - plot_left, 2.0)
        rows_top = card_h - 0.54
        rows_bottom = 0.48
        row_step = (rows_top - rows_bottom) / max(count, 1)

        lead_w = plot_w * 0.25
        _draw_rounded_rect(
            axes,
            plot_left,
            rows_bottom - 0.08,
            lead_w,
            rows_top - rows_bottom + 0.16,
            radius=0.08,
            facecolor=to_rgba(
                palette.accent, 0.10 if palette.theme == "dark" else 0.14
            ),
            edgecolor=to_rgba(palette.accent, 0.30),
            linewidth=0.75,
            zorder=0.8,
        )
        axes.text(
            plot_left + lead_w / 2.0,
            card_h - 0.24,
            "LEAD ZONE (0–25%)",
            fontfamily=MONO_FONT,
            fontsize=7.0,
            fontweight="bold",
            color=palette.accent,
            ha="center",
            va="center",
            zorder=2.0,
        )
        axes.text(
            card_w - 0.26,
            card_h - 0.24,
            "PERSIAN KEYPHRASE",
            fontfamily=MONO_FONT,
            fontsize=7.1,
            fontweight="bold",
            color=palette.muted,
            ha="right",
            va="center",
            zorder=2.0,
        )

        for frac, tick_label in (
            (0.0, "0%"),
            (0.25, "25%"),
            (0.5, "50%"),
            (0.75, "75%"),
            (1.0, "100%"),
        ):
            tx = plot_left + frac * plot_w
            axes.plot(
                [tx, tx],
                [rows_bottom - 0.08, rows_top + 0.08],
                color=palette.grid,
                linestyle="--",
                linewidth=0.85,
                alpha=0.85,
                zorder=0.9,
            )
            axes.text(
                tx,
                0.20,
                tick_label,
                fontfamily=MONO_FONT,
                fontsize=7.8,
                color=palette.muted,
                ha="center",
                va="center",
                zorder=2.0,
            )

        max_weight = max((entry.weight for entry in data.entries), default=1.0)
        scale = max_weight if max_weight > 0.0 else 1.0

        for idx, entry in enumerate(data.entries):
            y_pos = rows_top - (idx + 0.5) * row_step
            color = palette.clusters[idx % len(palette.clusters)]
            axes.plot(
                [plot_left, plot_right],
                [y_pos, y_pos],
                color=palette.border,
                linewidth=1.1,
                alpha=0.75,
                zorder=1.2,
            )
            xs = [plot_left + offset * plot_w for offset in entry.offsets]
            marker_size = 58.0 + 130.0 * (entry.weight / scale)
            axes.scatter(
                xs,
                [y_pos] * len(xs),
                s=marker_size * 2.1,
                color=color,
                alpha=0.18,
                edgecolors="none",
                zorder=2.0,
            )
            axes.scatter(
                xs,
                [y_pos] * len(xs),
                s=marker_size,
                color=color,
                edgecolors=palette.axes_bg,
                linewidths=1.4,
                zorder=2.4,
            )
            _draw_rounded_rect(
                axes,
                0.22,
                y_pos - 0.12,
                0.48,
                0.24,
                radius=0.08,
                facecolor=palette.card_bg,
                edgecolor=palette.border,
                linewidth=0.75,
                zorder=1.8,
            )
            axes.text(
                0.46,
                y_pos,
                f"×{len(entry.offsets)}",
                fontfamily=MONO_FONT,
                fontsize=7.8,
                color=palette.muted,
                ha="center",
                va="center",
                zorder=2.2,
            )
            axes.text(
                card_w - 0.26,
                y_pos,
                shape_persian_text(_truncate_label(entry.phrase, 30)),
                fontfamily=font_family,
                fontsize=10.2,
                fontweight="semibold",
                color=palette.text,
                ha="right",
                va="center",
                zorder=2.2,
            )

        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_model_comparison(
        self,
        data: ModelComparisonPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = _resolve_font_stack(style.font_family)
        row_count = len(data.phrases)
        col_count = len(data.model_names)
        figsize = (
            style.figsize
            if style.figsize is not None
            else (
                max(11.0, 1.52 * col_count + 4.3),
                max(5.6, 0.56 * row_count + 2.45),
            )
        )
        title = style.title if style.title is not None else data.title
        figure, _, bg, content_box = _create_editorial_canvas(
            figsize=figsize,
            dpi=style.dpi,
            palette=palette,
            font_family=font_family,
            badge_text="MULTI-MODEL BENCHMARK  ·  COMPARISON",
            title=title,
            subtitle=(
                "Per-model normalized keyphrase scores and ranks (gold border = #1 top"
                " phrase per model)"
            ),
            right_pill=f"{col_count} Models  ·  {row_count} Keyphrases",
            footer_right="Gold border = #1 model winner  ·  Normalized 0.00–1.00",
        )
        axes = _add_glass_card(figure, bg, content_box, palette)
        card_w, card_h = content_box[2], content_box[3]

        label_col_w = min(max(card_w * 0.34, 3.0), 4.0)
        grid_left = label_col_w + 0.24
        grid_right = card_w - 0.24
        grid_top = card_h - 0.62
        grid_bottom = 0.50
        col_gap = 0.09
        row_gap = 0.08
        col_w = (grid_right - grid_left - col_gap * max(col_count - 1, 0)) / max(
            col_count, 1
        )
        row_h = (grid_top - grid_bottom - row_gap * max(row_count - 1, 0)) / max(
            row_count, 1
        )

        axes.text(
            label_col_w + 0.08,
            card_h - 0.30,
            "PERSIAN KEYPHRASE",
            fontfamily=MONO_FONT,
            fontsize=7.2,
            fontweight="bold",
            color=palette.muted,
            ha="right",
            va="center",
            zorder=2.0,
        )
        for col_idx, model_name in enumerate(data.model_names):
            col_x = grid_left + col_idx * (col_w + col_gap)
            _draw_rounded_rect(
                axes,
                col_x,
                card_h - 0.46,
                col_w,
                0.30,
                radius=0.08,
                facecolor=palette.card_bg,
                edgecolor=palette.border,
                linewidth=0.85,
                zorder=1.2,
            )
            axes.text(
                col_x + col_w / 2.0,
                card_h - 0.31,
                model_name,
                fontfamily=font_family,
                fontsize=8.6,
                fontweight="semibold",
                color=palette.text,
                ha="center",
                va="center",
                zorder=2.2,
            )

        cmap = LinearSegmentedColormap.from_list(
            "perke_heatmap", list(palette.heatmap_stops)
        )
        for row_idx, phrase in enumerate(data.phrases):
            tile_y = grid_top - (row_idx + 1) * row_h - row_idx * row_gap
            mid_y = tile_y + row_h / 2.0
            axes.text(
                label_col_w + 0.08,
                mid_y,
                shape_persian_text(_truncate_label(phrase, 44)),
                fontfamily=font_family,
                fontsize=9.5,
                fontweight="semibold",
                color=palette.text,
                ha="right",
                va="center",
                zorder=2.2,
            )
            for col_idx in range(col_count):
                tile_x = grid_left + col_idx * (col_w + col_gap)
                score = data.scores[row_idx][col_idx]
                rank = data.ranks[row_idx][col_idx]
                if rank > 0:
                    fill_rgba = cmap(float(score))
                    is_winner = rank == 1
                    border_col = (
                        palette.highlight_ring
                        if is_winner
                        else to_rgba(palette.accent, 0.45)
                    )
                    _draw_rounded_rect(
                        axes,
                        tile_x,
                        tile_y,
                        col_w,
                        row_h,
                        radius=min(0.09, row_h * 0.25),
                        facecolor=fill_rgba,
                        edgecolor=border_col,
                        linewidth=1.65 if is_winner else 0.75,
                        zorder=1.5,
                    )
                    if palette.theme == "light":
                        fg = "#ffffff" if score >= 0.56 else palette.text
                    else:
                        fg = "#08101e" if score >= 0.62 else palette.text
                    axes.text(
                        tile_x + col_w / 2.0,
                        tile_y + row_h * 0.66,
                        f"#{rank}",
                        fontfamily=MONO_FONT,
                        fontsize=8.8,
                        fontweight="bold",
                        color=fg,
                        ha="center",
                        va="center",
                        zorder=2.3,
                    )
                    axes.text(
                        tile_x + col_w / 2.0,
                        tile_y + row_h * 0.28,
                        f"{score:.2f}",
                        fontfamily=MONO_FONT,
                        fontsize=7.6,
                        color=fg,
                        alpha=0.90,
                        ha="center",
                        va="center",
                        zorder=2.3,
                    )
                else:
                    _draw_rounded_rect(
                        axes,
                        tile_x,
                        tile_y,
                        col_w,
                        row_h,
                        radius=min(0.09, row_h * 0.25),
                        facecolor=palette.card_bg,
                        edgecolor=to_rgba(palette.border, 0.55),
                        linewidth=0.65,
                        zorder=1.2,
                    )
                    axes.text(
                        tile_x + col_w / 2.0,
                        mid_y,
                        "—",
                        fontfamily=MONO_FONT,
                        fontsize=8.6,
                        color=palette.muted,
                        alpha=0.55,
                        ha="center",
                        va="center",
                        zorder=2.0,
                    )

        scale_w = min(2.8, (grid_right - grid_left) * 0.45)
        scale_x = grid_right - scale_w - 0.34
        gradient = np.linspace(0.0, 1.0, 128).reshape(1, -1)
        axes.imshow(
            gradient,
            cmap=cmap,
            aspect="auto",
            extent=(scale_x, scale_x + scale_w, 0.16, 0.27),
            zorder=2.0,
        )
        axes.text(
            scale_x - 0.08,
            0.215,
            "0.0",
            fontfamily=MONO_FONT,
            fontsize=7.4,
            color=palette.muted,
            ha="right",
            va="center",
            zorder=2.2,
        )
        axes.text(
            scale_x + scale_w + 0.08,
            0.215,
            "1.0",
            fontfamily=MONO_FONT,
            fontsize=7.4,
            color=palette.muted,
            ha="left",
            va="center",
            zorder=2.2,
        )
        axes.text(
            scale_x - 0.54,
            0.215,
            "NORMALIZED SCORE",
            fontfamily=MONO_FONT,
            fontsize=7.0,
            fontweight="bold",
            color=palette.muted,
            ha="right",
            va="center",
            zorder=2.2,
        )

        return _finalize_figure(figure, output_path, style.dpi, palette)

    def render_text_highlights(
        self,
        data: TextHighlightPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> Figure:
        """Implementation of abstract method."""
        palette = _get_palette(style.theme)
        font_family = _resolve_font_stack(style.font_family)
        spans = _merge_highlight_spans(data.tokens)
        body_fontsize = 11.2
        line_step = 0.43

        fig_w = style.figsize[0] if style.figsize is not None else 11.4
        probe_fig = Figure(figsize=(fig_w, 6.0), dpi=style.dpi)
        probe_canvas = FigureCanvasAgg(probe_fig)
        inner_text_w = fig_w - 0.72 - 0.64
        lines = _layout_rtl_highlight_lines(
            spans=spans,
            canvas=probe_canvas,
            font_family=font_family,
            fontsize=body_fontsize,
            dpi=style.dpi,
            max_line_w=inner_text_w,
        )

        auto_h = max(4.6, 2.55 + len(lines) * line_step)
        figsize = style.figsize if style.figsize is not None else (fig_w, auto_h)
        title = style.title if style.title is not None else data.title
        figure, canvas, bg, content_box = _create_editorial_canvas(
            figsize=figsize,
            dpi=style.dpi,
            palette=palette,
            font_family=font_family,
            badge_text=f"{_model_badge_label(data.model_name)}  ·  RTL HIGHLIGHTS",
            title=title,
            subtitle=(
                "Extracted keyphrases highlighted continuously inside the original"
                " Persian passage"
            ),
            right_pill=(
                f"{len(data.legend_phrases)} Highlighted  ·  {len(data.tokens)} Tokens"
            ),
        )
        axes = _add_glass_card(figure, bg, content_box, palette)
        card_w, card_h = content_box[2], content_box[3]

        phrase_colors = {
            phrase: palette.clusters[idx % len(palette.clusters)]
            for idx, (phrase, _) in enumerate(data.legend_phrases)
        }

        legend_y = card_h - 0.34
        _draw_highlight_legend_bar(
            axes=axes,
            canvas=canvas,
            data=data,
            phrase_colors=phrase_colors,
            palette=palette,
            font_family=font_family,
            dpi=style.dpi,
            card_w=card_w,
            legend_y=legend_y,
        )
        divider_y = card_h - 0.64
        axes.plot(
            [0.24, card_w - 0.24],
            [divider_y, divider_y],
            color=palette.border,
            linewidth=0.9,
            zorder=1.4,
        )

        cursor_y = divider_y - 0.34
        pill_h = 0.31
        for line in lines:
            if cursor_y < 0.24:
                break
            cursor_x = card_w - 0.32
            for span, box_w, gap in _reorder_ltr_runs(line):
                cursor_x -= gap
                span_left = cursor_x - box_w
                if span.phrase is not None:
                    color = phrase_colors.get(span.phrase, palette.accent)
                    fill_alpha = (
                        0.18 + 0.16 * span.score
                        if palette.theme == "dark"
                        else 0.14 + 0.16 * span.score
                    )
                    _draw_rounded_rect(
                        axes,
                        span_left,
                        cursor_y - pill_h / 2.0,
                        box_w,
                        pill_h,
                        radius=0.09,
                        facecolor=to_rgba(color, fill_alpha),
                        edgecolor=to_rgba(color, 0.72),
                        linewidth=1.0,
                        zorder=2.0,
                    )
                display_text = RTL_BRACKET_MIRROR.get(span.text, span.text)
                axes.text(
                    span_left + box_w / 2.0,
                    cursor_y,
                    shape_persian_text(display_text),
                    fontfamily=font_family,
                    fontsize=body_fontsize,
                    fontweight="semibold" if span.phrase is not None else "normal",
                    color=palette.text,
                    ha="center",
                    va="center",
                    zorder=2.4,
                )
                cursor_x = span_left
            cursor_y -= line_step

        return _finalize_figure(figure, output_path, style.dpi, palette)
