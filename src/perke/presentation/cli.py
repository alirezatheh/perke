"""Modern Typer CLI for Persian keyphrase extraction and plotting."""

import json
from pathlib import Path
from typing import Annotated, cast

import typer

from perke.domain.exceptions import PerkeError
from perke.domain.models import ExtractionResult
from perke.domain.plotting import PlotStyle
from perke.domain.types import (
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    ModelName,
    PlotKind,
    PlotTheme,
    WordNormalizationMethod,
)
from perke.presentation.extractors import (
    clear_resources,
    compare_models,
    download_resources,
    extract_keyphrases,
)
from perke.presentation.plotting import (
    plot_graph,
    plot_keyphrases,
    plot_model_comparison,
    plot_positions,
    plot_text_highlights,
    plot_topics,
)
from perke.version import __version__

DEMO_PERSIAN_TEXT: str = (
    "پردازش زبان طبیعی شاخه‌ای مهم از هوش مصنوعی است که به تعامل میان رایانه و زبان"
    " انسان می‌پردازد. استخراج کلیدواژه یکی از وظایف بنیادین در پردازش زبان فارسی،"
    " بازیابی اطلاعات و خلاصه‌سازی خودکار متن به شمار می‌رود. الگوریتم‌های گراف‌محور"
    " مانند تکست‌رنک، تاپیک‌رنک، پوزیشن‌رنک و مالتی‌پارتایت‌رنک با تحلیل هم‌رخدادی"
    " واژگان و خوشه‌بندی موضوعی، کلیدواژه‌های کلیدی اسناد فارسی را بدون نیاز به"
    " داده‌های برچسب‌خورده استخراج می‌کنند."
)

VALID_MODELS_SET: frozenset[str] = frozenset(MODEL_NAMES)
VALID_NORMALIZATIONS: frozenset[str] = frozenset({"none", "stemming", "lemmatization"})
VALID_PLOT_KINDS: frozenset[str] = frozenset(
    {"keyphrases", "graph", "topics", "positions", "comparison", "highlights"}
)
VALID_THEMES: frozenset[str] = frozenset({"light", "dark"})

app = typer.Typer(
    name="perke",
    help=(
        "Persian Keyphrase Extraction — graph-based models & RTL visualization toolkit."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _parse_model(value: str) -> ModelName:
    """Validate and narrow a CLI model name string."""
    normalized = value.strip().lower()
    if normalized not in VALID_MODELS_SET:
        choices = ", ".join(MODEL_NAMES)
        raise typer.BadParameter(f"Unknown model '{value}'. Choose from: {choices}")
    return cast(ModelName, normalized)


def _parse_normalization(value: str) -> WordNormalizationMethod:
    """Validate and narrow a CLI word normalization option."""
    normalized = value.strip().lower()
    if normalized not in VALID_NORMALIZATIONS:
        raise typer.BadParameter(
            f"Unknown normalization '{value}'. Choose from: none, stemming,"
            " lemmatization"
        )
    if normalized == "none":
        return None
    return cast(WordNormalizationMethod, normalized)


def _parse_plot_kind(value: str) -> PlotKind:
    """Validate and narrow a CLI plot kind option."""
    normalized = value.strip().lower()
    if normalized not in VALID_PLOT_KINDS:
        choices = ", ".join(sorted(VALID_PLOT_KINDS))
        raise typer.BadParameter(f"Unknown plot kind '{value}'. Choose from: {choices}")
    return cast(PlotKind, normalized)


def _parse_theme(value: str) -> PlotTheme:
    """Validate and narrow a CLI theme option."""
    normalized = value.strip().lower()
    if normalized not in VALID_THEMES:
        raise typer.BadParameter(f"Unknown theme '{value}'. Choose from: light, dark")
    return cast(PlotTheme, normalized)


def _render_single_result_plot(
    result: ExtractionResult,
    plot_kind: PlotKind,
    output_path: Path,
    top_n: int,
    style: PlotStyle,
) -> None:
    """Dispatch single-model plot rendering for CLI `extract` and `plot`."""
    if plot_kind == "keyphrases":
        plot_keyphrases(
            result=result, top_n=top_n, output_path=output_path, style=style
        )
    elif plot_kind == "graph":
        plot_graph(
            result=result,
            max_nodes=max(top_n, 18),
            output_path=output_path,
            style=style,
        )
    elif plot_kind == "topics":
        plot_topics(
            result=result, max_topics=top_n, output_path=output_path, style=style
        )
    elif plot_kind == "positions":
        plot_positions(result=result, top_n=top_n, output_path=output_path, style=style)
    elif plot_kind == "highlights":
        plot_text_highlights(
            result=result, top_n=top_n, output_path=output_path, style=style
        )
    else:
        raise typer.BadParameter(
            "Use 'perke plot --kind comparison' or 'perke compare --plot-out' for"
            " comparison plots."
        )


def _version_callback(value: bool) -> None:
    """Print version string and exit when `--version` is passed."""
    if value:
        typer.echo(f"perke {__version__}")
        raise typer.Exit()


@app.callback()
def cli_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            callback=_version_callback,
            is_eager=True,
            help="Show installed perke version and exit.",
        ),
    ] = False,
) -> None:
    """Root CLI callback supporting global `--version`."""


@app.command()
def download(
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Force re-downloading the Persian POS tagger model.",
        ),
    ] = False,
) -> None:
    """Download the Hazm Persian POS tagger model from Hugging Face Hub."""
    try:
        model_path = download_resources(force=force)
    except PerkeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Downloaded Persian POS tagger model to: {model_path}")


@app.command()
def clear() -> None:
    """Remove locally cached perke model artifacts."""
    removed = clear_resources()
    if not removed:
        typer.echo("No cached perke resources found.")
        return
    for path in removed:
        typer.echo(f"Removed: {path}")


@app.command()
def extract(
    source: Annotated[
        str,
        typer.Argument(help="Raw Persian text or path to a UTF-8 text file."),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Extraction model name."),
    ] = "multipartite_rank",
    top_n: Annotated[
        int,
        typer.Option("--top-n", "-n", min=1, help="Number of keyphrases to extract."),
    ] = 10,
    normalization: Annotated[
        str,
        typer.Option(
            "--normalization",
            help="Word normalization method: none, stemming, lemmatization.",
        ),
    ] = "stemming",
    remove_redundants: Annotated[
        bool,
        typer.Option("--remove-redundants", help="Filter redundant sub-phrases."),
    ] = False,
    normalized: Annotated[
        bool,
        typer.Option("--normalized", help="Output normalized canonical keyphrases."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
    plot_out: Annotated[
        Path | None,
        typer.Option("--plot-out", help="Optional path to save a Persian RTL plot."),
    ] = None,
    plot_kind: Annotated[
        str,
        typer.Option(
            "--plot-kind",
            help=(
                "Plot type when --plot-out is set: keyphrases, graph, topics,"
                " positions, highlights."
            ),
        ),
    ] = "keyphrases",
    theme: Annotated[
        str,
        typer.Option("--theme", help="Plot theme: light or dark."),
    ] = "light",
) -> None:
    """Extract ranked Persian keyphrases from raw text or a file."""
    model_name = _parse_model(model)
    norm_method = _parse_normalization(normalization)
    parsed_theme = _parse_theme(theme)

    try:
        result = extract_keyphrases(
            text_or_path=source,
            model=model_name,
            top_n=top_n,
            word_normalization_method=norm_method,
            remove_redundants=remove_redundants,
            normalized=normalized,
        )
        if plot_out is not None:
            parsed_kind = _parse_plot_kind(plot_kind)
            _render_single_result_plot(
                result=result,
                plot_kind=parsed_kind,
                output_path=plot_out,
                top_n=top_n,
                style=PlotStyle(theme=parsed_theme),
            )
    except PerkeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        payload = {
            "model": result.model_name,
            "total_tokens": result.total_tokens,
            "keyphrases": [
                {"phrase": phrase, "weight": round(weight, 6)}
                for phrase, weight in result.keyphrases
            ],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    display = MODEL_DISPLAY_NAMES.get(result.model_name, result.model_name)
    typer.echo(f"{display} — Top {len(result.keyphrases)} Keyphrases:")
    for rank, (phrase, weight) in enumerate(result.keyphrases, start=1):
        typer.echo(f"  {rank:>2}. {phrase} ({weight:.4f})")
    if plot_out is not None:
        typer.echo(f"Saved plot to: {plot_out}")


@app.command()
def compare(
    source: Annotated[
        str,
        typer.Argument(help="Raw Persian text or path to a UTF-8 text file."),
    ],
    models: Annotated[
        str,
        typer.Option(
            "--models",
            help="Comma-separated list of models to compare.",
        ),
    ] = ",".join(MODEL_NAMES),
    top_n: Annotated[
        int,
        typer.Option("--top-n", "-n", min=1, help="Top keyphrases per model."),
    ] = 8,
    normalization: Annotated[
        str,
        typer.Option(
            "--normalization",
            help="Word normalization method: none, stemming, lemmatization.",
        ),
    ] = "stemming",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON comparison."),
    ] = False,
    plot_out: Annotated[
        Path | None,
        typer.Option("--plot-out", help="Optional path to save comparison heatmap."),
    ] = None,
    theme: Annotated[
        str,
        typer.Option("--theme", help="Plot theme: light or dark."),
    ] = "light",
) -> None:
    """Compare multiple Persian keyphrase extraction models side by side."""
    model_list = tuple(_parse_model(part) for part in models.split(",") if part.strip())
    norm_method = _parse_normalization(normalization)
    parsed_theme = _parse_theme(theme)

    try:
        comparison = compare_models(
            text_or_path=source,
            models=model_list,
            top_n=top_n,
            word_normalization_method=norm_method,
        )
        if plot_out is not None:
            plot_model_comparison(
                comparison=comparison,
                top_n=top_n,
                output_path=plot_out,
                style=PlotStyle(theme=parsed_theme),
            )
    except PerkeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        payload = {
            name: [
                {"phrase": phrase, "weight": round(weight, 6)}
                for phrase, weight in res.keyphrases
            ]
            for name, res in comparison.results.items()
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    for name, res in comparison.results.items():
        display = MODEL_DISPLAY_NAMES.get(name, name)
        top_preview = ", ".join(phrase for phrase, _ in res.keyphrases[:5])
        typer.echo(f"{display}: {top_preview}")
    if plot_out is not None:
        typer.echo(f"Saved comparison heatmap to: {plot_out}")


@app.command()
def plot(
    source: Annotated[
        str,
        typer.Argument(help="Raw Persian text or path to a UTF-8 text file."),
    ],
    kind: Annotated[
        str,
        typer.Option(
            "--kind",
            "-k",
            help=(
                "Plot type: keyphrases, graph, topics, positions, comparison,"
                " highlights."
            ),
        ),
    ] = "keyphrases",
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Extraction model for single-model plots."),
    ] = "multipartite_rank",
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output image path (.png, .svg, .pdf)."),
    ] = Path("perke-plot.png"),
    top_n: Annotated[
        int,
        typer.Option("--top-n", "-n", min=1, help="Number of top items to plot."),
    ] = 10,
    theme: Annotated[
        str,
        typer.Option("--theme", help="Plot theme: light or dark."),
    ] = "light",
    title: Annotated[
        str | None,
        typer.Option("--title", help="Optional custom plot title."),
    ] = None,
) -> None:
    """Generate a publication-grade Persian RTL chart directly from text."""
    parsed_kind = _parse_plot_kind(kind)
    parsed_theme = _parse_theme(theme)
    style = PlotStyle(theme=parsed_theme, title=title)

    try:
        if parsed_kind == "comparison":
            comparison = compare_models(text_or_path=source, top_n=top_n)
            plot_model_comparison(
                comparison=comparison,
                top_n=top_n,
                output_path=output,
                style=style,
            )
        else:
            model_name = _parse_model(model)
            result = extract_keyphrases(
                text_or_path=source,
                model=model_name,
                top_n=top_n,
            )
            _render_single_result_plot(
                result=result,
                plot_kind=parsed_kind,
                output_path=output,
                top_n=top_n,
                style=style,
            )
    except PerkeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Saved {parsed_kind} plot to: {output}")


@app.command()
def demo(
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Optional directory to write showcase Persian RTL PNG charts.",
        ),
    ] = None,
    theme: Annotated[
        str,
        typer.Option("--theme", help="Plot theme when --output-dir is provided."),
    ] = "light",
) -> None:
    """Run a self-contained Persian keyphrase extraction and plotting demo."""
    parsed_theme = _parse_theme(theme)
    result = extract_keyphrases(
        text_or_path=DEMO_PERSIAN_TEXT,
        model="multipartite_rank",
        top_n=8,
    )
    typer.echo(f"perke {__version__} demo — MultipartiteRank Top Keyphrases:")
    for rank, (phrase, weight) in enumerate(result.keyphrases, start=1):
        typer.echo(f"  {rank:>2}. {phrase} ({weight:.4f})")

    if output_dir is not None:
        style = PlotStyle(theme=parsed_theme)
        bar_path = output_dir / "keyphrases.png"
        graph_path = output_dir / "graph.png"
        highlights_path = output_dir / "highlights.png"
        plot_keyphrases(result=result, top_n=8, output_path=bar_path, style=style)
        plot_graph(result=result, max_nodes=18, output_path=graph_path, style=style)
        plot_text_highlights(
            result=result, top_n=6, output_path=highlights_path, style=style
        )
        typer.echo(f"Saved showcase plots into: {output_dir}")


def main() -> None:
    """Run the `perke` console entrypoint."""
    app()
