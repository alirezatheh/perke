"""Unit tests for plotting helpers in `perke.presentation.plotting`."""

from pathlib import Path
from unittest.mock import MagicMock

from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.di import DIContainer, override_dependencies, register_handlers
from perke.domain.models import ExtractionResult, ModelComparisonResult
from perke.domain.plotting import PlotStyle
from perke.presentation.plotting import (
    plot_graph,
    plot_keyphrases,
    plot_model_comparison,
    plot_positions,
    plot_text_highlights,
    plot_topics,
)


def test_top_level_plotting_functions_dispatch_through_mediator(
    sample_extraction_result: ExtractionResult,
    sample_comparison_result: ModelComparisonResult,
    tmp_path: Path,
) -> None:
    """Verify all six plotting helpers dispatch via the CQRS mediator."""
    plotter = MagicMock(spec=IKeyphrasePlotter)
    plotter.render_keyphrase_bar.return_value = "bar"
    plotter.render_graph_network.return_value = "graph"
    plotter.render_topic_clusters.return_value = "topics"
    plotter.render_position_distribution.return_value = "positions"
    plotter.render_model_comparison.return_value = "comparison"
    plotter.render_text_highlights.return_value = "highlights"

    container = DIContainer(
        mediator=register_handlers(Mediator()),
        resource_manager=MagicMock(spec=IResourceManager),
        text_preprocessor=MagicMock(spec=ITextPreprocessor),
        grammar_chunker=MagicMock(spec=IGrammarChunker),
        keyphrase_plotter=plotter,
    )

    with override_dependencies(container):
        assert (
            plot_keyphrases(
                sample_extraction_result, output_path=str(tmp_path / "k.png")
            )
            == "bar"
        )
        assert (
            plot_graph(sample_extraction_result, style=PlotStyle(theme="dark"))
            == "graph"
        )
        assert plot_topics(sample_extraction_result) == "topics"
        assert plot_positions(sample_extraction_result) == "positions"
        assert plot_model_comparison(sample_comparison_result) == "comparison"
        assert plot_text_highlights(sample_extraction_result) == "highlights"
