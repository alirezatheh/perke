"""Unit tests for CQRS command handlers."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from perke.application.commands.clear_resources_command import (
    ClearResourcesCommand,
    ClearResourcesCommandHandler,
)
from perke.application.commands.download_resources_command import (
    DownloadResourcesCommand,
    DownloadResourcesCommandHandler,
)
from perke.application.commands.render_plot_command import (
    RenderPlotCommand,
    RenderPlotCommandHandler,
)
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.interfaces.resource_manager import IResourceManager
from perke.domain.exceptions import PlotError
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


def test_download_and_clear_resource_command_handlers(tmp_path: Path) -> None:
    """Verify resource commands delegate cleanly to `IResourceManager`."""
    model_path = tmp_path / "pos_tagger.model"
    manager = MagicMock(spec=IResourceManager)
    manager.download_resources.return_value = model_path
    manager.clear_resources.return_value = [model_path]

    download_handler = DownloadResourcesCommandHandler(resource_manager=manager)
    clear_handler = ClearResourcesCommandHandler(resource_manager=manager)

    assert download_handler.handle(DownloadResourcesCommand(force=True)) == model_path
    manager.download_resources.assert_called_once_with(force=True)
    assert clear_handler.handle(ClearResourcesCommand()) == [model_path]
    manager.clear_resources.assert_called_once_with()


def test_render_plot_command_handler_dispatches_all_six_plot_types(
    sample_extraction_result: ExtractionResult,
    sample_comparison_result: ModelComparisonResult,
    tmp_path: Path,
) -> None:
    """Verify `RenderPlotCommandHandler` routes valid plots and rejects bad."""
    plotter = MagicMock(spec=IKeyphrasePlotter)
    plotter.render_keyphrase_bar.return_value = "bar_fig"
    plotter.render_graph_network.return_value = "graph_fig"
    plotter.render_topic_clusters.return_value = "topic_fig"
    plotter.render_position_distribution.return_value = "pos_fig"
    plotter.render_model_comparison.return_value = "cmp_fig"
    plotter.render_text_highlights.return_value = "hl_fig"
    handler = RenderPlotCommandHandler(plotter=plotter)
    style = PlotStyle(theme="dark")
    out = tmp_path / "plot.png"

    assert (
        handler.handle(
            RenderPlotCommand(
                build_keyphrase_bar_chart_data(sample_extraction_result), style, out
            )
        )
        == "bar_fig"
    )
    assert (
        handler.handle(
            RenderPlotCommand(
                build_graph_network_plot_data(sample_extraction_result), style, out
            )
        )
        == "graph_fig"
    )
    assert (
        handler.handle(
            RenderPlotCommand(
                build_topic_cluster_plot_data(sample_extraction_result), style, out
            )
        )
        == "topic_fig"
    )
    assert (
        handler.handle(
            RenderPlotCommand(
                build_position_distribution_plot_data(sample_extraction_result),
                style,
                out,
            )
        )
        == "pos_fig"
    )
    assert (
        handler.handle(
            RenderPlotCommand(
                build_model_comparison_plot_data(sample_comparison_result), style, out
            )
        )
        == "cmp_fig"
    )
    assert (
        handler.handle(
            RenderPlotCommand(
                build_text_highlight_plot_data(sample_extraction_result), style, out
            )
        )
        == "hl_fig"
    )

    with pytest.raises(PlotError):
        handler.handle(RenderPlotCommand(data="invalid"))  # type: ignore[arg-type]
