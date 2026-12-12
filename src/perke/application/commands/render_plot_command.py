"""CQRS command for rendering any perke plot data model."""

from dataclasses import dataclass, field
from pathlib import Path

import inject

from perke.application.commands.base import ICommandHandler
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.mediator import Mediator
from perke.domain.exceptions import PlotError
from perke.domain.plotting import (
    GraphNetworkPlotData,
    KeyphraseBarChartData,
    ModelComparisonPlotData,
    PlotStyle,
    PositionDistributionPlotData,
    TextHighlightPlotData,
    TopicClusterPlotData,
)

PlotDataPayload = (
    KeyphraseBarChartData
    | GraphNetworkPlotData
    | TopicClusterPlotData
    | PositionDistributionPlotData
    | ModelComparisonPlotData
    | TextHighlightPlotData
)


@dataclass(frozen=True)
class RenderPlotCommand:
    """Command requesting rendering (and optional saving) of a plot payload.

    Attributes:
        data: Pure domain plot data object to render.
        style: Styling configuration (theme, dimensions, DPI, title, font).
        output_path: Optional destination file path (`.png`, `.svg`, `.pdf`).
    """

    data: PlotDataPayload
    style: PlotStyle = field(default_factory=PlotStyle)
    output_path: Path | None = None


@Mediator.register
class RenderPlotCommandHandler(ICommandHandler[RenderPlotCommand, object]):
    """Dispatches `RenderPlotCommand` to the appropriate plotter method."""

    @inject.autoparams()
    def __init__(self, plotter: IKeyphrasePlotter) -> None:
        """Initialize the handler with an `IKeyphrasePlotter` dependency.

        Args:
            plotter: Visualization rendering adapter.
        """
        self._plotter = plotter

    def handle(self, command: RenderPlotCommand) -> object:
        """Implementation of abstract method."""
        data = command.data
        style = command.style
        output_path = command.output_path

        if isinstance(data, KeyphraseBarChartData):
            return self._plotter.render_keyphrase_bar(data, style, output_path)
        if isinstance(data, GraphNetworkPlotData):
            return self._plotter.render_graph_network(data, style, output_path)
        if isinstance(data, TopicClusterPlotData):
            return self._plotter.render_topic_clusters(data, style, output_path)
        if isinstance(data, PositionDistributionPlotData):
            return self._plotter.render_position_distribution(data, style, output_path)
        if isinstance(data, ModelComparisonPlotData):
            return self._plotter.render_model_comparison(data, style, output_path)
        if isinstance(data, TextHighlightPlotData):
            return self._plotter.render_text_highlights(data, style, output_path)
        raise PlotError(f"Unsupported plot data type: {type(data).__name__}.")
