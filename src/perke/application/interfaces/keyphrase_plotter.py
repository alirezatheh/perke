"""Service interface for rendering Persian RTL keyphrase visualizations."""

from abc import ABC, abstractmethod
from pathlib import Path

from perke.domain.plotting import (
    GraphNetworkPlotData,
    KeyphraseBarChartData,
    ModelComparisonPlotData,
    PlotStyle,
    PositionDistributionPlotData,
    TextHighlightPlotData,
    TopicClusterPlotData,
)


class IKeyphrasePlotter(ABC):
    """Port rendering pure plot data models with Persian RTL typography."""

    @abstractmethod
    def render_keyphrase_bar(
        self,
        data: KeyphraseBarChartData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> object:
        """Render a horizontal bar chart of ranked Persian keyphrases."""

    @abstractmethod
    def render_graph_network(
        self,
        data: GraphNetworkPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> object:
        """Render a 2D graph network of words, candidates, or topics."""

    @abstractmethod
    def render_topic_clusters(
        self,
        data: TopicClusterPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> object:
        """Render hierarchical topic clusters with member phrases."""

    @abstractmethod
    def render_position_distribution(
        self,
        data: PositionDistributionPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> object:
        """Render document-position dispersion plot for top keyphrases."""

    @abstractmethod
    def render_model_comparison(
        self,
        data: ModelComparisonPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> object:
        """Render a normalized score heatmap comparing multiple models."""

    @abstractmethod
    def render_text_highlights(
        self,
        data: TextHighlightPlotData,
        style: PlotStyle,
        output_path: Path | None = None,
    ) -> object:
        """Render RTL Persian text with highlighted keyphrases."""
