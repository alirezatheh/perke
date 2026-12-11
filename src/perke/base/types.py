"""Backwards-compatible facade re-exporting domain typing aliases."""

from perke.domain.types import (
    HierarchicalClusteringLinkageMethod,
    HierarchicalClusteringMetric,
    TopicHeuristic,
    WordNormalizationMethod,
)

__all__ = [
    "HierarchicalClusteringLinkageMethod",
    "HierarchicalClusteringMetric",
    "TopicHeuristic",
    "WordNormalizationMethod",
]
