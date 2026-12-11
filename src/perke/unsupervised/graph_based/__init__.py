"""Backwards-compatible facade re-exporting graph-based extractors."""

from perke.presentation.extractors import (
    MultipartiteRank,
    PositionRank,
    SingleRank,
    TextRank,
    TopicRank,
)

__all__ = [
    "MultipartiteRank",
    "PositionRank",
    "SingleRank",
    "TextRank",
    "TopicRank",
]
