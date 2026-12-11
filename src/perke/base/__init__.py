"""Backwards-compatible facade for core extractors and domain models."""

from perke.domain.models import Candidate, Sentence
from perke.presentation.extractors import Extractor

__all__ = ["Candidate", "Extractor", "Sentence"]
