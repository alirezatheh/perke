"""Domain exception hierarchy for perke."""


class PerkeError(Exception):
    """Base exception for all perke domain and pipeline errors."""


class InvalidParameterError(PerkeError, ValueError):
    """Raised when an extractor, ranker, or plot parameter is invalid."""


class ExtractionError(PerkeError, RuntimeError):
    """Raised when keyphrase extraction cannot be completed."""


class ResourceNotFoundError(PerkeError, FileNotFoundError):
    """Raised when a required model or input file cannot be located."""


class PlotError(PerkeError, ValueError):
    """Raised when a visualization cannot be constructed from the inputs."""
