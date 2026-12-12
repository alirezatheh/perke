"""CQRS query for loading and preprocessing Persian text into sentences."""

from dataclasses import dataclass
from pathlib import Path

import inject

from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.application.queries.base import IQueryHandler
from perke.domain.exceptions import ResourceNotFoundError
from perke.domain.models import Sentence
from perke.domain.types import WordNormalizationMethod

MAX_FILEPATH_PROBE_LENGTH = 512


def resolve_input_text(source: str | Path) -> str:
    """Resolve raw Persian text or read UTF-8 text from a local file path.

    Args:
        source: Raw text string, filepath string, or `pathlib.Path`.

    Returns:
        UTF-8 text string ready for NLP preprocessing.

    Raises:
        ResourceNotFoundError: When a `Path` argument does not exist as a file.
    """
    if isinstance(source, Path):
        if not source.is_file():
            raise ResourceNotFoundError(f"Input file not found: {source}")
        return source.read_text(encoding="utf-8")

    if (
        len(source) <= MAX_FILEPATH_PROBE_LENGTH
        and "\n" not in source
        and source.strip()
    ):
        candidate_path = Path(source)
        try:
            if candidate_path.is_file():
                return candidate_path.read_text(encoding="utf-8")
        except OSError:
            return source

    return source


@dataclass(frozen=True)
class PreprocessTextQuery:
    """Query requesting Persian text normalization, tokenization, and tagging.

    Attributes:
        source: Raw Persian text, filepath string, or `pathlib.Path`.
        normalization_method: Optional word normalization method.
        universal_pos_tags: Whether to emit universal POS tags.
    """

    source: str | Path
    normalization_method: WordNormalizationMethod = None
    universal_pos_tags: bool = False


@Mediator.register
class PreprocessTextQueryHandler(IQueryHandler[PreprocessTextQuery, list[Sentence]]):
    """Executes `PreprocessTextQuery` via the injected `ITextPreprocessor`."""

    @inject.autoparams()
    def __init__(self, text_preprocessor: ITextPreprocessor) -> None:
        """Initialize the handler with a text preprocessor port.

        Args:
            text_preprocessor: Persian NLP preprocessing service.
        """
        self._text_preprocessor = text_preprocessor

    def handle(self, query: PreprocessTextQuery) -> list[Sentence]:
        """Implementation of abstract method."""
        text = resolve_input_text(query.source)
        return self._text_preprocessor.preprocess(
            text=text,
            normalization_method=query.normalization_method,
            universal_pos_tags=query.universal_pos_tags,
        )
