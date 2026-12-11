"""Service interface for Persian normalization, tokenization, and tagging."""

from abc import ABC, abstractmethod

from perke.domain.models import Sentence
from perke.domain.types import WordNormalizationMethod


class ITextPreprocessor(ABC):
    """Port wrapping Persian NLP preprocessing and POS tagging."""

    @abstractmethod
    def preprocess(
        self,
        text: str,
        normalization_method: WordNormalizationMethod = None,
        universal_pos_tags: bool = False,
    ) -> list[Sentence]:
        """Convert raw Persian text into POS-tagged, normalized sentences.

        Args:
            text: Raw Persian text to preprocess.
            normalization_method: Optional word normalization (`"stemming"`,
                `"lemmatization"`, or `None`).
            universal_pos_tags: Whether to emit universal POS tags.

        Returns:
            List of domain `Sentence` objects.
        """

    @abstractmethod
    def get_default_stopwords(self) -> frozenset[str]:
        """Return the default Persian stopword vocabulary."""
