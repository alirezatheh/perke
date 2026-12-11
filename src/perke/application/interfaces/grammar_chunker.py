"""Service interface for regular-expression grammar chunking."""

from abc import ABC, abstractmethod

from perke.domain.models import Sentence


class IGrammarChunker(ABC):
    """Port wrapping regular-expression syntactic phrase chunking."""

    @abstractmethod
    def chunk_sentences(
        self,
        sentences: list[Sentence],
        grammar: str,
        label: str = "NP",
    ) -> list[list[tuple[int, int]]]:
        """Extract inclusive `(first, last)` token spans matching `grammar`.

        Args:
            sentences: Preprocessed domain sentences.
            grammar: Chunk grammar specification string.
            label: Target chunk label to extract (defaults to `"NP"`).

        Returns:
            Per-sentence list of `(first_index, last_index)` inclusive spans.
        """
