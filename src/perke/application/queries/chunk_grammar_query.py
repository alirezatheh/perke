"""CQRS query for grammar-based noun phrase chunking."""

from dataclasses import dataclass

import inject

from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.mediator import Mediator
from perke.application.queries.base import IQueryHandler
from perke.domain.models import Sentence


@dataclass(frozen=True)
class ChunkGrammarQuery:
    """Query requesting syntactic phrase spans matching a regex grammar.

    Attributes:
        sentences: Preprocessed domain sentences.
        grammar: Chunk grammar specification string.
        label: Chunk node label to extract (defaults to `"NP"`).
    """

    sentences: list[Sentence]
    grammar: str
    label: str = "NP"


@Mediator.register
class ChunkGrammarQueryHandler(
    IQueryHandler[ChunkGrammarQuery, list[list[tuple[int, int]]]]
):
    """Executes `ChunkGrammarQuery` using the injected `IGrammarChunker`."""

    @inject.autoparams()
    def __init__(self, grammar_chunker: IGrammarChunker) -> None:
        """Initialize the handler with a grammar chunker port.

        Args:
            grammar_chunker: Syntactic grammar chunking service.
        """
        self._grammar_chunker = grammar_chunker

    def handle(self, query: ChunkGrammarQuery) -> list[list[tuple[int, int]]]:
        """Implementation of abstract method."""
        return self._grammar_chunker.chunk_sentences(
            sentences=query.sentences,
            grammar=query.grammar,
            label=query.label,
        )
