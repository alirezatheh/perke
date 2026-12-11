"""NLTK RegexpParser adapter for Persian noun-phrase grammar chunking."""

from nltk import RegexpParser
from nltk.tree import Tree

from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.domain.models import Sentence


class NltkGrammarChunker(IGrammarChunker):
    """Wraps `nltk.RegexpParser` to extract inclusive token spans."""

    def chunk_sentences(
        self,
        sentences: list[Sentence],
        grammar: str,
        label: str = "NP",
    ) -> list[list[tuple[int, int]]]:
        """Implementation of abstract method."""
        parser = RegexpParser(grammar)
        all_spans: list[list[tuple[int, int]]] = []

        for sentence in sentences:
            tagged_words = list(zip(sentence.words, sentence.pos_tags))
            if not tagged_words:
                all_spans.append([])
                continue

            tree = parser.parse(tagged_words)
            spans: list[tuple[int, int]] = []
            cursor = 0
            for child in tree:
                if isinstance(child, Tree):
                    span_length = len(child.leaves())
                    if child.label() == label and span_length > 0:
                        spans.append((cursor, cursor + span_length - 1))
                    cursor += span_length
                else:
                    cursor += 1
            all_spans.append(spans)

        return all_spans
