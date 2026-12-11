"""Unit tests for `NltkGrammarChunker`."""

from perke.domain.models import Sentence
from perke.infrastructure.services.nltk_grammar_chunker import NltkGrammarChunker


def test_nltk_grammar_chunker_extracts_matching_spans_and_handles_empty() -> None:
    """Verify NLTK `RegexpParser` extracts NP spans and handles empties."""
    chunker = NltkGrammarChunker()
    sentences = [
        Sentence(
            words=["پردازش", "زبان", "طبیعی", "مهم", "است", "."],
            pos_tags=["NOUN", "NOUN", "ADJ", "ADJ", "VERB", "PUNCT"],
            normalized_words=["پردازش", "زبان", "طبیعی", "مه", "اس", "."],
        ),
        Sentence(words=[], pos_tags=[], normalized_words=[]),
        Sentence(
            words=["است", "."],
            pos_tags=["VERB", "PUNCT"],
            normalized_words=["اس", "."],
        ),
    ]
    grammar = """
        NP: {<NOUN><NOUN|ADJ>*}
        VP: {<VERB>}
    """

    spans = chunker.chunk_sentences(sentences, grammar=grammar, label="NP")

    assert spans == [[(0, 3)], [], []]
