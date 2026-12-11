"""Hazm-backed Persian text normalizer, tokenizer, and POS tagger adapter."""

from pathlib import Path

import inject
from hazm import (
    Lemmatizer,
    Normalizer,
    POSTagger,
    SentenceTokenizer,
    Stemmer,
    WordTokenizer,
)
from hazm.utils import stopwords_list

from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.domain.exceptions import InvalidParameterError
from perke.domain.models import Sentence
from perke.domain.types import WordNormalizationMethod


class HazmTextPreprocessor(ITextPreprocessor):
    """Wraps Hazm's Persian normalization, tokenization, and POS tagging."""

    @inject.autoparams()
    def __init__(self, resource_manager: IResourceManager) -> None:
        """Initialize the Hazm text preprocessor with a resource manager.

        Args:
            resource_manager: Service providing the local POS tagger model.
        """
        self._resource_manager = resource_manager
        self._normalizer: Normalizer | None = None
        self._sentence_tokenizer: SentenceTokenizer | None = None
        self._word_tokenizer: WordTokenizer | None = None
        self._stemmer: Stemmer | None = None
        self._lemmatizer: Lemmatizer | None = None
        self._taggers: dict[tuple[Path, bool], POSTagger] = {}
        self._default_stopwords: frozenset[str] | None = None

    def _get_tokenizers(
        self,
    ) -> tuple[Normalizer, SentenceTokenizer, WordTokenizer]:
        """Return lazily initialized Hazm normalizer and tokenizers."""
        if (
            self._normalizer is None
            or self._sentence_tokenizer is None
            or self._word_tokenizer is None
        ):
            self._normalizer = Normalizer()
            self._sentence_tokenizer = SentenceTokenizer()
            self._word_tokenizer = WordTokenizer()
        return (
            self._normalizer,
            self._sentence_tokenizer,
            self._word_tokenizer,
        )

    def _get_tagger(self, universal_pos_tags: bool) -> POSTagger:
        """Return a cached Hazm `POSTagger` for `universal_pos_tags`."""
        model_path = self._resource_manager.ensure_pos_tagger_model()
        cache_key = (model_path, universal_pos_tags)
        if cache_key not in self._taggers:
            self._taggers[cache_key] = POSTagger(
                model=str(model_path),
                universal_tag=universal_pos_tags,
            )
        return self._taggers[cache_key]

    def _normalize_words(
        self,
        words: list[str],
        normalization_method: WordNormalizationMethod,
    ) -> list[str]:
        """Apply optional Persian stemming or lemmatization to `words`."""
        if normalization_method == "stemming":
            if self._stemmer is None:
                self._stemmer = Stemmer()
            return [str(self._stemmer.stem(word)) for word in words]
        if normalization_method == "lemmatization":
            if self._lemmatizer is None:
                self._lemmatizer = Lemmatizer()
            return [str(self._lemmatizer.lemmatize(word)) for word in words]
        if normalization_method is None:
            return list(words)
        raise InvalidParameterError(
            f"Unsupported normalization_method: {normalization_method}"
        )

    def preprocess(
        self,
        text: str,
        normalization_method: WordNormalizationMethod = None,
        universal_pos_tags: bool = False,
    ) -> list[Sentence]:
        """Implementation of abstract method."""
        if not text.strip():
            return []

        normalizer, sentence_tokenizer, word_tokenizer = self._get_tokenizers()
        normalized_text = str(normalizer.normalize(text))
        tokenized_sentences = [
            [str(token) for token in word_tokenizer.tokenize(sentence)]
            for sentence in sentence_tokenizer.tokenize(normalized_text)
        ]
        non_empty_sentences = [tokens for tokens in tokenized_sentences if tokens]
        if not non_empty_sentences:
            return []

        tagger = self._get_tagger(universal_pos_tags=universal_pos_tags)
        tagged_sentences = tagger.tag_sents(non_empty_sentences)

        sentences: list[Sentence] = []
        for tagged_sentence in tagged_sentences:
            words = [str(word) for word, _ in tagged_sentence]
            pos_tags = [str(tag) for _, tag in tagged_sentence]
            normalized_words = self._normalize_words(words, normalization_method)
            sentences.append(
                Sentence(
                    words=words,
                    pos_tags=pos_tags,
                    normalized_words=normalized_words,
                )
            )
        return sentences

    def get_default_stopwords(self) -> frozenset[str]:
        """Implementation of abstract method."""
        if self._default_stopwords is None:
            self._default_stopwords = frozenset(str(word) for word in stopwords_list())
        return self._default_stopwords
