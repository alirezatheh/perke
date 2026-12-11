"""Unit tests for `HazmTextPreprocessor`."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from perke.application.interfaces.resource_manager import IResourceManager
from perke.domain.exceptions import InvalidParameterError
from perke.infrastructure.services.hazm_text_preprocessor import HazmTextPreprocessor


def test_hazm_preprocessor_handles_empty_inputs_stopwords_and_invalid_normalization(
    tmp_path: Path,
) -> None:
    """Verify empty inputs, stopwords cache, and invalid normalization."""
    model_path = tmp_path / "pos_tagger.model"
    model_path.write_bytes(b"fake")
    manager = MagicMock(spec=IResourceManager)
    manager.ensure_pos_tagger_model.return_value = model_path
    preprocessor = HazmTextPreprocessor(resource_manager=manager)

    stopwords_first = preprocessor.get_default_stopwords()
    stopwords_second = preprocessor.get_default_stopwords()
    assert stopwords_first is stopwords_second
    assert "و" in stopwords_first

    assert preprocessor.preprocess("   ") == []

    with (
        patch(
            "perke.infrastructure.services.hazm_text_preprocessor.sent_tokenize",
            return_value=["   "],
        ),
        patch(
            "perke.infrastructure.services.hazm_text_preprocessor.word_tokenize",
            return_value=[],
        ),
    ):
        assert preprocessor.preprocess("متن") == []

    fake_tagger = MagicMock()
    fake_tagger.tag_sents.return_value = [[("پردازش", "NOUN")]]
    with (
        patch(
            "perke.infrastructure.services.hazm_text_preprocessor.POSTagger",
            return_value=fake_tagger,
        ),
        pytest.raises(InvalidParameterError),
    ):
        preprocessor.preprocess("پردازش", normalization_method="unknown")  # type: ignore[arg-type]


def test_hazm_preprocessor_supports_all_normalization_methods_and_caching(
    tmp_path: Path,
) -> None:
    """Verify stemming, lemmatization, `None`, and cached `POSTagger`."""
    model_path = tmp_path / "pos_tagger.model"
    model_path.write_bytes(b"fake")
    manager = MagicMock(spec=IResourceManager)
    manager.ensure_pos_tagger_model.return_value = model_path

    fake_tagger = MagicMock()
    fake_tagger.tag_sents.return_value = [
        [("پردازش", "NOUN"), ("زبان", "NOUN"), ("طبیعی", "ADJ")],
    ]

    with (
        patch(
            "perke.infrastructure.services.hazm_text_preprocessor.POSTagger",
            return_value=fake_tagger,
        ) as mock_pos_tagger,
        patch(
            "perke.infrastructure.services.hazm_text_preprocessor.sent_tokenize",
            return_value=["پردازش زبان طبیعی"],
        ),
        patch(
            "perke.infrastructure.services.hazm_text_preprocessor.word_tokenize",
            return_value=["پردازش", "زبان", "طبیعی"],
        ),
    ):
        preprocessor = HazmTextPreprocessor(resource_manager=manager)

        stemmed = preprocessor.preprocess(
            "پردازش زبان طبیعی",
            normalization_method="stemming",
            universal_pos_tags=True,
        )
        lemmatized = preprocessor.preprocess(
            "پردازش زبان طبیعی",
            normalization_method="lemmatization",
            universal_pos_tags=True,
        )
        raw = preprocessor.preprocess(
            "پردازش زبان طبیعی",
            normalization_method=None,
            universal_pos_tags=False,
        )

    assert len(stemmed) == 1
    assert stemmed[0].words == ["پردازش", "زبان", "طبیعی"]
    assert stemmed[0].pos_tags == ["NOUN", "NOUN", "ADJ"]
    assert len(lemmatized[0].normalized_words) == 3
    assert raw[0].normalized_words == ["پردازش", "زبان", "طبیعی"]
    assert mock_pos_tagger.call_count == 2
