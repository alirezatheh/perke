"""Integration tests for the real Hazm + NLTK preprocessing pipeline."""

import pytest

from perke.di import ensure_configured, get_default_container
from perke.domain.types import DEFAULT_PERSIAN_NP_GRAMMAR

PERSIAN_EXCERPT = (
    "پردازش زبان‌های طبیعی یکی از زیرشاخه‌های بااهمیت در حوزه علوم رایانه و هوش مصنوعی"
    " است. استخراج کلیدواژه یکی از وظایف بنیادین در بازیابی اطلاعات، خلاصه‌سازی متن و"
    " تحلیل اسناد فارسی محسوب می‌شود. کاربردهای پردازش زبان طبیعی شامل ترجمه ماشینی،"
    " سیستم‌های پرسش و پاسخ و استخراج اطلاعات است."
)


@pytest.mark.usefixtures("warm_hazm_session")
def test_hazm_preprocessor_and_nltk_chunker_on_real_persian_text() -> None:
    """Verify Hazm preprocessing, POS tagging, and NLTK chunking end-to-end."""
    ensure_configured()
    container = get_default_container()

    sentences_universal = container.text_preprocessor.preprocess(
        PERSIAN_EXCERPT,
        normalization_method="stemming",
        universal_pos_tags=True,
    )
    sentences_persian = container.text_preprocessor.preprocess(
        PERSIAN_EXCERPT,
        normalization_method="lemmatization",
        universal_pos_tags=False,
    )

    assert len(sentences_universal) == 3
    assert len(sentences_persian) == len(sentences_universal)
    assert all(
        len(s.words) == len(s.pos_tags) == len(s.normalized_words)
        for s in sentences_universal
    )

    chunks = container.grammar_chunker.chunk_sentences(
        sentences_persian,
        grammar=DEFAULT_PERSIAN_NP_GRAMMAR,
        label="NP",
    )
    assert len(chunks) == len(sentences_persian)
    assert sum(len(sentence_chunks) for sentence_chunks in chunks) >= 5
