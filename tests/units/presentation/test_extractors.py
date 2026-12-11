"""Unit tests for extractor classes, legacy shims, and helpers."""

from pathlib import Path
from unittest.mock import MagicMock

import matplotlib
import matplotlib.figure
import matplotlib.pyplot as plt
import pytest

from perke import (
    MultipartiteRank,
    PositionRank,
    SingleRank,
    TextRank,
    TopicRank,
    clear_resources,
    compare_models,
    download_resources,
    extract_keyphrases,
)
from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.base import Candidate as CandidateShim
from perke.base import Extractor as BaseExtractorShim
from perke.base import Sentence as SentenceShim
from perke.base.types import TopicHeuristic
from perke.di import DIContainer, override_dependencies, register_handlers
from perke.domain.exceptions import InvalidParameterError, PlotError
from perke.domain.models import Candidate, ExtractionResult, Sentence
from perke.infrastructure.services.matplotlib_keyphrase_plotter import (
    MatplotlibKeyphrasePlotter,
)
from perke.presentation.extractors import Extractor
from perke.unsupervised.graph_based import MultipartiteRank as LegacyMultipartiteRank
from perke.unsupervised.graph_based import PositionRank as LegacyPositionRank
from perke.unsupervised.graph_based import SingleRank as LegacySingleRank
from perke.unsupervised.graph_based import TextRank as LegacyTextRank
from perke.unsupervised.graph_based import TopicRank as LegacyTopicRank

matplotlib.use("Agg")


def _make_fake_container(
    sentences: list[Sentence],
    *,
    real_plotter: bool = False,
) -> DIContainer:
    """Create an isolated DI container with mocked NLP adapters."""
    resource_manager = MagicMock(spec=IResourceManager)
    resource_manager.download_resources.return_value = Path("/tmp/pos_tagger.model")
    resource_manager.clear_resources.return_value = [Path("/tmp/pos_tagger.model")]

    preprocessor = MagicMock(spec=ITextPreprocessor)
    preprocessor.preprocess.return_value = sentences
    preprocessor.get_default_stopwords.return_value = frozenset({"در", "و"})

    chunker = MagicMock(spec=IGrammarChunker)
    chunker.chunk_sentences.return_value = [
        [(0, 2), (4, 5)],
        [(0, 1), (3, 5)],
        [(0, 1), (3, 5)],
    ]

    plotter: IKeyphrasePlotter = (
        MatplotlibKeyphrasePlotter()
        if real_plotter
        else MagicMock(spec=IKeyphrasePlotter)
    )
    if not real_plotter:
        plotter.render_keyphrase_bar.return_value = "bar"  # type: ignore[attr-defined]
        plotter.render_graph_network.return_value = "graph"  # type: ignore[attr-defined]
        plotter.render_topic_clusters.return_value = "topics"  # type: ignore[attr-defined]
        plotter.render_position_distribution.return_value = "pos"  # type: ignore[attr-defined]
        plotter.render_model_comparison.return_value = "cmp"  # type: ignore[attr-defined]
        plotter.render_text_highlights.return_value = "hl"  # type: ignore[attr-defined]

    return DIContainer(
        mediator=register_handlers(Mediator()),
        resource_manager=resource_manager,
        text_preprocessor=preprocessor,
        grammar_chunker=chunker,
        keyphrase_plotter=plotter,
    )


def test_legacy_shims() -> None:
    """Verify v0.4.4 import shims point to the modernized classes and types."""
    assert BaseExtractorShim is Extractor
    assert CandidateShim is Candidate
    assert SentenceShim is Sentence
    assert LegacyTextRank is TextRank
    assert LegacySingleRank is SingleRank
    assert LegacyTopicRank is TopicRank
    assert LegacyPositionRank is PositionRank
    assert LegacyMultipartiteRank is MultipartiteRank
    assert TopicHeuristic is not None


def test_base_extractor_and_all_five_subclasses_with_plotting_methods(
    sample_sentences: list[Sentence],
) -> None:
    """Verify all 5 extractors, filtering, and `.plot_*()` methods."""
    container = _make_fake_container(sample_sentences)
    with override_dependencies(container):
        assert download_resources(force=True) == Path("/tmp/pos_tagger.model")
        assert clear_resources() == [Path("/tmp/pos_tagger.model")]

        # Base Extractor methods directly.
        base = Extractor(valid_pos_tags={"NOUN", "ADJ"})
        assert base.valid_pos_tags == {"NOUN", "ADJ"}
        base.load_text("متن فارسی", word_normalization_method="stemming")
        base.add_candidate(["هوش", "مصنوعی"], 0, ["NOUN", "ADJ"], ["هوش", "مصنوعی"])
        assert "هوش مصنوعی" in base.candidates

        base.select_candidates_with_longest_sequences(
            key=lambda sentence: sentence.pos_tags,
            valid_values={"NOUN", "ADJ"},
        )
        assert len(base.candidates) > 0
        base.select_candidates_with_longest_pos_sequences()
        assert len(base.candidates) > 0
        base.select_candidates_with_longest_keyword_sequences({"پردازش", "زبان"})
        assert len(base.candidates) > 0
        base.select_candidates_with_grammar()
        assert len(base.candidates) > 0
        base.filter_candidates(maximum_length=3)
        for cand in base.candidates.values():
            cand.weight = 0.5
        assert len(base.get_n_best(n=2, remove_redundants=True, normalized=True)) > 0
        assert isinstance(base.to_result(), ExtractionResult)
        assert base.plot_keyphrases() == "bar"
        assert base.plot_positions() == "pos"
        assert base.plot_highlights() == "hl"

        with pytest.raises(PlotError):
            base.plot_graph()

        # Redundant keyphrase check.
        base.candidates = {}
        c1 = Candidate()
        c1.add_occurrence(["پردازش", "زبان"], 0, ["NOUN", "NOUN"], ["پردازش", "زبان"])
        c1.weight = 1.0
        c2 = Candidate()
        c2.add_occurrence(["پردازش"], 3, ["NOUN"], ["پردازش"])
        c2.weight = 0.5
        base.candidates = {"پردازش زبان": c1, "پردازش": c2}
        assert base.is_redundant("پردازش", ["پردازش زبان"]) is True
        assert base.is_redundant("پردازش زبان", ["پردازش"]) is False

        # TextRank.
        tr = TextRank()
        tr.load_text("متن فارسی")
        tr.select_candidates()
        tr.weight_candidates(window_size=2, top_t_percent=0.5, normalize_weights=True)
        assert len(tr.get_n_best(n=3)) > 0
        assert tr.plot_graph() == "graph"

        # SingleRank.
        sr = SingleRank()
        sr.load_text("متن فارسی")
        sr.select_candidates()
        sr.weight_candidates(window_size=5, normalize_weights=True)
        assert len(sr.get_n_best(n=3)) > 0
        assert sr.plot_graph() == "graph"

        # TopicRank.
        topic = TopicRank()
        topic.load_text("متن فارسی")
        topic.select_candidates()
        topic.weight_candidates(topic_heuristic="frequent")
        assert len(topic.get_n_best(n=3)) > 0
        assert topic.plot_topics() == "topics"
        assert topic.plot_graph() == "graph"

        # PositionRank (default and custom valid_pos_tags).
        pr_custom = PositionRank(valid_pos_tags={"NOUN"})
        assert pr_custom.valid_pos_tags == {"NOUN"}
        pr = PositionRank()
        pr.load_text("متن فارسی")
        pr.select_candidates(maximum_length=3)
        pr.weight_candidates(window_size=5, normalize_weights=True)
        assert len(pr.get_n_best(n=3)) > 0
        assert pr.plot_positions() == "pos"

        # MultipartiteRank.
        mp = MultipartiteRank()
        mp.load_text("متن فارسی")
        mp.select_candidates()
        mp.weight_candidates(alpha=1.1)
        assert len(mp.get_n_best(n=3)) > 0
        assert mp.plot_topics() == "topics"
        assert mp.plot_graph() == "graph"

        # High-level facade helpers (with and without explicit stopwords).
        quick = extract_keyphrases(
            "متن فارسی",
            model="topic_rank",
            top_n=3,
            stopwords={"و"},
        )
        assert quick.model_name == "topic_rank"
        comparison = compare_models("متن فارسی", top_n=3, stopwords={"و"})
        assert set(comparison.results.keys()) == {
            "text_rank",
            "single_rank",
            "topic_rank",
            "position_rank",
            "multipartite_rank",
        }


def test_extractor_real_plot_smoke(
    sample_sentences: list[Sentence],
    tmp_path: Path,
) -> None:
    """Verify `MultipartiteRank.plot_keyphrases` renders a Matplotlib plot."""
    container = _make_fake_container(sample_sentences, real_plotter=True)
    with override_dependencies(container):
        mp = MultipartiteRank()
        mp.load_text("متن فارسی")
        mp.select_candidates()
        mp.weight_candidates()
        fig = mp.plot_keyphrases(output_path=tmp_path / "mp.png")
        assert isinstance(fig, matplotlib.figure.Figure)
        assert (tmp_path / "mp.png").is_file()
        plt.close(fig)

        with pytest.raises(InvalidParameterError):
            extract_keyphrases("متن فارسی", model="bad_model")  # type: ignore[arg-type]
