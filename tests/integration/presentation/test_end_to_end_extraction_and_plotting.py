"""Integration tests for Persian keyphrase extraction and RTL plotting."""

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pytest
from typer.testing import CliRunner

from perke import (
    MultipartiteRank,
    PlotStyle,
    PositionRank,
    SingleRank,
    TextRank,
    TopicRank,
    compare_models,
    extract_keyphrases,
    plot_graph,
    plot_keyphrases,
    plot_model_comparison,
    plot_positions,
    plot_text_highlights,
    plot_topics,
)
from perke.presentation.cli import app

matplotlib.use("Agg")
runner = CliRunner()

PERSIAN_ARTICLE = (
    "پردازش زبان‌های طبیعی یکی از زیرشاخه‌های بااهمیت در حوزه علوم رایانه و هوش مصنوعی"
    " است که به تعامل بین رایانه و زبان‌های طبیعی انسانی می‌پردازد. استخراج کلیدواژه"
    " یکی از وظایف بنیادین در بازیابی اطلاعات، خلاصه‌سازی خودکار متن و تحلیل اسناد"
    " فارسی محسوب می‌شود. الگوریتم‌های گراف‌محور مانند تکست‌رنک، سینگل‌رنک، تاپیک‌رنک،"
    " پوزیشن‌رنک و مالتی‌پارتایت‌رنک با تحلیل هم‌رخدادی واژگان و خوشه‌بندی موضوعی،"
    " کلیدواژه‌های مهم اسناد فارسی را استخراج می‌کنند. کاربردهای پردازش زبان طبیعی شامل"
    " ترجمه ماشینی، سیستم‌های پرسش و پاسخ و جستجوی معنایی در متن فارسی است."
)


@pytest.mark.usefixtures("warm_hazm_session")
@pytest.mark.parametrize(
    ("extractor_cls", "universal_pos_tags"),
    [
        (TextRank, True),
        (SingleRank, True),
        (TopicRank, True),
        (PositionRank, False),
        (MultipartiteRank, True),
    ],
)
def test_classic_extractor_on_example_persian_article(
    example_article_path: Path,
    extractor_cls: type[Any],
    universal_pos_tags: bool,
) -> None:
    """Verify each classic extractor ranks Persian keyphrases on text."""
    extractor = extractor_cls()
    extractor.load_text(
        str(example_article_path),
        word_normalization_method="stemming",
        universal_pos_tags=universal_pos_tags,
    )
    extractor.select_candidates()
    extractor.weight_candidates()
    best = extractor.get_n_best(n=5)
    assert len(best) == 5
    assert all(isinstance(phrase, str) and len(phrase) > 0 for phrase, _ in best)
    weights = [weight for _, weight in best]
    assert weights == sorted(weights, reverse=True)


@pytest.mark.usefixtures("warm_hazm_session")
@pytest.mark.parametrize("model", ["topic_rank", "multipartite_rank"])
def test_topic_models_keep_half_space_candidates(model: str) -> None:
    """Verify ZWNJ-joined nouns are not dropped before topic ranking."""
    result = extract_keyphrases("کتاب‌ها و دانش", model=model, top_n=2)

    assert {phrase for phrase, _ in result.keyphrases} == {"کتاب‌ها", "دانش"}


@pytest.mark.usefixtures("warm_hazm_session")
def test_high_level_comparison_and_all_six_persian_rtl_plots(tmp_path: Path) -> None:
    """Verify `extract_keyphrases`, `compare_models`, and all 6 RTL plots."""
    result = extract_keyphrases(PERSIAN_ARTICLE, model="multipartite_rank", top_n=6)
    comparison = compare_models(PERSIAN_ARTICLE, top_n=5)
    fast_style = PlotStyle(theme="light", dpi=96)

    outputs = [
        (
            plot_keyphrases(
                result, output_path=tmp_path / "keyphrases.png", style=fast_style
            ),
            tmp_path / "keyphrases.png",
        ),
        (
            plot_graph(result, output_path=tmp_path / "graph.png", style=fast_style),
            tmp_path / "graph.png",
        ),
        (
            plot_graph(
                comparison.results["topic_rank"],
                max_nodes=14,
                max_edges=18,
                show_topic_members=True,
                output_path=tmp_path / "topic_graph.png",
                style=fast_style,
            ),
            tmp_path / "topic_graph.png",
        ),
        (
            plot_graph(
                comparison.results["position_rank"],
                max_nodes=12,
                output_path=tmp_path / "position_graph.png",
                style=fast_style,
            ),
            tmp_path / "position_graph.png",
        ),
        (
            plot_topics(result, output_path=tmp_path / "topics.png", style=fast_style),
            tmp_path / "topics.png",
        ),
        (
            plot_positions(
                result, output_path=tmp_path / "positions.png", style=fast_style
            ),
            tmp_path / "positions.png",
        ),
        (
            plot_model_comparison(
                comparison, output_path=tmp_path / "comparison.png", style=fast_style
            ),
            tmp_path / "comparison.png",
        ),
        (
            plot_text_highlights(
                result, output_path=tmp_path / "highlights.png", style=fast_style
            ),
            tmp_path / "highlights.png",
        ),
    ]
    for fig, path in outputs:
        assert path.is_file()
        assert path.stat().st_size > 3_000
        plt.close(fig)


@pytest.mark.usefixtures("warm_hazm_session")
def test_cli_extract_and_plot_end_to_end(tmp_path: Path) -> None:
    """Verify `perke extract` and `perke plot` end-to-end on Persian text."""
    article_file = tmp_path / "persian.txt"
    article_file.write_text(PERSIAN_ARTICLE, encoding="utf-8")
    out_png = tmp_path / "cli_bar.png"

    ext_res = runner.invoke(
        app,
        ["extract", str(article_file), "--model", "topic_rank", "--top-n", "5"],
    )
    assert ext_res.exit_code == 0

    plot_res = runner.invoke(
        app,
        [
            "plot",
            str(article_file),
            "--kind",
            "keyphrases",
            "--model",
            "multipartite_rank",
            "--output",
            str(out_png),
        ],
    )
    assert plot_res.exit_code == 0
    assert out_png.is_file()
    assert out_png.stat().st_size > 3_000
