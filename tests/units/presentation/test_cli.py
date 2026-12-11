"""Unit tests for the modern Typer CLI in `perke.presentation.cli`."""

import json
import runpy
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.cli import app as legacy_cli_app
from perke.di import DIContainer, override_dependencies, register_handlers
from perke.domain.exceptions import ResourceNotFoundError
from perke.domain.models import Sentence
from perke.presentation.cli import app, main
from perke.version import __version__

runner = CliRunner()


def _make_cli_container(
    sentences: list[Sentence],
    *,
    removed_paths: list[Path] | None = None,
    download_error: Exception | None = None,
    preprocess_error: Exception | None = None,
) -> DIContainer:
    """Build an isolated DI container for fast CLI unit tests."""
    resource_manager = MagicMock(spec=IResourceManager)
    if download_error is not None:
        resource_manager.download_resources.side_effect = download_error
    else:
        resource_manager.download_resources.return_value = Path("/tmp/pos_tagger.model")
    resource_manager.clear_resources.return_value = (
        removed_paths if removed_paths is not None else [Path("/tmp/pos_tagger.model")]
    )

    preprocessor = MagicMock(spec=ITextPreprocessor)
    if preprocess_error is not None:
        preprocessor.preprocess.side_effect = preprocess_error
    else:
        preprocessor.preprocess.return_value = sentences
    preprocessor.get_default_stopwords.return_value = frozenset({"در", "و"})

    chunker = MagicMock(spec=IGrammarChunker)
    chunker.chunk_sentences.return_value = [
        [(0, 2), (4, 5)],
        [(0, 1), (3, 5)],
        [(0, 1), (3, 5)],
    ]

    plotter = MagicMock(spec=IKeyphrasePlotter)
    fake_fig = MagicMock()
    plotter.render_keyphrase_bar.return_value = fake_fig
    plotter.render_graph_network.return_value = fake_fig
    plotter.render_topic_clusters.return_value = fake_fig
    plotter.render_position_distribution.return_value = fake_fig
    plotter.render_model_comparison.return_value = fake_fig
    plotter.render_text_highlights.return_value = fake_fig

    return DIContainer(
        mediator=register_handlers(Mediator()),
        resource_manager=resource_manager,
        text_preprocessor=preprocessor,
        grammar_chunker=chunker,
        keyphrase_plotter=plotter,
    )


def test_cli_version_demo_and_resource_commands(
    sample_sentences: list[Sentence],
    tmp_path: Path,
) -> None:
    """Verify `--version`, `demo`, `download`, and `clear` commands."""
    assert legacy_cli_app is app

    version_result = runner.invoke(app, ["--version"])
    assert version_result.exit_code == 0
    assert __version__ in version_result.output

    container = _make_cli_container(sample_sentences)
    with override_dependencies(container):
        assert runner.invoke(app, ["demo"]).exit_code == 0
        assert (
            runner.invoke(
                app,
                ["demo", "--output-dir", str(tmp_path / "demo_out"), "--theme", "dark"],
            ).exit_code
            == 0
        )

        dl_res = runner.invoke(app, ["download", "--force"])
        assert dl_res.exit_code == 0
        assert "pos_tagger.model" in dl_res.output

        clr_res = runner.invoke(app, ["clear"])
        assert clr_res.exit_code == 0
        assert "Removed" in clr_res.output

    # Empty cache clear branch and download error branch.
    empty_container = _make_cli_container(
        sample_sentences,
        removed_paths=[],
        download_error=ResourceNotFoundError("network down"),
    )
    with override_dependencies(empty_container):
        clr_empty = runner.invoke(app, ["clear"])
        assert clr_empty.exit_code == 0
        assert "No cached" in clr_empty.output

        dl_fail = runner.invoke(app, ["download"])
        assert dl_fail.exit_code == 1
        assert "network down" in dl_fail.output


def test_cli_extract_and_compare_table_json_plots_and_errors(
    sample_sentences: list[Sentence],
    tmp_path: Path,
) -> None:
    """Verify `extract` and `compare` table, JSON, plot, and error paths."""
    sample_file = tmp_path / "doc.txt"
    sample_file.write_text("پردازش زبان طبیعی", encoding="utf-8")
    container = _make_cli_container(sample_sentences)

    with override_dependencies(container):
        ext_table = runner.invoke(
            app,
            [
                "extract",
                str(sample_file),
                "--model",
                "multipartite_rank",
                "--top-n",
                "3",
                "--normalization",
                "none",
                "--plot-out",
                str(tmp_path / "ext.png"),
            ],
        )
        assert ext_table.exit_code == 0
        assert "Saved plot" in ext_table.output

        ext_no_plot = runner.invoke(
            app,
            ["extract", str(sample_file), "--model", "text_rank", "--top-n", "2"],
        )
        assert ext_no_plot.exit_code == 0

        ext_json = runner.invoke(
            app,
            ["extract", "متن فارسی", "--model", "text_rank", "--top-n", "2", "--json"],
        )
        assert ext_json.exit_code == 0
        payload = json.loads(ext_json.output)
        assert payload["model"] == "text_rank"
        assert len(payload["keyphrases"]) > 0

        assert (
            runner.invoke(app, ["extract", "متن", "--model", "invalid"]).exit_code != 0
        )
        assert (
            runner.invoke(
                app, ["extract", "متن", "--normalization", "invalid"]
            ).exit_code
            != 0
        )
        assert (
            runner.invoke(
                app,
                [
                    "extract",
                    "متن",
                    "--plot-out",
                    str(tmp_path / "x.png"),
                    "--plot-kind",
                    "comparison",
                ],
            ).exit_code
            != 0
        )

        cmp_table = runner.invoke(
            app,
            [
                "compare",
                "متن فارسی",
                "--top-n",
                "3",
                "--plot-out",
                str(tmp_path / "cmp.png"),
            ],
        )
        assert cmp_table.exit_code == 0
        assert "Saved comparison" in cmp_table.output

        cmp_no_plot = runner.invoke(app, ["compare", "متن فارسی", "--top-n", "3"])
        assert cmp_no_plot.exit_code == 0

        cmp_json = runner.invoke(
            app,
            ["compare", "متن فارسی", "--models", "text_rank,topic_rank", "--json"],
        )
        assert cmp_json.exit_code == 0
        cmp_payload = json.loads(cmp_json.output)
        assert set(cmp_payload.keys()) == {"text_rank", "topic_rank"}

        assert (
            runner.invoke(app, ["compare", "متن فارسی", "--models", "nope"]).exit_code
            != 0
        )

    # Domain errors propagate cleanly as exit code 1.
    error_container = _make_cli_container(
        sample_sentences,
        preprocess_error=ResourceNotFoundError("tagger missing"),
    )
    with override_dependencies(error_container):
        assert runner.invoke(app, ["extract", "متن"]).exit_code == 1
        assert runner.invoke(app, ["compare", "متن"]).exit_code == 1
        assert (
            runner.invoke(
                app, ["plot", "متن", "--output", str(tmp_path / "p.png")]
            ).exit_code
            == 1
        )


def test_cli_plot_all_six_kinds_and_invalid_inputs(
    sample_sentences: list[Sentence],
    tmp_path: Path,
) -> None:
    """Verify `perke plot` handles all 6 kinds and validates arguments."""
    container = _make_cli_container(sample_sentences)

    with override_dependencies(container):
        for kind in (
            "keyphrases",
            "graph",
            "topics",
            "positions",
            "comparison",
            "highlights",
        ):
            out = tmp_path / f"{kind}.png"
            result = runner.invoke(
                app,
                [
                    "plot",
                    "متن فارسی",
                    "--kind",
                    kind,
                    "--model",
                    "multipartite_rank",
                    "--theme",
                    "dark",
                    "--output",
                    str(out),
                ],
            )
            assert result.exit_code == 0
            assert "Saved" in result.output

        assert runner.invoke(app, ["plot", "متن", "--kind", "bad"]).exit_code != 0
        assert runner.invoke(app, ["plot", "متن", "--theme", "neon"]).exit_code != 0
        assert runner.invoke(app, ["plot", "متن", "--model", "bad"]).exit_code != 0


def test_cli_main_and_module_entrypoint() -> None:
    """Verify `main()` and `python -m perke` delegate to `app()`."""
    with patch("perke.presentation.cli.app") as mock_app:
        main()
        mock_app.assert_called_once_with()

    with patch("perke.presentation.cli.main") as mock_main:
        runpy.run_module("perke", run_name="__main__")
        mock_main.assert_called_once_with()
