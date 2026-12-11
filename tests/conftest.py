"""Shared pytest configuration, fixtures, auto-markers, and time budget."""

import os
import time
from pathlib import Path
from typing import Any

import pytest

from perke.di import ensure_configured, get_default_container
from perke.domain.models import (
    Candidate,
    ExtractionResult,
    ModelComparisonResult,
    Sentence,
)
from perke.domain.ranking_domain_service import (
    rank_multipartite_rank,
    rank_position_rank,
    rank_single_rank,
    rank_text_rank,
    rank_topic_rank,
)
from perke.domain.types import DEFAULT_VALID_POS_TAGS

TEST_BUDGET_SECONDS = float(os.getenv("TEST_BUDGET_SECONDS", "4"))
_TESTS_ROOT = Path(__file__).resolve().parent
_INTEGRATION_ROOT = _TESTS_ROOT / "integration"
_SUITE_WIDE_SCOPES = frozenset({"session", "package"})
_TEST_DURATIONS: dict[str, float] = {}
_SHARED_SETUP: dict[str, float] = {}
_RUNNING: dict[str, Any] = {"nodeid": "", "depth": 0}

SAMPLE_PERSIAN_TEXT = (
    "پردازش زبان طبیعی شاخه‌ای مهم از هوش مصنوعی است که به تعامل میان رایانه و زبان"
    " انسان می‌پردازد. استخراج کلیدواژه یکی از وظایف بنیادین در پردازش زبان فارسی،"
    " بازیابی اطلاعات و خلاصه‌سازی متن است. الگوریتم‌های گراف‌محور مانند تکست‌رنک و"
    " تاپیک‌رنک کلیدواژه‌های اسناد فارسی را استخراج می‌کنند."
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register `--enforce-test-budget` CLI option."""
    parser.addoption(
        "--enforce-test-budget",
        action="store_true",
        default=False,
        help=(
            "Fail the run if any test takes longer than "
            f"{TEST_BUDGET_SECONDS:g}s without an @pytest.mark.slow."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register `integration` and `slow` pytest markers."""
    config.addinivalue_line(
        "markers",
        "integration: tests exercising multiple components end-to-end "
        "(applied automatically to tests under tests/integration/).",
    )
    config.addinivalue_line(
        "markers",
        f"slow(reason): test excused from the {TEST_BUDGET_SECONDS:g}s budget.",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Auto-apply `@pytest.mark.integration` to `tests/integration/`."""
    for item in items:
        item_path = Path(str(item.path)).resolve()
        if item_path.is_relative_to(_INTEGRATION_ROOT):
            item.add_marker(pytest.mark.integration)


def pytest_runtest_logstart(
    nodeid: str,
    location: tuple[str, int | None, str],
) -> None:
    """Track the currently running test node ID."""
    del location
    _RUNNING["nodeid"] = nodeid


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[Any],
    request: pytest.FixtureRequest,
) -> Any:
    """Track setup time spent inside session/package fixtures."""
    del request
    outermost = fixturedef.scope in _SUITE_WIDE_SCOPES and not _RUNNING["depth"]
    if outermost:
        _RUNNING["depth"] = 1
    started = time.perf_counter()
    try:
        return (yield)
    finally:
        if outermost:
            _RUNNING["depth"] = 0
            nodeid = _RUNNING["nodeid"]
            _SHARED_SETUP[nodeid] = _SHARED_SETUP.get(nodeid, 0.0) + (
                time.perf_counter() - started
            )


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Accumulate test duration for budget reporting."""
    if "slow" in report.keywords:
        return
    _TEST_DURATIONS[report.nodeid] = (
        _TEST_DURATIONS.get(report.nodeid, 0.0) + report.duration
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Report and optionally enforce per-test duration budgets."""
    del exitstatus
    over = sorted(
        (
            (duration - _SHARED_SETUP.get(nodeid, 0.0), nodeid)
            for nodeid, duration in _TEST_DURATIONS.items()
            if duration - _SHARED_SETUP.get(nodeid, 0.0) > TEST_BUDGET_SECONDS
        ),
        reverse=True,
    )
    _TEST_DURATIONS.clear()
    _SHARED_SETUP.clear()
    if not over:
        return

    enforcing = session.config.getoption("--enforce-test-budget")
    reporter = session.config.pluginmanager.getplugin("terminalreporter")
    if reporter is not None:
        reporter.write_sep(
            "=",
            f"{len(over)} test(s) over the {TEST_BUDGET_SECONDS:g}s budget",
            red=enforcing,
            yellow=not enforcing,
        )
        for duration, nodeid in over:
            reporter.write_line(f"{duration:8.2f}s  {nodeid}")
        reporter.write_line(
            "Make them faster, or mark one @pytest.mark.slow('why') to accept the cost."
        )
    if enforcing:
        session.exitstatus = 1


@pytest.fixture(scope="session")
def example_article_path() -> Path:
    """Return the path to the canonical Persian example article."""
    return Path(__file__).resolve().parent.parent / "examples" / "input.txt"


@pytest.fixture(scope="session")
def example_article_text(example_article_path: Path) -> str:
    """Return the UTF-8 contents of `examples/input.txt`."""
    return example_article_path.read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def warm_hazm_session() -> None:
    """Warm up Hazm POS taggers once per session for fast integration runs."""
    ensure_configured()
    container = get_default_container()
    container.text_preprocessor.preprocess(
        SAMPLE_PERSIAN_TEXT,
        normalization_method="stemming",
        universal_pos_tags=True,
    )
    container.text_preprocessor.preprocess(
        SAMPLE_PERSIAN_TEXT,
        normalization_method="stemming",
        universal_pos_tags=False,
    )


@pytest.fixture
def sample_sentences() -> list[Sentence]:
    """Return synthetic Persian domain sentences for fast pure unit tests."""
    return [
        Sentence(
            words=["پردازش", "زبان", "طبیعی", "شاخه", "هوش", "مصنوعی", "است", "."],
            pos_tags=["NOUN", "NOUN", "ADJ", "NOUN", "NOUN", "ADJ", "VERB", "PUNCT"],
            normalized_words=[
                "پردازش",
                "زبان",
                "طبیعی",
                "شاخه",
                "هوش",
                "مصنوعی",
                "اس",
                ".",
            ],
        ),
        Sentence(
            words=[
                "استخراج",
                "کلیدواژه",
                "در",
                "پردازش",
                "زبان",
                "فارسی",
                "مهم",
                "است",
                ".",
            ],
            pos_tags=[
                "NOUN",
                "NOUN",
                "ADP",
                "NOUN",
                "NOUN",
                "ADJ",
                "ADJ",
                "VERB",
                "PUNCT",
            ],
            normalized_words=[
                "استخراج",
                "کلیدواژه",
                "در",
                "پردازش",
                "زبان",
                "فارس",
                "مه",
                "اس",
                ".",
            ],
        ),
        Sentence(
            words=[
                "هوش",
                "مصنوعی",
                "و",
                "رایانه",
                "کلیدواژه",
                "متن",
                "تولید",
                "می‌کند",
                ".",
            ],
            pos_tags=[
                "NOUN",
                "ADJ",
                "CCONJ",
                "NOUN",
                "NOUN",
                "NOUN",
                "NOUN",
                "VERB",
                "PUNCT",
            ],
            normalized_words=[
                "هوش",
                "مصنوعی",
                "و",
                "رایانه",
                "کلیدواژه",
                "متن",
                "تولید",
                "می‌کند",
                ".",
            ],
        ),
    ]


@pytest.fixture
def sample_candidates() -> dict[str, Candidate]:
    """Return a clean candidate mapping aligned with `sample_sentences`."""
    candidates: dict[str, Candidate] = {}
    entries = [
        (
            ["پردازش", "زبان", "طبیعی"],
            0,
            ["NOUN", "NOUN", "ADJ"],
            ["پردازش", "زبان", "طبیعی"],
        ),
        (["هوش", "مصنوعی"], 4, ["NOUN", "ADJ"], ["هوش", "مصنوعی"]),
        (["استخراج", "کلیدواژه"], 8, ["NOUN", "NOUN"], ["استخراج", "کلیدواژه"]),
        (
            ["پردازش", "زبان", "فارسی"],
            11,
            ["NOUN", "NOUN", "ADJ"],
            ["پردازش", "زبان", "فارس"],
        ),
        (["هوش", "مصنوعی"], 17, ["NOUN", "ADJ"], ["هوش", "مصنوعی"]),
        (
            ["رایانه", "کلیدواژه", "متن"],
            20,
            ["NOUN", "NOUN", "NOUN"],
            ["رایانه", "کلیدواژه", "متن"],
        ),
    ]
    for words, offset, tags, norm in entries:
        key = " ".join(norm)
        if key not in candidates:
            candidates[key] = Candidate()
        candidates[key].add_occurrence(words, offset, tags, norm)
    return candidates


@pytest.fixture
def sample_extraction_result(
    sample_sentences: list[Sentence],
    sample_candidates: dict[str, Candidate],
) -> ExtractionResult:
    """Return a populated MultipartiteRank `ExtractionResult` fixture."""
    graph, topics, topic_ids, weighted = rank_multipartite_rank(
        candidates=sample_candidates,
        threshold=0.74,
        metric="jaccard",
        linkage_method="average",
        alpha=1.1,
    )
    ordered = sorted(
        ((cand.surface_form, cand.weight) for cand in weighted.values()),
        key=lambda item: item[1],
        reverse=True,
    )
    return ExtractionResult(
        model_name="multipartite_rank",
        keyphrases=ordered,
        candidates=weighted,
        sentences=sample_sentences,
        graph=graph,
        topics=topics,
        topic_ids=topic_ids,
    )


@pytest.fixture
def sample_comparison_result(
    sample_sentences: list[Sentence],
    sample_candidates: dict[str, Candidate],
) -> ModelComparisonResult:
    """Return a populated multi-model `ModelComparisonResult` fixture."""

    def _clone_candidates() -> dict[str, Candidate]:
        cloned: dict[str, Candidate] = {}
        for key, cand in sample_candidates.items():
            cloned[key] = Candidate(
                all_words=[list(words) for words in cand.all_words],
                offsets=list(cand.offsets),
                all_pos_tags=[list(tags) for tags in cand.all_pos_tags],
                normalized_words=list(cand.normalized_words),
            )
        return cloned

    tr_graph, tr_cands = rank_text_rank(
        sample_sentences,
        _clone_candidates(),
        DEFAULT_VALID_POS_TAGS,
    )
    sr_graph, sr_cands = rank_single_rank(
        sample_sentences,
        _clone_candidates(),
        DEFAULT_VALID_POS_TAGS,
    )
    top_graph, top_topics, top_cands = rank_topic_rank(_clone_candidates())
    pr_graph, pr_pos, pr_cands = rank_position_rank(
        sample_sentences,
        _clone_candidates(),
        DEFAULT_VALID_POS_TAGS,
    )
    mp_graph, mp_topics, mp_topic_ids, mp_cands = rank_multipartite_rank(
        _clone_candidates()
    )

    def _top(cands: dict[str, Candidate]) -> list[tuple[str, float]]:
        return sorted(
            ((cand.surface_form, cand.weight) for cand in cands.values()),
            key=lambda item: item[1],
            reverse=True,
        )

    return ModelComparisonResult(
        results={
            "text_rank": ExtractionResult(
                "text_rank", _top(tr_cands), tr_cands, sample_sentences, tr_graph
            ),
            "single_rank": ExtractionResult(
                "single_rank", _top(sr_cands), sr_cands, sample_sentences, sr_graph
            ),
            "topic_rank": ExtractionResult(
                "topic_rank",
                _top(top_cands),
                top_cands,
                sample_sentences,
                top_graph,
                topics=top_topics,
            ),
            "position_rank": ExtractionResult(
                "position_rank",
                _top(pr_cands),
                pr_cands,
                sample_sentences,
                pr_graph,
                positions=pr_pos,
            ),
            "multipartite_rank": ExtractionResult(
                "multipartite_rank",
                _top(mp_cands),
                mp_cands,
                sample_sentences,
                mp_graph,
                topics=mp_topics,
                topic_ids=mp_topic_ids,
            ),
        },
        top_n=5,
    )
