"""Build and deploy the static Hugging Face Space explorer for perke."""

import gc
import html
import io
import json
import os
import shutil
import time
from pathlib import Path
from typing import Annotated, Any, cast

import matplotlib
import typer
from huggingface_hub import HfApi
from matplotlib import font_manager
from matplotlib.figure import Figure
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import perke  # noqa: E402
from perke.domain.exceptions import PlotError  # noqa: E402
from perke.domain.types import (  # noqa: E402
    MODEL_DISPLAY_NAMES,
    ModelName,
    PlotTheme,
)

SPACE_SRC_DIR = Path(__file__).resolve().parent
DEMO_DIR = SPACE_SRC_DIR.parent
REPO_ROOT = DEMO_DIR.parent
FONTS_SRC_DIR = DEMO_DIR / "fonts"
SOCIAL_PREVIEW_SRC = REPO_ROOT / "docs" / "assets" / "social-preview.png"
STATIC_FILES = ("README.md", "index.html", "styles.css", "app.js")
PLOT_THEMES: tuple[PlotTheme, PlotTheme] = ("light", "dark")

PLOT_DPI = 150
TOP_N = 8
MAX_NODES = 18

MODELS: list[dict[str, str]] = [
    {
        "key": "multipartite_rank",
        "label": "MultipartiteRank",
        "family": "Topic-weighted multipartite graph",
    },
    {
        "key": "topic_rank",
        "label": "TopicRank",
        "family": "Hierarchical topic-cluster graph",
    },
    {
        "key": "position_rank",
        "label": "PositionRank",
        "family": "Position-biased word graph",
    },
    {
        "key": "single_rank",
        "label": "SingleRank",
        "family": "Weighted co-occurrence graph",
    },
    {
        "key": "text_rank",
        "label": "TextRank",
        "family": "Classic co-occurrence PageRank",
    },
]

EXAMPLES: list[dict[str, Any]] = [
    {
        "key": "nlp",
        "label": "پردازش زبان طبیعی · NLP",
        "short_label": "پردازش زبان طبیعی",
        "tag": "NLP",
        "default_model": "multipartite_rank",
        "text": (
            "پردازش زبان‌های طبیعی یکی از زیرشاخه‌های بااهمیت در حوزهٔ گستردهٔ"
            " علوم رایانه، هوش مصنوعی، که به تعامل بین کامپیوتر و زبان‌های"
            " (طبیعی) انسانی می‌پردازد؛ بنابراین پردازش زبان‌های طبیعی بر"
            " ارتباط انسان و رایانه، متمرکز است. پس چالش اصلی و عمده در این"
            " زمینه درک زبان طبیعی و ماشینی‌کردن فرایند درک و برداشت مفاهیم"
            " بیان‌شده با یک زبان طبیعیِ انسانی است. به تعریف دقیق‌تر، پردازش"
            " زبان‌های طبیعی عبارت است از استفاده از رایانه برای پردازش زبان"
            " گفتاری و زبان نوشتاری. بدین معنی که رایانه‌ها را قادر سازیم که"
            " گفتار یا نوشتار تولید شده در قالب و ساختار یک زبان طبیعی را تحلیل"
            " و درک نموده یا آن را تولید نمایند. در این صورت، با استفاده از آن"
            " می‌توان به ترجمهٔ زبان‌ها پرداخت، از صفحات وب و بانک‌های اطلاعاتیِ"
            " نوشتاری جهت پاسخ‌دادن به پرسش‌ها استفاده کرد، یا با دستگاه‌ها،"
            " مثلاً برای مشورت‌گرفتن به گفت‌وگو پرداخت. این‌ها تنها مثال‌هایی"
            " از کاربردهای متنوع پردازش زبان‌های طبیعی هستند. هدف اصلی در"
            " پردازش زبان طبیعی، ایجاد تئوری‌هایی محاسباتی از زبان، با استفاده"
            " از الگوریتم‌ها و ساختارهای داده‌ای موجود در علوم رایانه است."
            " بدیهی است که در راستای تحقق این هدف، نیاز به دانشی وسیع از زبان"
            " است و علاوه بر محققان علوم رایانه، نیاز به دانش زبان‌شناسان نیز"
            " در این حوزه می‌باشد. با پردازش اطلاعات زبانی می‌توان آمار مورد"
            " نیاز برای کار با زبان طبیعی را استخراج کرد. کاربردهای پردازش"
            " زبان طبیعی به دو دسته کلی قابل تقسیم است: کاربردهای نوشتاری و"
            " کاربردهای گفتاری. از کاربردهای نوشتاری آن می‌توان به استخراج"
            " اطلاعاتی خاص از یک متن، ترجمه یک متن به زبانی دیگر یا یافتن"
            " مستنداتی خاص در یک پایگاه داده نوشتاری (مثلاً یافتن کتاب‌های"
            " مرتبط به هم در یک کتابخانه) اشاره کرد. نمونه‌هایی از کاربردهای"
            " گفتاری پردازش زبان عبارتند از: سیستم‌های پرسش و پاسخ انسان با"
            " رایانه، سرویس‌های اتوماتیک ارتباط با مشتری از طریق تلفن،"
            " سیستم‌های آموزش به فراگیران یا سیستم‌های کنترلی توسط صدا. در"
            " سالهای اخیر این حوزه تحقیقاتی توجه دانشمندان را به خود جلب"
            " کرده‌است و تحقیقات قابل ملاحظه‌ای در این زمینه صورت گرفته است."
        ),
    },
    {
        "key": "architecture",
        "label": "معماری ایرانی · Architecture",
        "short_label": "معماری ایرانی",
        "tag": "Architecture",
        "default_model": "topic_rank",
        "text": (
            "معماری ایرانی یکی از غنی‌ترین سنت‌های هنر و مهندسی در جهان است که"
            " در طول هزاران سال از دورهٔ هخامنشیان تا دوران صفویه و معاصر تحول"
            " یافته است. در تخت جمشید، ستون‌های سنگی بلند، نقش‌برجسته‌های دقیق"
            " و سیستم پیشرفتهٔ هدایت آب نشان‌دهندهٔ مهارت مهندسی ایران باستان"
            " در طراحی فضاهای تشریفاتی است. در دورهٔ اسلامی و به‌ویژه در شهر"
            " اصفهان، معماری ایرانی به اوج هماهنگی میان هندسه، نور و تزئینات"
            " رسید. میدان نقش جهان، مسجد شیخ لطف‌الله و مسجد امام نمونه‌های"
            " برجسته‌ای از کاربرد گنبدهای دوپوسته، مقرنس‌کاری، کاشی‌کاری معرق"
            " و هفت‌رنگ و ایوان‌های قرینه هستند. طراحی حیاط مرکزی، بادگیرها و"
            " قنات‌ها در شهرهای کویری مانند یزد و کاشان نیز الگویی درخشان از"
            " معماری پایدار و سازگار با اقلیم خشک به شمار می‌رود. معماران"
            " ایرانی با بهره‌گیری از مصالح بومی مانند خشت و آجر و تنظیم دقیق"
            " زاویهٔ تابش خورشید، آسایش حرارتی طبیعی را بدون مصرف انرژی فسیلی"
            " فراهم می‌کردند. امروزه بسیاری از پژوهشگران شهرسازی و معماری"
            " پایدار در سراسر جهان به مطالعهٔ اصول اقلیمی، تناسبات هندسی و"
            " مصالح سنتی معماری ایرانی برای طراحی ساختمان‌های کم‌مصرف و سازگار"
            " با محیط زیست روی آورده‌اند."
        ),
    },
    {
        "key": "energy",
        "label": "انرژی‌های تجدیدپذیر · Energy",
        "short_label": "انرژی‌های تجدیدپذیر",
        "tag": "Energy",
        "default_model": "position_rank",
        "text": (
            "گذار به انرژی‌های تجدیدپذیر یکی از مهم‌ترین تحولات اقتصادی و صنعتی"
            " قرن بیست‌ویکم است. کاهش شدید هزینهٔ ساخت پنل‌های خورشیدی و"
            " توربین‌های بادی باعث شده تولید برق پاک در بسیاری از مناطق جهان از"
            " نیروگاه‌های زغال‌سنگ و گاز طبیعی مقرون‌به‌صرفه‌تر باشد. با این"
            " حال، ماهیت متغیر تابش خورشید و وزش باد چالش‌های جدیدی برای"
            " پایداری شبکهٔ برق ایجاد می‌کند. برای حل این چالش، سرمایه‌گذاری"
            " گسترده‌ای در فناوری‌های ذخیره‌سازی انرژی مانند باتری‌های"
            " لیتیوم-آهن-فسفات، نیروگاه‌های تلمبه‌ذخیره‌ای و تولید هیدروژن سبز"
            " انجام شده است. هم‌زمان، شبکه‌های هوشمند برق با استفاده از"
            " الگوریتم‌های یادگیری ماشین و پیش‌بینی دقیق تقاضا و تولید، تعادل"
            " لحظه‌ای میان عرضه و مصرف را حفظ می‌کنند. مدیریت هوشمند بار،"
            " توسعهٔ خودروهای برقی و اتصال شبکه‌های برق منطقه‌ای نقش کلیدی در"
            " کاهش انتشار گازهای گلخانه‌ای و افزایش امنیت انرژی کشورها ایفا"
            " می‌کند. پیش‌بینی می‌شود در دههٔ آینده ترکیب انرژی خورشیدی،"
            " ذخیره‌سازهای مقیاس بزرگ و پیش‌بینی هوش مصنوعی ستون اصلی نظام"
            " انرژی پایدار جهان باشد."
        ),
    },
]

app = typer.Typer(add_completion=False)


def _save_optimized_png(fig: Figure, out_path: Path) -> None:
    """Save figure as an optimized lossless PNG and release memory."""
    buf = io.BytesIO()
    try:
        fig.savefig(
            buf,
            format="png",
            dpi=PLOT_DPI,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            edgecolor="none",
        )
    finally:
        plt.close(fig)
        del fig
        gc.collect()

    buf.seek(0)
    with Image.open(buf) as img:
        img.save(out_path, format="PNG", optimize=True, compress_level=9)


def _extract_rows(result: Any) -> list[dict[str, Any]]:
    """Build ranked keyphrase table rows with occurrence counts."""
    rows: list[dict[str, Any]] = []
    for rank, (phrase, weight) in enumerate(result.keyphrases, start=1):
        occurrences = 0
        for cand in result.candidates.values():
            surfaces = {" ".join(words) for words in cand.all_words}
            if phrase in surfaces or phrase == cand.canonical_form:
                occurrences = cand.frequency
                break
        rows.append(
            {
                "rank": rank,
                "phrase": phrase,
                "score": round(float(weight), 6),
                "mentions": int(occurrences),
            }
        )
    return rows


def _build_snippet(model: str, theme: str) -> str:
    """Build a ready-to-copy Python snippet matching active settings."""
    return (
        "import perke\n\n"
        'text = """..."""  # Persian text or file path\n'
        "result = perke.extract_keyphrases(\n"
        "    text,\n"
        f'    model="{model}",\n'
        f"    top_n={TOP_N},\n"
        '    word_normalization_method="stemming",\n'
        ")\n"
        "for phrase, score in result.keyphrases:\n"
        '    print(f"{phrase}: {score:.4f}")\n\n'
        f'style = perke.PlotStyle(theme="{theme}", dpi=180)\n'
        'perke.plot_text_highlights(result, output_path="highlights.png",'
        " style=style)\n"
        f"perke.plot_graph(result, max_nodes={MAX_NODES},"
        ' output_path="graph.png", style=style)\n'
        'perke.plot_keyphrases(result, output_path="keyphrases.png",'
        " style=style)\n"
    )


def _prepare_output_tree(output_dir: Path) -> None:
    """Create a clean output directory with static files and fonts."""
    if output_dir.exists():
        shutil.rmtree(output_dir)

    plots_dir = output_dir / "assets" / "plots"
    data_dir = output_dir / "data"
    fonts_dst = output_dir / "fonts"
    for directory in (plots_dir, data_dir, fonts_dst):
        directory.mkdir(parents=True, exist_ok=True)

    for filename in STATIC_FILES:
        shutil.copy2(SPACE_SRC_DIR / filename, output_dir / filename)

    if SOCIAL_PREVIEW_SRC.exists():
        shutil.copy2(
            SOCIAL_PREVIEW_SRC,
            output_dir / "assets" / SOCIAL_PREVIEW_SRC.name,
        )

    for font_file in sorted(FONTS_SRC_DIR.iterdir()):
        shutil.copy2(font_file, fonts_dst / font_file.name)
        if font_file.suffix == ".ttf":
            font_manager.fontManager.addfont(str(font_file))


def _render_example_assets(
    example: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, Any], int]:
    """Extract keyphrases and render all RTL charts for one passage."""
    ex_key = str(example["key"])
    text = str(example["text"])
    comparison = perke.compare_models(
        text,
        top_n=TOP_N,
        word_normalization_method="stemming",
    )

    total_plots = 0
    cmp_paths: dict[str, str] = {}
    mp_result = comparison.results["multipartite_rank"]
    mp_topics_paths: dict[str, str] = {}

    for theme in PLOT_THEMES:
        style = perke.PlotStyle(
            theme=theme,
            dpi=PLOT_DPI,
            font_family="Vazirmatn",
        )
        cmp_rel = f"assets/plots/{ex_key}-comparison-{theme}.png"
        _save_optimized_png(
            perke.plot_model_comparison(comparison, style=style),
            output_dir / cmp_rel,
        )
        cmp_paths[theme] = cmp_rel
        total_plots += 1

        topics_rel = f"assets/plots/{ex_key}-multipartite_rank-topics-{theme}.png"
        _save_optimized_png(
            perke.plot_topics(mp_result, max_topics=8, style=style),
            output_dir / topics_rel,
        )
        mp_topics_paths[theme] = topics_rel
        total_plots += 1

    ex_results: dict[str, Any] = {}
    for model_meta in MODELS:
        model_key = cast(ModelName, model_meta["key"])
        result = comparison.results[model_key]
        display_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)

        plots_by_theme: dict[str, dict[str, str]] = {"light": {}, "dark": {}}
        topic_note = ""

        for theme in PLOT_THEMES:
            style = perke.PlotStyle(
                theme=theme,
                dpi=PLOT_DPI,
                font_family="Vazirmatn",
            )
            hl_rel = f"assets/plots/{ex_key}-{model_key}-highlights-{theme}.png"
            _save_optimized_png(
                perke.plot_text_highlights(result, top_n=min(TOP_N, 7), style=style),
                output_dir / hl_rel,
            )
            total_plots += 1

            gr_rel = f"assets/plots/{ex_key}-{model_key}-graph-{theme}.png"
            _save_optimized_png(
                perke.plot_graph(result, max_nodes=MAX_NODES, style=style),
                output_dir / gr_rel,
            )
            total_plots += 1

            bar_rel = f"assets/plots/{ex_key}-{model_key}-scores-{theme}.png"
            _save_optimized_png(
                perke.plot_keyphrases(result, style=style),
                output_dir / bar_rel,
            )
            total_plots += 1

            pos_rel = f"assets/plots/{ex_key}-{model_key}-positions-{theme}.png"
            _save_optimized_png(
                perke.plot_positions(result, style=style),
                output_dir / pos_rel,
            )
            total_plots += 1

            if model_key == "multipartite_rank":
                top_rel = mp_topics_paths[theme]
            else:
                try:
                    fig_top = perke.plot_topics(result, max_topics=8, style=style)
                    top_rel = f"assets/plots/{ex_key}-{model_key}-topics-{theme}.png"
                    _save_optimized_png(fig_top, output_dir / top_rel)
                    total_plots += 1
                except PlotError:
                    top_rel = mp_topics_paths[theme]
                    topic_note = (
                        "<strong>Note:</strong>"
                        f" <code>{html.escape(display_name)}</code> is a word"
                        " co-occurrence model and does not build hierarchical"
                        " topic clusters. Showing"
                        " <strong><code>MultipartiteRank</code></strong> topic"
                        " clusters on the same passage."
                    )

            plots_by_theme[theme] = {
                "highlights": hl_rel,
                "graph": gr_rel,
                "scores": bar_rel,
                "topics": top_rel,
                "positions": pos_rel,
                "comparison": cmp_paths[theme],
            }

        ex_results[model_key] = {
            "display_name": display_name,
            "keyphrase_count": len(result.keyphrases),
            "sentence_count": len(result.sentences),
            "candidate_count": len(result.candidates),
            "rows": _extract_rows(result),
            "topic_note": topic_note,
            "plots": plots_by_theme,
            "snippets": {
                "light": _build_snippet(model_key, "light"),
                "dark": _build_snippet(model_key, "dark"),
            },
        }

    return ex_results, total_plots


def _build_space_bundle(output_dir: Path) -> int:
    """Generate the complete static Hugging Face Space bundle."""
    _prepare_output_tree(output_dir)
    perke.download_resources()

    payload: dict[str, Any] = {
        "version": perke.__version__,
        "top_n": TOP_N,
        "max_nodes": MAX_NODES,
        "models": MODELS,
        "examples": EXAMPLES,
        "results": {},
    }

    total_plots = 0
    for example in EXAMPLES:
        typer.echo(f"Rendering example: {example['key']}")
        ex_results, count = _render_example_assets(example, output_dir)
        payload["results"][example["key"]] = ex_results
        total_plots += count

    data_path = output_dir / "data" / "results.json"
    data_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return total_plots


def _deploy_space_bundle(output_dir: Path, repo_id: str) -> str:
    """Upload the generated static bundle to Hugging Face Spaces."""
    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    commit = api.upload_folder(
        folder_path=str(output_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message=(
            f"Sync interactive static explorer for perke v{perke.__version__}"
        ),
        delete_patterns=["assets/plots/*.png"],
        ignore_patterns=[".DS_Store", "__pycache__/*"],
    )
    return commit.commit_url


@app.command()
def build(
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory where the static Space bundle will be written.",
        ),
    ] = Path(".hf-space-dist"),
    deploy: Annotated[
        bool,
        typer.Option(
            "--deploy",
            help="Upload the generated bundle to Hugging Face Spaces.",
        ),
    ] = False,
    repo_id: Annotated[
        str,
        typer.Option(
            "--repo-id",
            help="Target Hugging Face Space repository ID.",
        ),
    ] = "alirezatheh/perke",
) -> None:
    """Build the static Hugging Face Space bundle and optionally deploy it."""
    started = time.monotonic()
    total_plots = _build_space_bundle(output_dir)
    total_bytes = sum(
        path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
    )
    elapsed = time.monotonic() - started
    typer.echo(
        f"Built {total_plots} plots in {elapsed:.1f}s"
        f" ({total_bytes / (1024 * 1024):.2f} MB) -> {output_dir}"
    )

    if deploy:
        commit_url = _deploy_space_bundle(output_dir, repo_id)
        typer.echo(f"Synced Hugging Face Space: {commit_url}")


if __name__ == "__main__":
    app()
