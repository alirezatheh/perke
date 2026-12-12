"""Interactive Streamlit demo for perke Persian keyphrase extraction."""

import contextlib
import ctypes
import gc
import html
import io
import sys
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib
import streamlit as st
from matplotlib import font_manager
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import perke  # noqa: E402
from perke.domain.exceptions import PlotError  # noqa: E402
from perke.domain.types import (  # noqa: E402
    MODEL_DISPLAY_NAMES,
    ModelName,
    PlotTheme,
    WordNormalizationMethod,
)

BASE_DIR = Path(__file__).resolve().parent
FONTS_DIR = BASE_DIR / "fonts"
MAX_TEXT_CHARS = 15_000
PLOT_DPI = 150

MODEL_OPTIONS: dict[ModelName, str] = {
    "multipartite_rank": "MultipartiteRank",
    "topic_rank": "TopicRank",
    "position_rank": "PositionRank",
    "single_rank": "SingleRank",
    "text_rank": "TextRank",
}

NORMALIZATION_OPTIONS: dict[str, str] = {
    "stemming": "Stemming",
    "lemmatization": "Lemmatization",
    "none": "None",
}

EXAMPLE_NLP = (
    "پردازش زبان‌های طبیعی یکی از زیرشاخه‌های بااهمیت در حوزهٔ گستردهٔ علوم"
    " رایانه، هوش مصنوعی، که به تعامل بین کامپیوتر و زبان‌های (طبیعی) انسانی"
    " می‌پردازد؛ بنابراین پردازش زبان‌های طبیعی بر ارتباط انسان و رایانه،"
    " متمرکز است. پس چالش اصلی و عمده در این زمینه درک زبان طبیعی و"
    " ماشینی‌کردن فرایند درک و برداشت مفاهیم بیان‌شده با یک زبان طبیعیِ انسانی"
    " است. به تعریف دقیق‌تر، پردازش زبان‌های طبیعی عبارت است از استفاده از"
    " رایانه برای پردازش زبان گفتاری و زبان نوشتاری. بدین معنی که رایانه‌ها را"
    " قادر سازیم که گفتار یا نوشتار تولید شده در قالب و ساختار یک زبان طبیعی"
    " را تحلیل و درک نموده یا آن را تولید نمایند. در این صورت، با استفاده از"
    " آن می‌توان به ترجمهٔ زبان‌ها پرداخت، از صفحات وب و بانک‌های اطلاعاتیِ"
    " نوشتاری جهت پاسخ‌دادن به پرسش‌ها استفاده کرد، یا با دستگاه‌ها، مثلاً برای"
    " مشورت‌گرفتن به گفت‌وگو پرداخت. این‌ها تنها مثال‌هایی از کاربردهای متنوع"
    " پردازش زبان‌های طبیعی هستند. هدف اصلی در پردازش زبان طبیعی، ایجاد"
    " تئوری‌هایی محاسباتی از زبان، با استفاده از الگوریتم‌ها و ساختارهای"
    " داده‌ای موجود در علوم رایانه است. بدیهی است که در راستای تحقق این هدف،"
    " نیاز به دانشی وسیع از زبان است و علاوه بر محققان علوم رایانه، نیاز به"
    " دانش زبان‌شناسان نیز در این حوزه می‌باشد. با پردازش اطلاعات زبانی می‌توان"
    " آمار مورد نیاز برای کار با زبان طبیعی را استخراج کرد. کاربردهای پردازش"
    " زبان طبیعی به دو دسته کلی قابل تقسیم است: کاربردهای نوشتاری و کاربردهای"
    " گفتاری. از کاربردهای نوشتاری آن می‌توان به استخراج اطلاعاتی خاص از یک"
    " متن، ترجمه یک متن به زبانی دیگر یا یافتن مستنداتی خاص در یک پایگاه داده"
    " نوشتاری (مثلاً یافتن کتاب‌های مرتبط به هم در یک کتابخانه) اشاره کرد."
    " نمونه‌هایی از کاربردهای گفتاری پردازش زبان عبارتند از: سیستم‌های پرسش و"
    " پاسخ انسان با رایانه، سرویس‌های اتوماتیک ارتباط با مشتری از طریق تلفن،"
    " سیستم‌های آموزش به فراگیران یا سیستم‌های کنترلی توسط صدا. در سالهای اخیر"
    " این حوزه تحقیقاتی توجه دانشمندان را به خود جلب کرده‌است و تحقیقات قابل"
    " ملاحظه‌ای در این زمینه صورت گرفته است."
)

EXAMPLE_ARCHITECTURE = (
    "معماری ایرانی یکی از غنی‌ترین سنت‌های هنر و مهندسی در جهان است که در طول"
    " هزاران سال از دورهٔ هخامنشیان تا دوران صفویه و معاصر تحول یافته است. در"
    " تخت جمشید، ستون‌های سنگی بلند، نقش‌برجسته‌های دقیق و سیستم پیشرفتهٔ"
    " هدایت آب نشان‌دهندهٔ مهارت مهندسی ایران باستان در طراحی فضاهای تشریفاتی"
    " است. در دورهٔ اسلامی و به‌ویژه در شهر اصفهان، معماری ایرانی به اوج"
    " هماهنگی میان هندسه، نور و تزئینات رسید. میدان نقش جهان، مسجد شیخ"
    " لطف‌الله و مسجد امام نمونه‌های برجسته‌ای از کاربرد گنبدهای دوپوسته،"
    " مقرنس‌کاری، کاشی‌کاری معرق و هفت‌رنگ و ایوان‌های قرینه هستند. طراحی"
    " حیاط مرکزی، بادگیرها و قنات‌ها در شهرهای کویری مانند یزد و کاشان نیز"
    " الگویی درخشان از معماری پایدار و سازگار با اقلیم خشک به شمار می‌رود."
    " معماران ایرانی با بهره‌گیری از مصالح بومی مانند خشت و آجر و تنظیم دقیق"
    " زاویهٔ تابش خورشید، آسایش حرارتی طبیعی را بدون مصرف انرژی فسیلی فراهم"
    " می‌کردند. امروزه بسیاری از پژوهشگران شهرسازی و معماری پایدار در سراسر"
    " جهان به مطالعهٔ اصول اقلیمی، تناسبات هندسی و مصالح سنتی معماری ایرانی"
    " برای طراحی ساختمان‌های کم‌مصرف و سازگار با محیط زیست روی آورده‌اند."
)

EXAMPLE_ENERGY = (
    "گذار به انرژی‌های تجدیدپذیر یکی از مهم‌ترین تحولات اقتصادی و صنعتی قرن"
    " بیست‌ویکم است. کاهش شدید هزینهٔ ساخت پنل‌های خورشیدی و توربین‌های بادی"
    " باعث شده تولید برق پاک در بسیاری از مناطق جهان از نیروگاه‌های زغال‌سنگ و"
    " گاز طبیعی مقرون‌به‌صرفه‌تر باشد. با این حال، ماهیت متغیر تابش خورشید و"
    " وزش باد چالش‌های جدیدی برای پایداری شبکهٔ برق ایجاد می‌کند. برای حل این"
    " چالش، سرمایه‌گذاری گسترده‌ای در فناوری‌های ذخیره‌سازی انرژی مانند"
    " باتری‌های لیتیوم-آهن-فسفات، نیروگاه‌های تلمبه‌ذخیره‌ای و تولید هیدروژن"
    " سبز انجام شده است. هم‌زمان، شبکه‌های هوشمند برق با استفاده از الگوریتم‌های"
    " یادگیری ماشین و پیش‌بینی دقیق تقاضا و تولید، تعادل لحظه‌ای میان عرضه و"
    " مصرف را حفظ می‌کنند. مدیریت هوشمند بار، توسعهٔ خودروهای برقی و اتصال"
    " شبکه‌های برق منطقه‌ای نقش کلیدی در کاهش انتشار گازهای گلخانه‌ای و افزایش"
    " امنیت انرژی کشورها ایفا می‌کند. پیش‌بینی می‌شود در دههٔ آینده ترکیب"
    " انرژی خورشیدی، ذخیره‌سازهای مقیاس بزرگ و پیش‌بینی هوش مصنوعی ستون اصلی"
    " نظام انرژی پایدار جهان باشد."
)

CURATED_EXAMPLES: list[dict[str, Any]] = [
    {
        "key": "nlp",
        "label": "پردازش زبان طبیعی · NLP",
        "text": EXAMPLE_NLP,
        "model": "multipartite_rank",
        "top_n": 8,
        "plot_theme": "light",
    },
    {
        "key": "architecture",
        "label": "معماری ایرانی · Architecture",
        "text": EXAMPLE_ARCHITECTURE,
        "model": "topic_rank",
        "top_n": 8,
        "plot_theme": "light",
    },
    {
        "key": "energy",
        "label": "انرژی‌های تجدیدپذیر · Energy",
        "text": EXAMPLE_ENERGY,
        "model": "position_rank",
        "top_n": 8,
        "plot_theme": "dark",
    },
]

CUSTOM_STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Vazirmatn:wght@400;500;600;700&display=swap');

[data-testid="stAppViewContainer"] {
    --perke-font-sans: "Inter", "Vazirmatn", system-ui, sans-serif;
    --perke-font-rtl: "Vazirmatn", "Inter", system-ui, sans-serif;
    --perke-font-mono: "JetBrains Mono", ui-monospace, monospace;
    --perke-bg: light-dark(#faf8f6, #0c101b);
    --perke-surface: light-dark(#ffffff, #121726);
    --perke-card: light-dark(#fdfbfa, #171e30);
    --perke-track: light-dark(#efeae4, #0c111d);
    --perke-text: light-dark(#181210, #f8fafc);
    --perke-muted: light-dark(#57534e, #94a3b8);
    --perke-grid: light-dark(rgba(223, 215, 206, 0.55), rgba(28, 36, 56, 0.85));
    --perke-border: light-dark(#dfd7ce, #29344d);
    --perke-accent: light-dark(#b91c1c, #f87171);
    --perke-accent-soft: light-dark(#fee2e2, #361419);
    --perke-accent-border: light-dark(rgba(185, 28, 28, 0.32), rgba(248, 113, 113, 0.36));
    --perke-secondary: light-dark(#d97706, #fbbf24);
    --perke-secondary-soft: light-dark(rgba(217, 119, 6, 0.10), rgba(251, 191, 36, 0.12));
    --perke-glow-1: light-dark(rgba(220, 38, 38, 0.08), rgba(220, 38, 38, 0.18));
    --perke-glow-2: light-dark(rgba(217, 119, 6, 0.08), rgba(217, 119, 6, 0.12));
    --perke-shadow: light-dark(
        0 1px 2px rgba(24, 18, 16, 0.04),
        0 1px 2px rgba(0, 0, 0, 0.28)
    );
    --perke-shadow-lg: light-dark(
        0 8px 24px rgba(24, 18, 16, 0.05),
        0 12px 32px rgba(0, 0, 0, 0.36)
    );
    --perke-grad: light-dark(
        linear-gradient(135deg, #b91c1c 0%, #dc2626 52%, #d97706 100%),
        linear-gradient(135deg, #dc2626 0%, #ea580c 55%, #f59e0b 100%)
    );
    --perke-grad-hover: light-dark(
        linear-gradient(135deg, #991b1b 0%, #b91c1c 52%, #b45309 100%),
        linear-gradient(135deg, #ef4444 0%, #f97316 55%, #fbbf24 100%)
    );
    font-family: var(--perke-font-sans);
    background-color: var(--perke-bg) !important;
    background-image:
        radial-gradient(ellipse 52% 40% at 8% 0%, var(--perke-glow-1), transparent 70%),
        radial-gradient(ellipse 46% 36% at 94% 100%, var(--perke-glow-2), transparent 72%),
        linear-gradient(to right, var(--perke-grid) 1px, transparent 1px),
        linear-gradient(to bottom, var(--perke-grid) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 32px 32px, 32px 32px !important;
    background-attachment: fixed !important;
}

/* Apply Inter + Vazirmatn to all readable UI copy without disturbing Material icon glyphs */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] input,
[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stBaseButton-secondary"] p,
[data-testid="stBaseButton-primary"] p,
[data-testid="stExpander"] summary p {
    font-family: var(--perke-font-sans) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.stMainBlockContainer {
    max-width: 1180px !important;
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
}

.perke-hero {
    position: relative;
    overflow: hidden;
    background: var(--perke-surface);
    border: 1px solid var(--perke-border);
    border-radius: 16px;
    padding: 20px 24px 18px;
    margin-bottom: 14px;
    box-shadow: var(--perke-shadow), var(--perke-shadow-lg);
    color: var(--perke-text);
}

.perke-hero::before {
    content: "";
    position: absolute;
    inset: 0 0 auto 0;
    height: 3px;
    background: var(--perke-grad);
}

.perke-hero-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
}

.perke-badge-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}

.perke-kicker {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-family: var(--perke-font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--perke-accent);
    background: var(--perke-accent-soft);
    border: 1px solid var(--perke-accent-border);
    border-radius: 999px;
    padding: 4px 12px;
}

.perke-kicker-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: var(--perke-accent);
    display: inline-block;
}

.perke-meta-pill {
    font-family: var(--perke-font-mono);
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--perke-muted);
    background: var(--perke-card);
    border: 1px solid var(--perke-border);
    border-radius: 999px;
    padding: 4px 11px;
}

.perke-links {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

.perke-links a {
    font-family: var(--perke-font-sans);
    color: var(--perke-text) !important;
    background: var(--perke-card);
    border: 1px solid var(--perke-border);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    font-weight: 500;
    text-decoration: none !important;
    transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
}

.perke-links a:hover {
    color: var(--perke-accent) !important;
    border-color: var(--perke-accent-border);
    background: var(--perke-accent-soft);
}

.perke-hero-body {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
}

.perke-hero-copy {
    flex: 1 1 460px;
}

.perke-hero-copy .perke-title {
    margin: 0 !important;
    padding: 0 !important;
    font-family: var(--perke-font-sans) !important;
    font-size: 2.05rem !important;
    font-weight: 800 !important;
    color: var(--perke-text) !important;
    letter-spacing: -0.035em;
    line-height: 1.05;
}

.perke-sub {
    margin: 8px 0 0 0 !important;
    color: var(--perke-muted) !important;
    font-size: 0.93rem !important;
    line-height: 1.55;
}

.perke-sub strong {
    color: var(--perke-text);
    font-weight: 600;
}

.perke-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.perke-stat {
    background: var(--perke-card);
    border: 1px solid var(--perke-border);
    border-radius: 10px;
    padding: 7px 12px;
    min-width: 112px;
}

.perke-stat-val {
    display: block;
    font-family: var(--perke-font-sans);
    font-size: 0.95rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.2;
}

.perke-stat-val.crimson { color: var(--perke-accent); }
.perke-stat-val.amber { color: var(--perke-secondary); }
.perke-stat-val.mono {
    font-family: var(--perke-font-mono);
    font-size: 0.80rem;
    color: var(--perke-text);
}

.perke-stat-lbl {
    display: block;
    font-size: 0.72rem;
    color: var(--perke-muted);
    margin-top: 2px;
}

[data-testid="stTextArea"] textarea {
    font-family: var(--perke-font-rtl) !important;
    direction: rtl !important;
    text-align: right !important;
    line-height: 1.95 !important;
    font-size: 0.98rem !important;
    background: var(--perke-surface) !important;
    color: var(--perke-text) !important;
}

[data-testid="stBaseButton-primary"] {
    background: var(--perke-grad) !important;
    color: #ffffff !important;
    border: none !important;
    font-weight: 600 !important;
    min-height: 42px !important;
    box-shadow: 0 4px 14px rgba(185, 28, 28, 0.22) !important;
    transition: transform 0.12s ease, box-shadow 0.15s ease, background 0.15s ease !important;
}

[data-testid="stBaseButton-primary"] p {
    color: #ffffff !important;
    font-weight: 600 !important;
}

[data-testid="stBaseButton-primary"]:hover {
    background: var(--perke-grad-hover) !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(185, 28, 28, 0.30) !important;
}

.perke-section-kicker {
    font-family: var(--perke-font-mono);
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--perke-muted);
    margin: 4px 0 7px 0;
}

[data-testid="stBaseButton-secondary"] {
    background: var(--perke-surface) !important;
    border-color: var(--perke-border) !important;
    color: var(--perke-text) !important;
}

[data-testid="stBaseButton-secondary"] p {
    font-family: var(--perke-font-rtl) !important;
    font-weight: 500 !important;
}

[data-testid="stBaseButton-secondary"]:hover {
    border-color: var(--perke-accent-border) !important;
    color: var(--perke-accent) !important;
    background: var(--perke-accent-soft) !important;
}

.perke-summary {
    background: var(--perke-surface);
    border: 1px solid var(--perke-border);
    border-radius: 12px;
    padding: 11px 16px;
    margin: 6px 0 14px;
    box-shadow: var(--perke-shadow);
    font-size: 0.89rem;
    color: var(--perke-muted);
}

.perke-summary strong {
    color: var(--perke-text);
    font-family: var(--perke-font-mono);
}

.perke-summary code {
    font-family: var(--perke-font-mono);
    font-size: 0.80rem;
    color: var(--perke-accent);
    background: var(--perke-accent-soft);
    border: 1px solid var(--perke-accent-border);
    border-radius: 999px;
    padding: 1px 9px;
}

.perke-topic-note {
    margin: 0 0 10px 0;
    font-size: 0.87rem;
    padding: 10px 14px;
    border-radius: 10px;
    color: var(--perke-text);
    background: var(--perke-secondary-soft);
    border: 1px solid rgba(217, 119, 6, 0.36);
}

.perke-topic-note code {
    font-family: var(--perke-font-mono);
    font-size: 0.82rem;
}

/* Segmented pill tray for chart navigation — unmistakably separated and clickable */
[data-testid="stTabs"] [role="tablist"] {
    display: grid !important;
    grid-template-columns: repeat(6, minmax(0, 1fr)) !important;
    background: var(--perke-surface) !important;
    border: 1px solid var(--perke-border) !important;
    border-radius: 14px !important;
    padding: 7px !important;
    gap: 8px !important;
    box-shadow: var(--perke-shadow) !important;
    margin-bottom: 14px !important;
    overflow: visible !important;
}

[data-testid="stTabs"] [role="tablist"]::before,
[data-testid="stTabs"] [role="tablist"]::after {
    display: none !important;
}

@media (max-width: 820px) {
    [data-testid="stTabs"] [role="tablist"] {
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    }
}

@media (max-width: 520px) {
    [data-testid="stTabs"] [role="tablist"] {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}

[data-testid="stTabs"] .react-aria-SelectionIndicator,
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important;
}

[data-testid="stTabs"] [role="tab"] {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    height: auto !important;
    min-height: 40px !important;
    margin: 0 !important;
    padding: 9px 10px !important;
    border-radius: 10px !important;
    border: 1px solid var(--perke-border) !important;
    background: var(--perke-card) !important;
    color: var(--perke-muted) !important;
    cursor: pointer !important;
    transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease !important;
}

[data-testid="stTabs"] [role="tab"] p {
    font-family: var(--perke-font-sans) !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    color: var(--perke-muted) !important;
    margin: 0 !important;
    white-space: nowrap !important;
}

[data-testid="stTabs"] [role="tab"]:hover {
    border-color: var(--perke-accent-border) !important;
    background: var(--perke-accent-soft) !important;
    color: var(--perke-accent) !important;
}

[data-testid="stTabs"] [role="tab"]:hover p {
    color: var(--perke-accent) !important;
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: var(--perke-grad) !important;
    border-color: transparent !important;
    color: #ffffff !important;
    box-shadow: 0 3px 12px rgba(185, 28, 28, 0.26) !important;
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {
    color: #ffffff !important;
    font-weight: 600 !important;
}

[data-testid="stImage"] {
    background: var(--perke-surface);
    border: 1px solid var(--perke-border);
    border-radius: 14px;
    padding: 10px;
    box-shadow: var(--perke-shadow), var(--perke-shadow-lg);
}

[data-testid="stImage"] img {
    border-radius: 9px;
}

.perke-table-wrap {
    background: var(--perke-surface);
    border: 1px solid var(--perke-border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: var(--perke-shadow);
    margin: 14px 0 10px;
}

.perke-table-title {
    padding: 11px 16px;
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--perke-muted);
    background: var(--perke-card);
    border-bottom: 1px solid var(--perke-border);
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.perke-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--perke-font-sans);
    font-size: 0.90rem;
    color: var(--perke-text);
}

.perke-table th {
    font-family: var(--perke-font-sans) !important;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--perke-muted);
    background: var(--perke-card);
    padding: 9px 14px;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: 1px solid var(--perke-border) !important;
    text-align: left;
}

.perke-table th.rtl-col {
    text-align: right;
}

.perke-table th.num-col {
    text-align: right;
}

.perke-table td {
    padding: 10px 14px;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: 1px solid var(--perke-border) !important;
    vertical-align: middle;
}

.perke-table tr:last-child td {
    border-bottom: none !important;
}

.perke-rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 999px;
    font-family: var(--perke-font-mono);
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--perke-accent);
    background: var(--perke-accent-soft);
    border: 1px solid var(--perke-accent-border);
}

.perke-phrase-cell {
    font-family: var(--perke-font-rtl) !important;
    font-size: 0.98rem;
    font-weight: 600;
    direction: rtl;
    text-align: right;
    color: var(--perke-text);
}

.perke-score-cell {
    width: 220px;
}

.perke-score-row {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 10px;
}

.perke-bar-track {
    flex: 1;
    height: 7px;
    background: var(--perke-track);
    border-radius: 999px;
    overflow: hidden;
    max-width: 120px;
}

.perke-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--perke-grad);
}

.perke-mono-num {
    font-family: var(--perke-font-mono);
    font-size: 0.83rem;
    color: var(--perke-text);
    text-align: right;
}
</style>
"""

st.set_page_config(
    page_title="perke — Persian Keyphrase Extraction",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Preparing Persian NLP resources & fonts...")
def _initialize_runtime() -> str | None:
    """Register bundled Vazirmatn fonts and ensure Hazm assets are cached."""
    registered = False
    if FONTS_DIR.is_dir():
        for font_path in sorted(FONTS_DIR.glob("Vazirmatn-*.ttf")):
            font_manager.fontManager.addfont(str(font_path))
            registered = True
    perke.download_resources()
    return "Vazirmatn" if registered else None


def _trim_native_heap() -> None:
    """Ask glibc to release freed raster buffers back to the OS on Linux."""
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


def _figure_to_png_bytes(fig: Figure, dpi: int) -> bytes:
    """Render a Matplotlib figure to PNG bytes and free buffers immediately."""
    buf = io.BytesIO()
    try:
        fig.savefig(
            buf,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            edgecolor="none",
        )
        return buf.getvalue()
    finally:
        plt.close(fig)
        del fig
        gc.collect()
        _trim_native_heap()


def _build_snippet(
    model: ModelName,
    top_n: int,
    theme: PlotTheme,
    normalization: WordNormalizationMethod,
    remove_redundants: bool,
    normalized: bool,
    max_nodes: int,
) -> str:
    """Generate a ready-to-copy Python snippet matching active settings."""
    norm_repr = f'"{normalization}"' if normalization is not None else "None"
    return (
        "import perke\n\n"
        'text = """..."""  # Persian text or file path\n'
        "result = perke.extract_keyphrases(\n"
        "    text,\n"
        f'    model="{model}",\n'
        f"    top_n={top_n},\n"
        f"    word_normalization_method={norm_repr},\n"
        f"    remove_redundants={remove_redundants},\n"
        f"    normalized={normalized},\n"
        ")\n"
        "for phrase, score in result.keyphrases:\n"
        '    print(f"{phrase}: {score:.4f}")\n\n'
        f'style = perke.PlotStyle(theme="{theme}", dpi=180)\n'
        'perke.plot_text_highlights(result, output_path="highlights.png",'
        " style=style)\n"
        f"perke.plot_graph(result, max_nodes={max_nodes},"
        ' output_path="graph.png", style=style)\n'
        'perke.plot_keyphrases(result, output_path="keyphrases.png",'
        " style=style)\n"
    )


def _extract_rows(result: Any) -> list[dict[str, Any]]:
    """Build ranked keyphrase table rows with surface occurrence counts."""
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
                "score": float(weight),
                "mentions": occurrences,
            }
        )
    return rows


def _render_topics_plot(
    result: Any,
    comparison: Any,
    model: ModelName,
    style: perke.PlotStyle,
) -> tuple[bytes | None, str]:
    """Render topic clusters, falling back to MultipartiteRank when needed."""
    try:
        png = _figure_to_png_bytes(
            perke.plot_topics(result, max_topics=8, style=style),
            dpi=PLOT_DPI,
        )
        return png, ""
    except PlotError:
        mp_result = comparison.results.get("multipartite_rank")
        if mp_result is None or not mp_result.topics:
            return None, ""
        png = _figure_to_png_bytes(
            perke.plot_topics(mp_result, max_topics=8, style=style),
            dpi=PLOT_DPI,
        )
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        note = (
            f"<strong>Note:</strong> <code>{html.escape(display_name)}</code>"
            " is a word co-occurrence model and does not build hierarchical"
            " topic clusters. Showing"
            " <strong><code>MultipartiteRank</code></strong> topic clusters on"
            " the same passage."
        )
        return png, note


@st.cache_data(max_entries=16, ttl=3600, show_spinner=False)
def _run_cached_pipeline(
    text: str,
    model: ModelName,
    top_n: int,
    theme: PlotTheme,
    normalization: WordNormalizationMethod,
    remove_redundants: bool,
    normalized: bool,
    max_nodes: int,
    font_family: str | None,
) -> dict[str, Any]:
    """Run extraction, model comparison, and all 6 RTL plots with caching."""
    style = perke.PlotStyle(theme=theme, dpi=PLOT_DPI, font_family=font_family)
    result = perke.extract_keyphrases(
        text,
        model=model,
        top_n=top_n,
        word_normalization_method=normalization,
        remove_redundants=remove_redundants,
        normalized=normalized,
    )
    snippet = _build_snippet(
        model=model,
        top_n=top_n,
        theme=theme,
        normalization=normalization,
        remove_redundants=remove_redundants,
        normalized=normalized,
        max_nodes=max_nodes,
    )

    if not result.keyphrases:
        return {
            "rows": [],
            "summary_html": (
                "No Persian keyphrases were extracted from this input. Try"
                " entering at least 2–3 sentences of Persian text."
            ),
            "highlights_png": None,
            "graph_png": None,
            "bar_png": None,
            "topics_png": None,
            "topic_note": "",
            "positions_png": None,
            "comparison_png": None,
            "snippet": snippet,
        }

    comparison = perke.compare_models(
        text,
        top_n=min(top_n, 10),
        word_normalization_method=normalization,
        remove_redundants=remove_redundants,
        normalized=normalized,
    )
    topics_png, topic_note = _render_topics_plot(
        result=result,
        comparison=comparison,
        model=model,
        style=style,
    )
    display_name = MODEL_DISPLAY_NAMES.get(model, model)
    summary_html = (
        f"Extracted <strong>{len(result.keyphrases)}</strong> keyphrases with"
        f" <code>{html.escape(display_name)}</code> from"
        f" <strong>{len(result.sentences)}</strong> sentences and"
        f" <strong>{len(result.candidates)}</strong> candidates."
    )

    return {
        "rows": _extract_rows(result),
        "summary_html": summary_html,
        "highlights_png": _figure_to_png_bytes(
            perke.plot_text_highlights(result, top_n=min(top_n, 7), style=style),
            dpi=PLOT_DPI,
        ),
        "graph_png": _figure_to_png_bytes(
            perke.plot_graph(result, max_nodes=max_nodes, style=style),
            dpi=PLOT_DPI,
        ),
        "bar_png": _figure_to_png_bytes(
            perke.plot_keyphrases(result, style=style),
            dpi=PLOT_DPI,
        ),
        "topics_png": topics_png,
        "topic_note": topic_note,
        "positions_png": _figure_to_png_bytes(
            perke.plot_positions(result, style=style),
            dpi=PLOT_DPI,
        ),
        "comparison_png": _figure_to_png_bytes(
            perke.plot_model_comparison(comparison, style=style),
            dpi=PLOT_DPI,
        ),
        "snippet": snippet,
    }


def _render_hero() -> None:
    """Render the editorial perke header card."""
    st.markdown(
        f"""
<div class="perke-hero">
  <div class="perke-hero-meta">
    <div class="perke-badge-row">
      <span class="perke-kicker"><span class="perke-kicker-dot"></span>Persian Keyphrase Extraction</span>
      <span class="perke-meta-pill">v{html.escape(perke.__version__)} · Python 3.12–3.13 · MIT</span>
    </div>
    <div class="perke-links">
      <a href="https://github.com/alirezatheh/perke" target="_blank" rel="noopener">GitHub</a>
      <a href="https://pypi.org/project/perke/" target="_blank" rel="noopener">PyPI</a>
      <a href="https://perke.readthedocs.io/" target="_blank" rel="noopener">Docs</a>
    </div>
  </div>
  <div class="perke-hero-body">
    <div class="perke-hero-copy">
      <div class="perke-title">perke</div>
      <p class="perke-sub">
        Unsupervised graph-based Persian keyphrase extraction — <strong>TextRank</strong>,
        <strong>SingleRank</strong>, <strong>TopicRank</strong>, <strong>PositionRank</strong> &amp;
        <strong>MultipartiteRank</strong> with six publication-grade native RTL visualizations.
      </p>
    </div>
    <div class="perke-stats">
      <div class="perke-stat">
        <span class="perke-stat-val crimson">5 Models</span>
        <span class="perke-stat-lbl">Graph-Based NLP</span>
      </div>
      <div class="perke-stat">
        <span class="perke-stat-val amber">6 Plots</span>
        <span class="perke-stat-lbl">Native Persian RTL</span>
      </div>
      <div class="perke-stat">
        <span class="perke-stat-val mono">pip install perke</span>
        <span class="perke-stat-lbl">CLI · perke demo</span>
      </div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def _render_keyphrase_table(rows: list[dict[str, Any]]) -> None:
    """Render ranked Persian keyphrases with RTL Vazirmatn typography."""
    if not rows:
        return
    max_score = max((r["score"] for r in rows), default=1.0) or 1.0
    body_rows: list[str] = []
    for row in rows:
        pct = max(6.0, min(100.0, (row["score"] / max_score) * 100.0))
        phrase_html = html.escape(str(row["phrase"]))
        body_rows.append(
            "<tr>"
            f'<td><span class="perke-rank-badge">{row["rank"]}</span></td>'
            f'<td class="perke-phrase-cell">{phrase_html}</td>'
            '<td class="perke-score-cell">'
            '<div class="perke-score-row">'
            '<div class="perke-bar-track">'
            f'<div class="perke-bar-fill" style="width:{pct:.1f}%"></div>'
            "</div>"
            f'<span class="perke-mono-num">{row["score"]:.4f}</span>'
            "</div>"
            "</td>"
            f'<td class="perke-mono-num">{row["mentions"]}</td>'
            "</tr>"
        )

    st.markdown(
        f"""
<div class="perke-table-wrap">
  <div class="perke-table-title">
    <span>Extracted Keyphrases</span>
    <span>Vazirmatn · Native RTL</span>
  </div>
  <table class="perke-table">
    <thead>
      <tr>
        <th style="width:64px">#</th>
        <th class="rtl-col">Keyphrase (عبارت کلیدی)</th>
        <th class="num-col">Score</th>
        <th class="num-col" style="width:100px">Mentions</th>
      </tr>
    </thead>
    <tbody>
      {"".join(body_rows)}
    </tbody>
  </table>
</div>
        """,
        unsafe_allow_html=True,
    )


def _render_plot_tab(png_bytes: bytes | None, filename: str) -> None:
    """Display a full-width framed PNG plot with a download button."""
    if png_bytes is None:
        st.info("No plot available for this input.")
        return
    st.image(png_bytes, width="stretch")
    _, col_dl = st.columns([5, 1])
    with col_dl:
        st.download_button(
            label="Download PNG",
            data=png_bytes,
            file_name=filename,
            mime="image/png",
            key=f"dl_{filename}",
            width="stretch",
        )


def _apply_example(example: dict[str, Any]) -> None:
    """Load a curated Persian example into Streamlit session state."""
    st.session_state["input_text"] = example["text"]
    st.session_state["model_choice"] = example["model"]
    st.session_state["top_n"] = example["top_n"]
    st.session_state["plot_theme"] = example["plot_theme"]


def _init_state() -> None:
    """Seed initial widget state on first visit."""
    defaults: dict[str, Any] = {
        "input_text": EXAMPLE_NLP,
        "model_choice": "multipartite_rank",
        "top_n": 8,
        "plot_theme": "light",
        "normalization": "stemming",
        "max_nodes": 18,
        "remove_redundants": False,
        "normalized": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_controls() -> dict[str, Any]:
    """Render example presets, input box, primary controls, and options."""
    st.markdown(
        '<div class="perke-section-kicker">'
        "Curated Persian Examples (Click to Load)"
        "</div>",
        unsafe_allow_html=True,
    )
    ex_cols = st.columns(len(CURATED_EXAMPLES))
    for col, example in zip(ex_cols, CURATED_EXAMPLES, strict=True):
        with col:
            st.button(
                example["label"],
                key=f"example_{example['key']}",
                on_click=_apply_example,
                args=(example,),
                width="stretch",
            )

    st.text_area(
        "Persian Input Text (متن فارسی)",
        key="input_text",
        height=165,
        placeholder="متن فارسی خود را اینجا وارد کنید...",
    )

    c_model, c_topn, c_theme, c_run = st.columns(
        [3.0, 2.2, 1.9, 2.1], vertical_alignment="bottom"
    )
    with c_model:
        model_choice = st.selectbox(
            "Graph Model",
            options=list(MODEL_OPTIONS.keys()),
            format_func=lambda key: MODEL_OPTIONS[key],
            key="model_choice",
        )
    with c_topn:
        top_n = st.slider(
            "Top Keyphrases",
            min_value=3,
            max_value=15,
            step=1,
            key="top_n",
        )
    with c_theme:
        plot_theme = st.radio(
            "Plot Theme",
            options=["light", "dark"],
            format_func=lambda t: "Light" if t == "light" else "Dark",
            horizontal=True,
            key="plot_theme",
        )
    with c_run:
        st.button("Extract & Visualize", type="primary", width="stretch")

    with st.expander("Advanced Extraction & Graph Settings", expanded=False):
        adv_norm, adv_nodes, adv_flags = st.columns([2.2, 2.2, 2.4])
        with adv_norm:
            normalization_choice = st.radio(
                "Word Normalization",
                options=list(NORMALIZATION_OPTIONS.keys()),
                format_func=lambda key: NORMALIZATION_OPTIONS[key],
                horizontal=True,
                key="normalization",
            )
        with adv_nodes:
            max_nodes = st.slider(
                "Max Network Graph Nodes",
                min_value=8,
                max_value=24,
                step=1,
                key="max_nodes",
            )
        with adv_flags:
            remove_redundants = st.checkbox(
                "Remove redundant sub-phrases",
                key="remove_redundants",
            )
            normalized = st.checkbox(
                "Return canonical (normalized) forms",
                key="normalized",
            )

    return {
        "model_choice": model_choice,
        "top_n": int(top_n),
        "plot_theme": plot_theme,
        "normalization_choice": normalization_choice,
        "max_nodes": int(max_nodes),
        "remove_redundants": bool(remove_redundants),
        "normalized": bool(normalized),
    }


def _render_results(
    output: dict[str, Any],
    model_choice: str,
    plot_theme: str,
) -> None:
    """Render summary strip and clearly separated pill-styled chart tabs."""
    st.markdown(
        f'<div class="perke-summary">{output["summary_html"]}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="perke-section-kicker">'
        "Visualization Views · 6 Native Persian RTL Charts"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_highlights, tab_graph, tab_scores, tab_topics, tab_pos, tab_cmp = st.tabs(
        [
            "Highlights",
            "Network Graph",
            "Scores",
            "Topic Clusters",
            "Positions",
            "5-Model Compare",
        ]
    )

    with tab_highlights:
        _render_plot_tab(
            output["highlights_png"],
            filename=f"perke-{model_choice}-highlights-{plot_theme}.png",
        )
        _render_keyphrase_table(output["rows"])
        with st.expander("Reproducible Python Code", expanded=False):
            st.code(output["snippet"], language="python")

    with tab_graph:
        _render_plot_tab(
            output["graph_png"],
            filename=f"perke-{model_choice}-graph-{plot_theme}.png",
        )

    with tab_scores:
        _render_plot_tab(
            output["bar_png"],
            filename=f"perke-{model_choice}-scores-{plot_theme}.png",
        )

    with tab_topics:
        if output["topic_note"]:
            st.markdown(
                f'<div class="perke-topic-note">{output["topic_note"]}</div>',
                unsafe_allow_html=True,
            )
        _render_plot_tab(
            output["topics_png"],
            filename=f"perke-{model_choice}-topics-{plot_theme}.png",
        )

    with tab_pos:
        _render_plot_tab(
            output["positions_png"],
            filename=f"perke-{model_choice}-positions-{plot_theme}.png",
        )

    with tab_cmp:
        _render_plot_tab(
            output["comparison_png"],
            filename=f"perke-model-comparison-{plot_theme}.png",
        )


def main() -> None:
    """Render the interactive perke Streamlit application."""
    _init_state()
    st.markdown(CUSTOM_STYLES, unsafe_allow_html=True)
    _render_hero()

    font_family = _initialize_runtime()
    controls = _render_controls()

    cleaned = str(st.session_state["input_text"] or "").strip()
    if not cleaned:
        st.warning(
            "Please enter some Persian text above and click **Extract & Visualize**."
        )
        return

    if len(cleaned) > MAX_TEXT_CHARS:
        st.warning(
            f"Input is {len(cleaned):,} characters; trimming to"
            f" {MAX_TEXT_CHARS:,} characters for responsive interactive"
            " visualization."
        )
        cleaned = cleaned[:MAX_TEXT_CHARS]

    normalization: WordNormalizationMethod = (
        None
        if controls["normalization_choice"] == "none"
        else cast(
            Literal["stemming", "lemmatization"],
            controls["normalization_choice"],
        )
    )

    with st.spinner("Extracting keyphrases & rendering native RTL plots..."):
        output = _run_cached_pipeline(
            text=cleaned,
            model=cast(ModelName, controls["model_choice"]),
            top_n=controls["top_n"],
            theme=cast(PlotTheme, controls["plot_theme"]),
            normalization=normalization,
            remove_redundants=controls["remove_redundants"],
            normalized=controls["normalized"],
            max_nodes=controls["max_nodes"],
            font_family=font_family,
        )

    _render_results(
        output=output,
        model_choice=controls["model_choice"],
        plot_theme=controls["plot_theme"],
    )


if __name__ == "__main__":
    main()
