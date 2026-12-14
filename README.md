# perke

![perke — Graph-Based Persian Keyphrase Extraction & RTL Visualization](https://raw.githubusercontent.com/alirezatheh/perke/main/docs/assets/social-preview.png)

[![CI](https://github.com/alirezatheh/perke/actions/workflows/ci.yml/badge.svg)](https://github.com/alirezatheh/perke/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/alirezatheh/perke/branch/main/graph/badge.svg)](https://codecov.io/gh/alirezatheh/perke)
[![PyPI Version](https://img.shields.io/pypi/v/perke)](https://pypi.org/project/perke/)
[![Python Versions](https://img.shields.io/pypi/pyversions/perke)](https://pypi.org/project/perke/)
[![Documentation Status](https://readthedocs.org/projects/perke/badge/?version=stable)](https://perke.readthedocs.io/en/stable/?badge=stable)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-b91c1c?logo=streamlit&logoColor=white)](https://perke-demo.streamlit.app)
[![Hugging Face Space](https://img.shields.io/badge/Explorer-HF%20Space-d97706?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/alirezatheh/perke)

`perke` is an unsupervised Persian keyphrase extraction and native RTL visualization toolkit for Python. It implements five classic graph-based extraction models (`TextRank`, `SingleRank`, `TopicRank`, `PositionRank`, and `MultipartiteRank`) behind a Clean Architecture + CQRS pipeline, automatic Hugging Face Hub POS tagger management, a modern CLI, and six publication-grade Persian RTL plotting tools.

> **Try it in your browser:** [perke-demo.streamlit.app](https://perke-demo.streamlit.app) to paste any Persian text ([demo source](demo/)), or browse the zero-cold-start [Hugging Face Space Explorer](https://huggingface.co/spaces/alirezatheh/perke).

---

## Highlights
- **Five Graph-Based Persian Extractors**: `TextRank`, `SingleRank`, `TopicRank`, `PositionRank`, and `MultipartiteRank` with universal or Ezafe-aware Persian POS tagging, stemming/lemmatization, and redundancy filtering.
- **Six Native Persian RTL Visualizations**: horizontal keyphrase bar charts, co-occurrence/topic/multipartite network graphs, hierarchical topic cluster charts, document-position dispersion plots, multi-model comparison heatmaps, and highlighted RTL text views in both `light` and `dark` themes.
- **Smart RTL Glyph Rendering**: automatically detects Matplotlib builds linked with `libraqm` (HarfBuzz + FriBidi) to avoid double-reversing Persian letters, and falls back seamlessly to `arabic-reshaper` + `python-bidi` when `libraqm` is unavailable.
- **One-Call and Classic Step-by-Step APIs**: use `extract_keyphrases(...)` and `compare_models(...)` for concise scripts, or keep the familiar `load_text` -> `select_candidates` -> `weight_candidates` -> `get_n_best` workflow (100% backwards-compatible with `v0.4.x` imports).
- **Zero-Friction Model Caching**: downloads `roshan-research/hazm-postagger` from Hugging Face Hub on demand into `~/.cache/perke` (overridable via `PERKE_CACHE_DIR`).
- **Engineered for Reliability**: strict `mypy`, four-layer Clean Architecture with AST boundary enforcement, and 100% line and branch test coverage.

---

## Installation
Install from PyPI (supports Python 3.12–3.13, matching `hazm`):

```bash
pip install perke
```

Optionally pre-download the Hazm Persian POS tagger model from Hugging Face Hub (otherwise it downloads automatically on first run):

```bash
perke download
```

---

## Quickstart

### One-Call Extraction and Persian RTL Plotting
```python
import perke

result = perke.extract_keyphrases(
    "examples/input.txt",
    model="multipartite_rank",
    top_n=10,
)
for phrase, weight in result.keyphrases:
    print(f"{phrase}: {weight:.4f}")

# Export publication-grade Persian RTL charts (light or dark theme)
perke.plot_keyphrases(result, output_path="keyphrases.png")
perke.plot_graph(result, max_nodes=18, output_path="graph.png")
perke.plot_text_highlights(result, top_n=7, output_path="highlights.png")
```

### Multi-Model Comparison Heatmap
```python
import perke

comparison = perke.compare_models("examples/input.txt", top_n=8)
perke.plot_model_comparison(
    comparison,
    output_path="model-comparison.png",
    style=perke.PlotStyle(theme="light", dpi=200),
)
```

### Classic Step-by-Step API (Compatible with `v0.4.x`)
```python
from perke.unsupervised.graph_based import MultipartiteRank

extractor = MultipartiteRank()
extractor.load_text(
    input="examples/input.txt",
    word_normalization_method="stemming",
    universal_pos_tags=True,
)
extractor.select_candidates()
extractor.weight_candidates(alpha=1.1)

keyphrases = extractor.get_n_best(n=10)
extractor.plot_keyphrases(output_path="multipartite-keyphrases.png")
extractor.plot_topics(output_path="multipartite-topics.png")
```

---

## Persian RTL Visual Gallery
All figures below were generated directly by `perke` on [`examples/input.txt`](https://github.com/alirezatheh/perke/blob/main/examples/input.txt):

| MultipartiteRank k-Partite Topic Network                                                                                                 | TopicRank Topic-Cluster Network                                                                                                 |
|------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| ![MultipartiteRank k-Partite Topic Network](https://raw.githubusercontent.com/alirezatheh/perke/main/docs/assets/graph-network-demo.png) | ![TopicRank Topic-Cluster Network](https://raw.githubusercontent.com/alirezatheh/perke/main/docs/assets/topic-network-demo.png) |

| Keyphrase Ranking Bar Chart                                                                                                          | Five-Model Comparison Heatmap                                                                                                    |
|--------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| ![MultipartiteRank Top Persian Keyphrases](https://raw.githubusercontent.com/alirezatheh/perke/main/docs/assets/keyphrases-demo.png) | ![Five-Model Comparison Heatmap](https://raw.githubusercontent.com/alirezatheh/perke/main/docs/assets/model-comparison-demo.png) |

| Hierarchical Topic Clusters                                                                                                      | In-Context Persian RTL Highlighting                                                                                                                       |
|----------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![TopicRank Hierarchical Clusters](https://raw.githubusercontent.com/alirezatheh/perke/main/docs/assets/topic-clusters-demo.png) | ![MultipartiteRank Keyphrases Highlighted in Persian Text](https://raw.githubusercontent.com/alirezatheh/perke/main/docs/assets/text-highlights-demo.png) |

---

## Plotting Toolkit Reference
Every plotting function returns a `matplotlib.figure.Figure`, optionally saves `.png`, `.svg`, or `.pdf` via `output_path`, and accepts `PlotStyle(theme="light" | "dark", figsize=..., dpi=..., title=..., font_family=...)`:

| Function                       | Extractor Method     | CLI `--kind` | Visualization                                                                                                     |
|--------------------------------|----------------------|--------------|-------------------------------------------------------------------------------------------------------------------|
| `plot_keyphrases(result)`      | `.plot_keyphrases()` | `keyphrases` | Horizontal ranked score bar chart with occurrence counts                                                          |
| `plot_graph(result)`           | `.plot_graph()`      | `graph`      | Model-aware 2D network with shaded topic partitions, member phrases, position-bias colormap, and inspector legend |
| `plot_topics(result)`          | `.plot_topics()`     | `topics`     | Hierarchical topic clusters with member phrase summaries                                                          |
| `plot_positions(result)`       | `.plot_positions()`  | `positions`  | Normalized document-position dispersion plot for top phrases                                                      |
| `plot_model_comparison(cmp)`   | —                    | `comparison` | Normalized score and rank heatmap across extraction models                                                        |
| `plot_text_highlights(result)` | `.plot_highlights()` | `highlights` | Native RTL Persian text stream with top keyphrases highlighted                                                    |

---

## Command-Line Interface
`perke` ships a full Typer CLI (`perke` or `python -m perke`):

```bash
# Run a built-in Persian extraction demo (optionally export 3 charts)
perke demo
perke demo --output-dir ./demo-plots --theme dark

# Extract keyphrases as formatted text or JSON, with optional RTL chart export
perke extract examples/input.txt --model multipartite_rank --top-n 10
perke extract examples/input.txt --model position_rank --json
perke extract examples/input.txt --model topic_rank --plot-out bar.png

# Compare multiple models side by side and render a comparison heatmap
perke compare examples/input.txt --top-n 8 --plot-out comparison.png

# Generate any of the six Persian RTL visualizations directly
perke plot examples/input.txt --kind graph --model multipartite_rank --output graph.png
perke plot examples/input.txt --kind highlights --theme dark --output highlights.png

# Manage cached Hugging Face Hub POS tagger resources
perke download
perke clear
```

---

## Implemented Models
| Model              | CLI / API Name      | Graph Representation                      | Reference                                                                    |
|--------------------|---------------------|-------------------------------------------|------------------------------------------------------------------------------|
| `TextRank`         | `text_rank`         | Unweighted word co-occurrence graph       | [Mihalcea & Tarau, EMNLP 2004](https://aclanthology.org/W04-3252/)           |
| `SingleRank`       | `single_rank`       | Weighted word co-occurrence graph         | [Wan & Xiao, AAAI 2008](https://cdn.aaai.org/AAAI/2008/AAAI08-136.pdf)       |
| `TopicRank`        | `topic_rank`        | Complete graph of HAC topic clusters      | [Bougouin, Boudin & Daille, IJCNLP 2013](https://aclanthology.org/I13-1062/) |
| `PositionRank`     | `position_rank`     | Position-biased personalized PageRank     | [Florescu & Caragea, ACL 2017](https://aclanthology.org/P17-1102/)           |
| `MultipartiteRank` | `multipartite_rank` | Directed topic-encoded multipartite graph | [Boudin, NAACL 2018](https://aclanthology.org/N18-2105/)                     |

---

## Architecture and Documentation
- [How perke extracts keyphrases from Persian text](https://alirezatheh.github.io/blog/how-perke-finds-keyphrases-in-persian/) — Blog post walking through the pipeline, the five models and real output, including where they go wrong.
- [Software Architecture](https://github.com/alirezatheh/perke/blob/main/docs/architecture.md) — Four-layer Clean Architecture (`domain/`, `application/`, `infrastructure/`, `presentation/`), CQRS `Mediator`, and `inject` DI.
- [Testing Guide](https://github.com/alirezatheh/perke/blob/main/docs/testing.md) — TDD workflow, 100% line and branch coverage, mirrored layout, and 4-second per-test time budgets.
- [Contributing Guide](https://github.com/alirezatheh/perke/blob/main/CONTRIBUTING.md) — Formatting, linting, docstring, git, and pre-commit conventions.
- [Examples](https://github.com/alirezatheh/perke/tree/main/examples) — Runnable scripts for every extraction model plus [`examples/plotting_showcase.py`](https://github.com/alirezatheh/perke/blob/main/examples/plotting_showcase.py).
- [Read the Docs](https://perke.readthedocs.io) — Sphinx API documentation.

---

## Acknowledgements
`perke` is inspired by [pke](https://github.com/boudinfl/pke) and uses [Hazm](https://github.com/roshan-research/hazm) for Persian text preprocessing and POS tagging.
