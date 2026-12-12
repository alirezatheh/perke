# Software Architecture

`perke` targets Python 3.12–3.13 (default `3.13` in `.python-version`, matching `hazm`'s runtime range) and follows a four-layer Clean Architecture (`domain/`, `application/`, `infrastructure/`, `presentation/`) combined with CQRS (`commands/`, `queries/`, `Mediator`), abstract external-service interfaces (`application/interfaces/`), and an `inject` composition root (`di.py`). Pure graph-based NLP extraction algorithms, candidate selection, hierarchical topic clustering, and visualization data builders live in `domain/`; use-case commands, queries, and service contracts live in `application/`; concrete wrappers around external libraries (`huggingface_hub`, `hazm`, `nltk`, `matplotlib` + `arabic_reshaper` + `python-bidi`) live in `infrastructure/services/`; and the Python extractor API, plotting facade, and Typer CLI live in `presentation/`.

---

## Dependency Rule
Dependencies point strictly inward toward higher-level domain logic:

```text
presentation/    -->  application/  -->  domain/
                          ^
infrastructure/  ---------+
```

- `domain/` contains domain exceptions, types, immutable/structured models (`Sentence`, `Candidate`, `ExtractionResult`, `ModelComparisonResult`), pure graph-based ranking algorithms (`TextRank`, `SingleRank`, `TopicRank`, `PositionRank`, `MultipartiteRank`), candidate selection/filtering, and pure plot data builders (`plot_domain_service.py`). Scientific built-ins (`numpy`, `scipy`, `networkx`) are allowed directly in `domain/`, while outer layers (`application/`, `infrastructure/`, `presentation/`) and external I/O or NLP/plotting libraries (`hazm`, `nltk`, `huggingface_hub`, `matplotlib`, `arabic_reshaper`, `bidi`, `typer`, `inject`) are strictly forbidden.
- `application/` contains ONLY `mediator.py`, `commands/`, `queries/`, `interfaces/`, and `__init__.py` (zero `application/services/`). Every side-effecting action (downloading models, clearing cache, rendering figures) is an `ICommandHandler` under `commands/`, and every read/extraction workflow (preprocessing, grammar chunking, extracting keyphrases, comparing models) is an `IQueryHandler` under `queries/`. Handlers depend only on `domain/` and abstract interfaces in `application/interfaces/`, resolved via `inject.autoparams()`.
- `infrastructure/services/` wraps ONLY genuine external libraries implementing `application/interfaces/`: `HuggingFaceResourceManager` (`huggingface_hub`), `HazmTextPreprocessor` (`hazm`), `NltkGrammarChunker` (`nltk`), and `MatplotlibKeyphrasePlotter` (`matplotlib`, `arabic_reshaper`, `python-bidi`). Because `perke` uses no database, there is intentionally no `infrastructure/repositories/` package.
- `di.py` is the single composition root wiring concrete infrastructure services into `inject` (`DIContainer`, `create_default_container`, `ensure_configured`, `override_dependencies`).
- `presentation/` provides the public Python extractors (`TextRank`, `SingleRank`, `TopicRank`, `PositionRank`, `MultipartiteRank`), high-level helpers (`extract_keyphrases`, `compare_models`), top-level plotting functions (`plot_keyphrases`, `plot_graph`, `plot_topics`, `plot_positions`, `plot_model_comparison`, `plot_text_highlights`), and the modern Typer CLI (`perke`). Thin compatibility shims under `src/perke/{base,unsupervised,cli}/` preserve all `v0.4.x` import paths.

These boundaries are enforced automatically by AST checks in `tests/units/domain/test_architecture_boundaries.py`.

---

## Layer Responsibilities

### Domain (`src/perke/domain/`)
Pure Persian keyphrase extraction algorithms, data models, and plot data preparation:

- `exceptions.py` — Domain exception hierarchy (`PerkeError`, `InvalidParameterError`, `ExtractionError`, `ResourceNotFoundError`, `PlotError`).
- `types.py` — Shared domain literals, Persian punctuation/POS tag constants, default NP grammar, and runtime-safe `GraphType`/`DiGraphType` aliases.
- `models.py` — Core domain entities (`Sentence`, `Candidate`, `ExtractionResult`, `ModelComparisonResult`).
- `candidate_domain_service.py` — Longest sequence selection, span-based selection, stopword/punctuation/length filtering, redundancy detection, and `select_n_best`.
- `ranking_domain_service.py` — Pure `numpy`/`scipy`/`networkx` implementations of `TextRank`, `SingleRank`, `TopicRank`, `PositionRank`, and `MultipartiteRank`, including hierarchical agglomerative clustering and alpha-weighted multipartite edge updates.
- `plotting.py` — Pure immutable view models (`PlotStyle`, `KeyphraseBarChartData`, `GraphNetworkPlotData`, `TopicClusterPlotData`, `PositionDistributionPlotData`, `ModelComparisonPlotData`, `TextHighlightPlotData`).
- `plot_domain_service.py` — Pure builders transforming `ExtractionResult` and `ModelComparisonResult` into deterministic, renderer-agnostic plot payloads (including deterministic graph layouts and normalized multi-model score matrices).

### Application (`src/perke/application/`)
Pure CQRS orchestration with `Mediator`, `commands/`, `queries/`, and `interfaces/`:

- `mediator.py` — In-process CQRS `Mediator` using `@Mediator.register` decorator registration and unified static `Mediator.send`/`send_async` dispatch (`InvalidHandlerError`, `HandlerNotFoundError`, `InvalidRequestError`).
- `interfaces/` — Abstract service ports: `IResourceManager`, `ITextPreprocessor`, `IGrammarChunker`, and `IKeyphrasePlotter`.
- `commands/` — Side-effecting handlers: `DownloadResourcesCommandHandler`, `ClearResourcesCommandHandler`, and `RenderPlotCommandHandler`.
- `queries/` — Read/analysis handlers: `PreprocessTextQueryHandler`, `ChunkGrammarQueryHandler`, `ExtractKeyphrasesQueryHandler`, and `CompareModelsQueryHandler`.

### Infrastructure (`src/perke/infrastructure/services/`)
Concrete adapters around external libraries:

- `hf_resource_manager.py` — Downloads and caches `roshan-research/hazm-postagger` (`pos_tagger.model`) via `huggingface_hub` under `PERKE_CACHE_DIR` or `~/.cache/perke`.
- `hazm_text_preprocessor.py` — Wraps Hazm's `Normalizer`, `sent_tokenize`, `word_tokenize`, `Stemmer`, `Lemmatizer`, `POSTagger`, and `stopwords_list` with per-mode tagger caching.
- `nltk_grammar_chunker.py` — Wraps `nltk.RegexpParser` to parse Persian noun-phrase grammar chunks into inclusive token spans.
- `matplotlib_keyphrase_plotter.py` — Renders all six Persian RTL visualizations with `light` and `dark` themes, Vazirmatn/DejaVu Sans font discovery, and automatic native `libraqm` detection with fallback to `arabic_reshaper` + `python-bidi` on builds without `libraqm`.

### Composition Root and Presentation (`src/perke/di.py`, `src/perke/presentation/`)
- `di.py` — Wires `HuggingFaceResourceManager`, `HazmTextPreprocessor`, `NltkGrammarChunker`, and `MatplotlibKeyphrasePlotter` into `inject`, providing `override_dependencies(...)` for fast isolated unit testing.
- `presentation/extractors.py` — Classic step-by-step `Extractor` subclasses (extended with `.to_result()` and `.plot_*()` convenience methods) plus one-call `extract_keyphrases(...)`, `compare_models(...)`, `download_resources(...)`, and `clear_resources(...)`.
- `presentation/plotting.py` — Top-level `plot_keyphrases`, `plot_graph`, `plot_topics`, `plot_positions`, `plot_model_comparison`, and `plot_text_highlights` functions.
- `presentation/cli.py` — Typer CLI providing `perke extract`, `perke compare`, `perke plot`, `perke demo`, `perke download`, and `perke clear`.

---

## Module Map
| Module                                                              | Layer            | Responsibility                                                               | Allowed Internal Imports                            |
|---------------------------------------------------------------------|------------------|------------------------------------------------------------------------------|-----------------------------------------------------|
| `src/perke/domain/exceptions.py`                                    | Domain           | Domain exception hierarchy                                                   | None                                                |
| `src/perke/domain/types.py`                                         | Domain           | Type aliases, Persian NLP constants, and model metadata                      | None                                                |
| `src/perke/domain/models.py`                                        | Domain           | `Sentence`, `Candidate`, `ExtractionResult`, `ModelComparisonResult`         | `perke.domain.types`                                |
| `src/perke/domain/candidate_domain_service.py`                      | Domain           | Candidate selection, lexical filtering, redundancy removal, top-N            | `perke.domain.{exceptions,models,types}`            |
| `src/perke/domain/ranking_domain_service.py`                        | Domain           | Pure graph-based extraction and hierarchical topic clustering algorithms     | `perke.domain.*`                                    |
| `src/perke/domain/plotting.py`                                      | Domain           | Renderer-agnostic immutable visualization view models                        | `perke.domain.types`                                |
| `src/perke/domain/plot_domain_service.py`                           | Domain           | Pure plot payload builders for all six Persian RTL visualizations            | `perke.domain.*`                                    |
| `src/perke/application/mediator.py`                                 | Application      | In-process CQRS `Mediator` with `@Mediator.register` and `send`/`send_async` | `perke.application.{commands,queries}.*` (lazy)     |
| `src/perke/application/interfaces/*.py`                             | Application      | Abstract external-service ports (`IResourceManager`, etc.)                   | `perke.domain.*`                                    |
| `src/perke/application/commands/*.py`                               | Application      | Resource download/clear and plot rendering command handlers                  | `perke.domain.*`, `perke.application.interfaces.*`  |
| `src/perke/application/queries/*.py`                                | Application      | Preprocessing, chunking, extraction, and model comparison query handlers     | `perke.domain.*`, `perke.application.interfaces.*`  |
| `src/perke/infrastructure/services/hf_resource_manager.py`          | Infrastructure   | Hugging Face Hub POS tagger download and local cache management              | `perke.domain.*`, `perke.application.interfaces.*`  |
| `src/perke/infrastructure/services/hazm_text_preprocessor.py`       | Infrastructure   | Hazm Persian normalization, tokenization, stemming/lemmatization, POS        | `perke.domain.*`, `perke.application.interfaces.*`  |
| `src/perke/infrastructure/services/nltk_grammar_chunker.py`         | Infrastructure   | NLTK `RegexpParser` Persian noun-phrase chunking                             | `perke.domain.*`, `perke.application.interfaces.*`  |
| `src/perke/infrastructure/services/matplotlib_keyphrase_plotter.py` | Infrastructure   | Matplotlib Persian RTL figure rendering with `libraqm`/fallback shaping      | `perke.domain.*`, `perke.application.interfaces.*`  |
| `src/perke/di.py`                                                   | Composition Root | `inject` DI container wiring and test override context manager               | All layers except `presentation/`                   |
| `src/perke/presentation/{extractors,plotting,cli}.py`               | Presentation     | Public Python extractors, plotting facade, and Typer CLI                     | `perke.domain.*`, `perke.application.*`, `perke.di` |
| `src/perke/__init__.py`                                             | Public Facade    | Flat public re-exports for extractors, models, helpers, and plotters         | Public symbols across `domain/` and `presentation/` |

---

## Read More
- [The Clean Architecture](https://blog.cleancoder.com/uncle-bob/2012/08/13/the-clean-architecture.html) — Robert C. Martin's overview of concentric layers and the Dependency Rule.
- [Testing Guide](testing.md) — TDD workflow, 100% line and branch coverage, mirrored layout, time budgets, and complexity tooling.
- [Contributing Guide](../CONTRIBUTING.md) — Formatting, linting, git, and pre-commit conventions for `perke`.
