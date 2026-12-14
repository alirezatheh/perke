# Changelog
All notable changes to this project will be documented in this file.

The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

## [0.5.4] - 2026-12-14

### Fixed
- Fixed `plot_text_highlights` drawing adjacent left-to-right tokens in reverse inside Persian text, for example `New York` as `York New`. Runs of Latin tokens, including digits and punctuation between them, are now placed left to right following UAX #9. Thanks to John6666 on the Hugging Face forum for the report.

## [0.5.3] - 2026-12-14

### Changed
- Refreshed `perke`'s light and dark plotting palettes (`THEME_PALETTES`) and `docs/assets/social-preview.png` to the Persian Pomegranate & Saffron palette.
- Preferred `Vazirmatn` in Persian RTL plot rendering when available, with automatic fallback to `.SF Arabic` (paired with a Latin sans-serif stack), `Vazir`, `Noto Naskh Arabic`, `Noto Sans Arabic`, and `DejaVu Sans`.
- Regenerated all six README showcase figures under `docs/assets/*-demo.png` in scientific light mode and updated `examples/plotting_showcase.py` to default to `theme="light"`.

### Fixed
- Stopped `filter_candidates` from dropping candidates that contain zero-width non-joiner (half-space) words such as `کتاب‌ها`, which removed them from `TopicRank` and `MultipartiteRank` before ranking. `is_alphanumeric` now accepts a ZWNJ between two letters. Regenerated the README showcase figures. Thanks to John6666 on the Hugging Face forum for the report.

## [0.5.2] - 2026-12-12

### Changed
- Switched release automation to `.github/workflows/publish.yml` using `alirezatheh/auto-bump-versions@v2`, `alirezatheh/pypi-auto-publish@v2`, and `alirezatheh/github-auto-publish@v2` with `[tool.bumpver]` in `pyproject.toml`.
- Aligned CQRS `Mediator` with `@Mediator.register` decorator registration and static `Mediator.send`/`send_async` dispatch, removing `Mediator` wiring from `DIContainer`.

## [0.5.1] - 2026-12-11
### Changed
- Fixed Persian orthography (ezafe hamza and ZWNJ spacing) in `examples/input.txt` and regenerated all six `docs/assets/*-demo.png` showcase figures.
- Widened network topic-inspector title truncation (22 -> 28 characters) and allowed the RTL highlight legend bar to display all fitting keyphrase pills instead of capping at 5.

## [0.5.0] - 2026-12-11
### Added
- Added six publication-grade Persian RTL visualization tools (`plot_keyphrases`, `plot_graph`, `plot_topics`, `plot_positions`, `plot_model_comparison`, `plot_text_highlights`) with `light`/`dark` themes, `PlotStyle`, extractor `.plot_*()` convenience methods, model-aware network rendering (shaded `TopicRank` topic clusters with member spokes, `MultipartiteRank` k-partite topic partitions with alpha-boosted leads, `PositionRank` personalized PageRank + position-bias colormap, and `TextRank`/`SingleRank` surface-form co-occurrence communities with inspector panels), and automatic `libraqm` vs `arabic-reshaper`/`python-bidi` RTL shaping detection.
- Added high-level `extract_keyphrases(...)`, `compare_models(...)`, `download_resources(...)`, and `clear_resources(...)` facade helpers plus structured `ExtractionResult` and `ModelComparisonResult` models.
- Added modern Typer CLI commands: `perke extract`, `perke compare`, `perke plot`, `perke demo`, `perke download`, and `perke clear`.
- Added Python `3.12` and `3.13` support, strict `mypy` typing (`py.typed`), Hatchling `src/` packaging, OIDC trusted publishing workflow, and 100% line and branch test coverage.
- Added `docs/architecture.md`, `docs/testing.md`, `examples/plotting_showcase.py`, and Persian RTL showcase figures under `docs/assets/`.

### Changed
- Refactored the codebase to a four-layer Clean Architecture (`domain/`, `application/`, `infrastructure/services/`, `presentation/`) with CQRS `Mediator` and `inject` dependency injection while keeping backwards-compatible `v0.4.x` import shims.
- Migrated Hazm POS tagger model downloads to Hugging Face Hub (`roshan-research/hazm-postagger`) cached in `~/.cache/perke` (configurable via `PERKE_CACHE_DIR`).
- Updated pre-commit hooks, CI workflows, and `CONTRIBUTING.md` to enforce Black preview, isort, Flake8 Google docstrings, Bandit, strict Mypy, test layout mirroring, and 4-second test time budgets.

### Fixed
- Fixed reversed `(weight, keyphrase)` unpacking and invalid keyword arguments (`window`, `maximum_word_number`) across the scripts in `examples/unsupervised/graph_based/`.

## [0.4.4] - 2023-06-25
### Added
- Added
  [`resources`](https://github.com/alirezatheh/perke/tree/main/perke/resources)'s
  README.md to distributed package for clearance.

## [0.4.3] - 2023-06-24
### Fixed
- Fixed a bug with
  [`resources`](https://github.com/alirezatheh/perke/tree/main/perke/resources)
  directory

## [0.4.2] - 2023-06-22
### Added
- Added support for Python `3.11`
- Brought Windows tests back

### Changed
- Adopted Perke with all changes in
  [Hazm](https://github.com/roshan-research/hazm) `0.9` release

## [0.4.1] - 2023-03-15
### Fixed
- Fixed a version issue on PyPI


## [0.4.0] - 2023-03-15
### Added
- Added support for Python `3.10`
- Added [Rich](https://github.com/Textualize/rich) integration to beatify CLI
  outputs
- Added [BumpVer](https://github.com/mbarkhau/bumpver) config
- Added publish workflow
- Added [Dependabot](https://docs.github.com/en/code-security/dependabot)
  config
- Added `CHANGELOG.md`

### Changed
- Changed code style to [Black](https://github.com/psf/black)
- Changed documentation theme to [Furo](https://github.com/pradyunsg/furo)
- Updated ReadtheDocs config to version `2`
- Revised documentation
- Changed CI from Travis CI to GitHub workflows

### Removed
- Removed Windows tests since [Hazm](https://github.com/roshan-research/hazm)
  runs on WSL and WSL tests is same as Linux

### Fixed
- Removed type hints from docstrings
- Added `MANIFEST.in` to include extras requirements in source builds
- Fixed an unicode decode error in Windows
- Avoided GitHub rate limit when running tests


## [0.3.5] - 2022-08-19
### Changed
- Improved CLI performance


## [0.3.4] - 2021-08-16
### Added
- First version of CLI added


[Unreleased]: https://github.com/alirezatheh/perke/compare/v0.5.4...HEAD
[0.5.4]: https://github.com/alirezatheh/perke/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/alirezatheh/perke/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/alirezatheh/perke/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/alirezatheh/perke/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/alirezatheh/perke/compare/v0.4.4...v0.5.0
[0.4.4]: https://github.com/alirezatheh/perke/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/alirezatheh/perke/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/alirezatheh/perke/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/alirezatheh/perke/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/alirezatheh/perke/compare/v0.3.5...v0.4.0
[0.3.5]: https://github.com/alirezatheh/perke/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/alirezatheh/perke/releases/tag/v0.3.4
