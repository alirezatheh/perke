"""Composition root wiring Clean Architecture layers with `inject`."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import inject

from perke.application.commands.clear_resources_command import (
    ClearResourcesCommand,
    ClearResourcesCommandHandler,
)
from perke.application.commands.download_resources_command import (
    DownloadResourcesCommand,
    DownloadResourcesCommandHandler,
)
from perke.application.commands.render_plot_command import (
    RenderPlotCommand,
    RenderPlotCommandHandler,
)
from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.application.queries.chunk_grammar_query import (
    ChunkGrammarQuery,
    ChunkGrammarQueryHandler,
)
from perke.application.queries.compare_models_query import (
    CompareModelsQuery,
    CompareModelsQueryHandler,
)
from perke.application.queries.extract_keyphrases_query import (
    ExtractKeyphrasesQuery,
    ExtractKeyphrasesQueryHandler,
)
from perke.application.queries.preprocess_text_query import (
    PreprocessTextQuery,
    PreprocessTextQueryHandler,
)
from perke.infrastructure.services.hazm_text_preprocessor import HazmTextPreprocessor
from perke.infrastructure.services.hf_resource_manager import HuggingFaceResourceManager
from perke.infrastructure.services.matplotlib_keyphrase_plotter import (
    MatplotlibKeyphrasePlotter,
)
from perke.infrastructure.services.nltk_grammar_chunker import NltkGrammarChunker


@dataclass
class DIContainer:
    """Explicit container holding interface-to-adapter bindings for `perke`."""

    mediator: Mediator[Any]
    resource_manager: IResourceManager
    text_preprocessor: ITextPreprocessor
    grammar_chunker: IGrammarChunker
    keyphrase_plotter: IKeyphrasePlotter


_default_container: DIContainer | None = None


def register_handlers(mediator: Mediator[Any]) -> Mediator[Any]:
    """Register all CQRS command and query handlers on `mediator`.

    Args:
        mediator: Mediator instance to populate.

    Returns:
        The populated `mediator`.
    """
    mediator.register_command_handler(
        DownloadResourcesCommand,
        DownloadResourcesCommandHandler,
    )
    mediator.register_command_handler(
        ClearResourcesCommand,
        ClearResourcesCommandHandler,
    )
    mediator.register_command_handler(
        RenderPlotCommand,
        RenderPlotCommandHandler,
    )
    mediator.register_query_handler(
        PreprocessTextQuery,
        PreprocessTextQueryHandler,
    )
    mediator.register_query_handler(
        ChunkGrammarQuery,
        ChunkGrammarQueryHandler,
    )
    mediator.register_query_handler(
        ExtractKeyphrasesQuery,
        ExtractKeyphrasesQueryHandler,
    )
    mediator.register_query_handler(
        CompareModelsQuery,
        CompareModelsQueryHandler,
    )
    return mediator


def create_default_container() -> DIContainer:
    """Build a fresh `DIContainer` wired with production adapters."""
    resource_manager = HuggingFaceResourceManager()
    text_preprocessor = HazmTextPreprocessor(resource_manager=resource_manager)
    grammar_chunker = NltkGrammarChunker()
    keyphrase_plotter = MatplotlibKeyphrasePlotter()
    mediator = register_handlers(Mediator())
    return DIContainer(
        mediator=mediator,
        resource_manager=resource_manager,
        text_preprocessor=text_preprocessor,
        grammar_chunker=grammar_chunker,
        keyphrase_plotter=keyphrase_plotter,
    )


def get_default_container() -> DIContainer:
    """Return the process-wide default `DIContainer`, creating it lazily."""
    global _default_container
    if _default_container is None:
        _default_container = create_default_container()
    return _default_container


def get_bindings(
    container: DIContainer | None = None,
) -> Callable[[inject.Binder], None]:
    """Create an `inject` binder callback from `container`.

    Args:
        container: Optional container override; uses default when omitted.

    Returns:
        Binder callback passed to `inject.configure` or
        `inject.clear_and_configure`.
    """
    active = container if container is not None else get_default_container()

    def _bind(binder: inject.Binder) -> None:
        binder.bind(Mediator, active.mediator)
        binder.bind(IResourceManager, active.resource_manager)
        binder.bind(ITextPreprocessor, active.text_preprocessor)
        binder.bind(IGrammarChunker, active.grammar_chunker)
        binder.bind(IKeyphrasePlotter, active.keyphrase_plotter)

    return _bind


def ensure_configured(container: DIContainer | None = None) -> None:
    """Ensure `inject` is configured before dispatching through `Mediator`."""
    if not inject.is_configured():
        inject.configure(get_bindings(container))


def get_mediator() -> Mediator[Any]:
    """Return the active `Mediator` instance, configuring DI if needed."""
    ensure_configured()
    return inject.instance(Mediator)


@contextmanager
def override_dependencies(container: DIContainer) -> Iterator[DIContainer]:
    """Temporarily replace `inject` bindings inside a `with` block.

    Args:
        container: Container whose bindings should be active inside the block.

    Yields:
        The active `container`.
    """
    inject.clear_and_configure(get_bindings(container))
    try:
        yield container
    finally:
        inject.clear_and_configure(get_bindings(get_default_container()))
