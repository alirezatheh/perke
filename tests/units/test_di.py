"""Unit tests for the `inject`-based composition root in `perke.di`."""

from unittest.mock import MagicMock

import inject

import perke.di as di_module
from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.application.mediator import Mediator
from perke.di import (
    DIContainer,
    create_default_container,
    ensure_configured,
    get_bindings,
    get_default_container,
    get_mediator,
    override_dependencies,
    register_handlers,
)


def test_default_container_lazy_creation_and_ensure_configured() -> None:
    """Verify lazy default container creation and idempotent DI setup."""
    previous = di_module._default_container
    try:
        di_module._default_container = None
        inject.clear()

        container = get_default_container()
        assert get_default_container() is container

        ensure_configured()
        assert inject.is_configured()
        assert get_mediator() is container.mediator
        ensure_configured()
    finally:
        di_module._default_container = previous
        inject.clear_and_configure(get_bindings(get_default_container()))


def test_override_dependencies_temporarily_swaps_bindings() -> None:
    """Verify `override_dependencies` isolates and restores DI bindings."""
    ensure_configured()
    default_container = get_default_container()

    custom_container = DIContainer(
        mediator=register_handlers(Mediator()),
        resource_manager=MagicMock(spec=IResourceManager),
        text_preprocessor=MagicMock(spec=ITextPreprocessor),
        grammar_chunker=MagicMock(spec=IGrammarChunker),
        keyphrase_plotter=MagicMock(spec=IKeyphrasePlotter),
    )

    with override_dependencies(custom_container) as active:
        assert active is custom_container
        assert inject.instance(IResourceManager) is custom_container.resource_manager
        assert inject.instance(Mediator) is custom_container.mediator

    assert inject.instance(Mediator) is default_container.mediator
    assert isinstance(create_default_container(), DIContainer)
