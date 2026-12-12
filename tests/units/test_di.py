"""Unit tests for the `inject`-based composition root in `perke.di`."""

from unittest.mock import MagicMock

import inject

import perke.di as di_module
from perke.application.interfaces.grammar_chunker import IGrammarChunker
from perke.application.interfaces.keyphrase_plotter import IKeyphrasePlotter
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.interfaces.text_preprocessor import ITextPreprocessor
from perke.di import (
    DIContainer,
    create_default_container,
    ensure_configured,
    get_bindings,
    get_default_container,
    override_dependencies,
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
        assert inject.instance(IResourceManager) is container.resource_manager
        ensure_configured()
    finally:
        di_module._default_container = previous
        inject.clear_and_configure(get_bindings(get_default_container()))


def test_override_dependencies_temporarily_swaps_bindings() -> None:
    """Verify `override_dependencies` isolates and restores DI bindings."""
    ensure_configured()
    default_container = get_default_container()

    custom_container = DIContainer(
        resource_manager=MagicMock(spec=IResourceManager),
        text_preprocessor=MagicMock(spec=ITextPreprocessor),
        grammar_chunker=MagicMock(spec=IGrammarChunker),
        keyphrase_plotter=MagicMock(spec=IKeyphrasePlotter),
    )

    with override_dependencies(custom_container) as active:
        assert active is custom_container
        assert inject.instance(IResourceManager) is custom_container.resource_manager
        assert inject.instance(ITextPreprocessor) is custom_container.text_preprocessor

    assert inject.instance(IResourceManager) is default_container.resource_manager
    assert isinstance(create_default_container(), DIContainer)
