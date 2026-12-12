"""Unit tests for the in-process CQRS `Mediator`."""

import asyncio
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import pytest

from perke.application import mediator as mediator_module
from perke.application.commands.base import ICommandHandler
from perke.application.mediator import (
    HandlerNotFoundError,
    InvalidHandlerError,
    InvalidRequestError,
    Mediator,
    ensure_handlers_registered,
    register_handlers,
)
from perke.application.queries.base import IQueryHandler


@dataclass(frozen=True)
class _PingCommand:
    payload: str


@dataclass(frozen=True)
class _PingQuery:
    payload: str


@dataclass(frozen=True)
class _UnknownRequest:
    pass


@pytest.fixture(autouse=True)
def _restore_handlers() -> Generator[None, None, None]:
    snapshot = dict(mediator_module.__handlers__)
    yield
    mediator_module.__handlers__.clear()
    mediator_module.__handlers__.update(snapshot)


def test_mediator_dispatches_registered_commands_and_queries() -> None:
    """Verify `Mediator` invokes registered command and query handlers."""

    @Mediator.register
    class _PingCommandHandler(ICommandHandler[_PingCommand, str]):
        def handle(self, command: _PingCommand) -> str:
            """Implementation of abstract method."""
            return f"cmd:{command.payload}"

    @Mediator.register
    class _DuplicateHandler(ICommandHandler[_PingCommand, str]):
        def handle(self, command: _PingCommand) -> str:
            """Implementation of abstract method."""
            return "ignored"

    @Mediator.register
    class _AsyncPingQueryHandler(IQueryHandler[_PingQuery, Any]):
        async def handle(self, query: _PingQuery) -> str:
            """Implementation of abstract method."""
            return f"qry:{query.payload}"

    assert Mediator.registered_handlers()[_PingCommand] is _PingCommandHandler
    assert _DuplicateHandler is not _PingCommandHandler
    assert Mediator.send(_PingCommand("ok")) == "cmd:ok"
    assert asyncio.run(Mediator.send_async(_PingCommand("ok"))) == "cmd:ok"
    assert asyncio.run(Mediator.send_async(_PingQuery("ok"))) == "qry:ok"
    with pytest.raises(InvalidHandlerError):
        Mediator.send(_PingQuery("ok"))


def test_mediator_validation_and_builtin_registration() -> None:
    """Verify validation errors and built-in handler re-registration."""
    with pytest.raises(InvalidHandlerError):
        Mediator.register("not-a-class")  # type: ignore[type-var]

    class _MissingHandle:
        pass

    class _NonFuncHandle:
        handle = 123

    class _WrongArity:
        def handle(self) -> None:
            return None

    class _UntypedRequest:
        def handle(self, request: Any) -> None:
            del request

    for bad in (_MissingHandle, _NonFuncHandle, _WrongArity, _UntypedRequest):
        with pytest.raises(InvalidHandlerError):
            Mediator.register(bad)

    with pytest.raises(InvalidRequestError):
        Mediator.send(None)
    with pytest.raises(HandlerNotFoundError):
        Mediator.send(_UnknownRequest())

    mediator_module.__handlers__.clear()
    ensure_handlers_registered()
    assert len(Mediator.registered_handlers()) == 7
    register_handlers()
    ensure_handlers_registered()
    assert len(Mediator.registered_handlers()) == 7
