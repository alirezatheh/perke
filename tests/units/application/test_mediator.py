"""Unit tests for the in-process CQRS `Mediator`."""

from dataclasses import dataclass

import pytest

from perke.application.commands.base import ICommand, ICommandHandler
from perke.application.mediator import (
    HandlerAlreadyRegisteredError,
    HandlerNotFoundError,
    Mediator,
)
from perke.application.queries.base import IQuery, IQueryHandler


@dataclass(frozen=True)
class _PingCommand(ICommand):
    payload: str


class _PingCommandHandler(ICommandHandler[_PingCommand, str]):
    def handle(self, command: _PingCommand) -> str:
        """Implementation of abstract method."""
        return f"cmd:{command.payload}"


@dataclass(frozen=True)
class _PingQuery(IQuery):
    payload: str


class _PingQueryHandler(IQueryHandler[_PingQuery, str]):
    def handle(self, query: _PingQuery) -> str:
        """Implementation of abstract method."""
        return f"qry:{query.payload}"


def test_mediator_dispatches_registered_commands_and_queries() -> None:
    """Verify `Mediator` invokes registered command and query handlers."""
    mediator: Mediator[str] = Mediator()
    mediator.register_command_handler(_PingCommand, _PingCommandHandler)
    mediator.register_query_handler(_PingQuery, _PingQueryHandler)

    assert mediator.send(_PingCommand("ok")) == "cmd:ok"
    assert mediator.query(_PingQuery("ok")) == "qry:ok"


def test_mediator_rejects_duplicate_registration_and_missing_handlers() -> None:
    """Verify duplicate registration and missing handler dispatch fail."""
    mediator: Mediator[str] = Mediator()

    with pytest.raises(HandlerNotFoundError):
        mediator.send(_PingCommand("missing"))
    with pytest.raises(HandlerNotFoundError):
        mediator.query(_PingQuery("missing"))

    mediator.register_command_handler(_PingCommand, _PingCommandHandler)
    mediator.register_query_handler(_PingQuery, _PingQueryHandler)

    with pytest.raises(HandlerAlreadyRegisteredError):
        mediator.register_command_handler(_PingCommand, _PingCommandHandler)
    with pytest.raises(HandlerAlreadyRegisteredError):
        mediator.register_query_handler(_PingQuery, _PingQueryHandler)
