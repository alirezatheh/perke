"""In-process CQRS mediator routing commands and queries to handlers."""

from typing import Any, Generic, TypeVar

from perke.application.commands.base import ICommand, ICommandHandler
from perke.application.queries.base import IQuery, IQueryHandler

TResult = TypeVar("TResult")


class MediatorError(Exception):
    """Base exception for mediator registration and dispatch errors."""


class HandlerAlreadyRegisteredError(MediatorError):
    """Raised when registering a duplicate handler for the same request."""


class HandlerNotFoundError(MediatorError):
    """Raised when no handler is registered for a dispatched request."""


class Mediator(Generic[TResult]):
    """Dispatches `ICommand` and `IQuery` instances to registered handlers."""

    def __init__(self) -> None:
        """Initialize empty command and query handler registries."""
        self._command_handlers: dict[
            type[ICommand], type[ICommandHandler[Any, Any]]
        ] = {}
        self._query_handlers: dict[type[IQuery], type[IQueryHandler[Any, Any]]] = {}

    def register_command_handler(
        self,
        command_type: type[ICommand],
        handler_type: type[ICommandHandler[Any, Any]],
    ) -> None:
        """Register a handler class for `command_type`.

        Args:
            command_type: Concrete `ICommand` subclass.
            handler_type: Handler class implementing `ICommandHandler`.

        Raises:
            HandlerAlreadyRegisteredError: When `command_type` already has a
                registered handler.
        """
        if command_type in self._command_handlers:
            raise HandlerAlreadyRegisteredError(
                f"Command handler already registered for {command_type.__name__}."
            )
        self._command_handlers[command_type] = handler_type

    def register_query_handler(
        self,
        query_type: type[IQuery],
        handler_type: type[IQueryHandler[Any, Any]],
    ) -> None:
        """Register a handler class for `query_type`.

        Args:
            query_type: Concrete `IQuery` subclass.
            handler_type: Handler class implementing `IQueryHandler`.

        Raises:
            HandlerAlreadyRegisteredError: When `query_type` already has a
                registered handler.
        """
        if query_type in self._query_handlers:
            raise HandlerAlreadyRegisteredError(
                f"Query handler already registered for {query_type.__name__}."
            )
        self._query_handlers[query_type] = handler_type

    def send(self, command: ICommand) -> Any:
        """Instantiate and execute the handler registered for `command`.

        Args:
            command: Command instance to dispatch.

        Returns:
            Result returned by the command handler.

        Raises:
            HandlerNotFoundError: When no handler is registered for the
                command type.
        """
        handler_type = self._command_handlers.get(type(command))
        if handler_type is None:
            raise HandlerNotFoundError(
                f"No command handler registered for {type(command).__name__}."
            )
        handler = handler_type()
        return handler.handle(command)

    def query(self, query: IQuery) -> Any:
        """Instantiate and execute the handler registered for `query`.

        Args:
            query: Query instance to dispatch.

        Returns:
            Result returned by the query handler.

        Raises:
            HandlerNotFoundError: When no handler is registered for the query
                type.
        """
        handler_type = self._query_handlers.get(type(query))
        if handler_type is None:
            raise HandlerNotFoundError(
                f"No query handler registered for {type(query).__name__}."
            )
        handler = handler_type()
        return handler.handle(query)
