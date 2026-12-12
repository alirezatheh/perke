"""Base interface for CQRS command handlers."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

TCommand = TypeVar("TCommand")
TResult = TypeVar("TResult")


class ICommandHandler(ABC, Generic[TCommand, TResult]):
    """Abstract handler executing a single command request type."""

    @abstractmethod
    def handle(self, command: TCommand) -> TResult:
        """Execute `command` and return its result.

        Args:
            command: Command payload to execute.

        Returns:
            Command execution result.
        """
