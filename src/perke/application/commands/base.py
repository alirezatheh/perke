"""Base interfaces for CQRS commands and command handlers."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

TCommand = TypeVar("TCommand", bound="ICommand")
TResult = TypeVar("TResult")


class ICommand(ABC):
    """Marker base class for state-changing or side-effecting commands."""


class ICommandHandler(ABC, Generic[TCommand, TResult]):
    """Abstract handler executing a single `ICommand` type."""

    @abstractmethod
    def handle(self, command: TCommand) -> TResult:
        """Execute `command` and return its result.

        Args:
            command: Command payload to execute.

        Returns:
            Command execution result.
        """
