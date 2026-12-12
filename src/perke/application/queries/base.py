"""Base interface for CQRS query handlers."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

TQuery = TypeVar("TQuery")
TResult = TypeVar("TResult")


class IQueryHandler(ABC, Generic[TQuery, TResult]):
    """Abstract handler executing a single query request type."""

    @abstractmethod
    def handle(self, query: TQuery) -> TResult:
        """Execute `query` and return its result.

        Args:
            query: Query payload to evaluate.

        Returns:
            Query result.
        """
