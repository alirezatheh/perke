"""Base interfaces for CQRS queries and query handlers."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

TQuery = TypeVar("TQuery", bound="IQuery")
TResult = TypeVar("TResult")


class IQuery(ABC):
    """Marker base class for read-only CQRS queries."""


class IQueryHandler(ABC, Generic[TQuery, TResult]):
    """Abstract handler executing a single `IQuery` type."""

    @abstractmethod
    def handle(self, query: TQuery) -> TResult:
        """Execute `query` and return its result.

        Args:
            query: Query payload to evaluate.

        Returns:
            Query result.
        """
