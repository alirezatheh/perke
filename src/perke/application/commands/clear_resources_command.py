"""CQRS command for clearing locally cached perke model resources."""

from dataclasses import dataclass
from pathlib import Path

import inject

from perke.application.commands.base import ICommandHandler
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.mediator import Mediator


@dataclass(frozen=True)
class ClearResourcesCommand:
    """Command requesting deletion of locally stored model resources."""


@Mediator.register
class ClearResourcesCommandHandler(ICommandHandler[ClearResourcesCommand, list[Path]]):
    """Handler executing `ClearResourcesCommand` via `IResourceManager`."""

    @inject.autoparams()
    def __init__(self, resource_manager: IResourceManager) -> None:
        """Initialize the handler with a resource manager dependency.

        Args:
            resource_manager: Service managing external NLP model artifacts.
        """
        self._resource_manager = resource_manager

    def handle(self, command: ClearResourcesCommand) -> list[Path]:
        """Implementation of abstract method."""
        return self._resource_manager.clear_resources()
