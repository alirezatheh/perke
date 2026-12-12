"""CQRS command for downloading Persian POS tagger model resources."""

from dataclasses import dataclass
from pathlib import Path

import inject

from perke.application.commands.base import ICommandHandler
from perke.application.interfaces.resource_manager import IResourceManager
from perke.application.mediator import Mediator


@dataclass(frozen=True)
class DownloadResourcesCommand:
    """Command requesting download of external NLP model resources.

    Attributes:
        force: Whether to re-download even when already cached locally.
    """

    force: bool = False


@Mediator.register
class DownloadResourcesCommandHandler(ICommandHandler[DownloadResourcesCommand, Path]):
    """Handler executing `DownloadResourcesCommand` via `IResourceManager`."""

    @inject.autoparams()
    def __init__(self, resource_manager: IResourceManager) -> None:
        """Initialize the handler with a resource manager dependency.

        Args:
            resource_manager: Service managing external NLP model artifacts.
        """
        self._resource_manager = resource_manager

    def handle(self, command: DownloadResourcesCommand) -> Path:
        """Implementation of abstract method."""
        return self._resource_manager.download_resources(force=command.force)
