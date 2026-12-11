"""Service interface for managing downloaded NLP model resources."""

from abc import ABC, abstractmethod
from pathlib import Path


class IResourceManager(ABC):
    """Port for downloading, locating, and clearing external NLP models."""

    @abstractmethod
    def has_pos_tagger_model(self) -> bool:
        """Return whether the POS tagger model file is available locally."""

    @abstractmethod
    def ensure_pos_tagger_model(self) -> Path:
        """Return local path to the POS tagger model, downloading if needed.

        Returns:
            Path to the locally cached POS tagger model file.
        """

    @abstractmethod
    def download_resources(self, force: bool = False) -> Path:
        """Download required Persian POS tagger resources.

        Args:
            force: Whether to force a fresh download even if cached.

        Returns:
            Path to the downloaded POS tagger model file.
        """

    @abstractmethod
    def clear_resources(self) -> list[Path]:
        """Remove locally stored model artifacts managed by perke.

        Returns:
            List of removed file paths.
        """
