"""Hugging Face Hub resource manager for Hazm Persian POS tagger models."""

import logging
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from perke.application.interfaces.resource_manager import IResourceManager
from perke.domain.exceptions import ResourceNotFoundError

logger = logging.getLogger(__name__)

DEFAULT_HF_REPO_ID = "roshan-research/hazm-postagger"
_SHA = "0a50b839a732ae10d600b69de67349079c3268e9"  # pragma: allowlist secret
DEFAULT_HF_REVISION = _SHA
DEFAULT_MODEL_FILENAME = "pos_tagger.model"
CACHE_DIR_ENV_VAR = "PERKE_CACHE_DIR"


def get_default_cache_dir() -> Path:
    """Return the local directory used to store downloaded perke models."""
    override = os.getenv(CACHE_DIR_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "perke"


class HuggingFaceResourceManager(IResourceManager):
    """Downloads and caches the Hazm POS tagger model via Hugging Face Hub."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        repo_id: str = DEFAULT_HF_REPO_ID,
        filename: str = DEFAULT_MODEL_FILENAME,
        revision: str = DEFAULT_HF_REVISION,
    ) -> None:
        """Initialize the Hugging Face Hub resource manager.

        Args:
            cache_dir: Optional directory for local model storage. Defaults to
                `PERKE_CACHE_DIR` or `~/.cache/perke`.
            repo_id: Hugging Face model repository identifier.
            filename: Model file name inside `repo_id`.
            revision: Pinned Hugging Face commit SHA or tag revision.
        """
        self._cache_dir = (
            cache_dir if cache_dir is not None else get_default_cache_dir()
        )
        self._repo_id = repo_id
        self._filename = filename
        self._revision = revision

    @property
    def model_path(self) -> Path:
        """Return the managed local path for the POS tagger model file."""
        return self._cache_dir / self._filename

    def has_pos_tagger_model(self) -> bool:
        """Implementation of abstract method."""
        return self.model_path.is_file()

    def ensure_pos_tagger_model(self) -> Path:
        """Implementation of abstract method."""
        if self.has_pos_tagger_model():
            return self.model_path
        return self.download_resources(force=False)

    def download_resources(self, force: bool = False) -> Path:
        """Implementation of abstract method."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        if self.model_path.is_file() and not force:
            return self.model_path

        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=self._repo_id,
                    filename=self._filename,
                    revision=self._revision,
                    force_download=force,
                )
            )
        except Exception as exc:
            raise ResourceNotFoundError(
                f"Failed to download {self._filename} from {self._repo_id}: {exc}"
            ) from exc

        if downloaded.resolve() != self.model_path.resolve():
            shutil.copy2(downloaded, self.model_path)

        logger.info("Cached Persian POS tagger model at %s", self.model_path)
        return self.model_path

    def clear_resources(self) -> list[Path]:
        """Implementation of abstract method."""
        removed: list[Path] = []
        if self.model_path.is_file():
            self.model_path.unlink()
            removed.append(self.model_path)
            logger.info("Removed cached model %s", self.model_path)
        return removed
