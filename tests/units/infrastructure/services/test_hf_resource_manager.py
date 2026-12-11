"""Unit tests for `HuggingFaceResourceManager`."""

from pathlib import Path
from unittest.mock import patch

import pytest

from perke.domain.exceptions import ResourceNotFoundError
from perke.infrastructure.services.hf_resource_manager import (
    CACHE_DIR_ENV_VAR,
    DEFAULT_MODEL_FILENAME,
    HuggingFaceResourceManager,
    get_default_cache_dir,
)


def test_default_cache_dir_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify default cache dir resolution and `PERKE_CACHE_DIR` override."""
    monkeypatch.delenv(CACHE_DIR_ENV_VAR, raising=False)
    assert get_default_cache_dir() == Path.home() / ".cache" / "perke"

    monkeypatch.setenv(CACHE_DIR_ENV_VAR, str(tmp_path / "custom_cache"))
    assert get_default_cache_dir() == tmp_path / "custom_cache"

    manager = HuggingFaceResourceManager()
    assert manager.model_path == tmp_path / "custom_cache" / DEFAULT_MODEL_FILENAME


def test_hf_resource_manager_download_reuse_force_and_clear(tmp_path: Path) -> None:
    """Verify cache reuse, forced redownload, ensure helper, and cleanup."""
    manager = HuggingFaceResourceManager(cache_dir=tmp_path)
    assert manager.has_pos_tagger_model() is False

    downloaded_file = tmp_path / "downloaded.model"
    downloaded_file.write_bytes(b"tagger-bytes")

    with patch(
        "perke.infrastructure.services.hf_resource_manager.hf_hub_download",
        return_value=str(downloaded_file),
    ) as mock_download:
        first_path = manager.ensure_pos_tagger_model()
        assert first_path == tmp_path / DEFAULT_MODEL_FILENAME
        assert first_path.read_bytes() == b"tagger-bytes"
        assert manager.has_pos_tagger_model() is True
        assert mock_download.call_count == 1

        # Cached file is reused without hitting HF Hub again.
        assert manager.ensure_pos_tagger_model() == first_path
        assert manager.download_resources(force=False) == first_path
        assert mock_download.call_count == 1

        # Forced download invokes HF Hub even when cached.
        manager.download_resources(force=True)
        assert mock_download.call_count == 2

    # Skip copying when hf_hub_download returns the exact target path.
    with patch(
        "perke.infrastructure.services.hf_resource_manager.hf_hub_download",
        return_value=str(first_path),
    ):
        assert manager.download_resources(force=True) == first_path

    # Clear removes cached file, then returns empty list when already empty.
    removed = manager.clear_resources()
    assert removed == [first_path]
    assert not first_path.exists()
    assert manager.clear_resources() == []


def test_hf_resource_manager_wraps_download_errors(tmp_path: Path) -> None:
    """Verify HF download failures raise `ResourceNotFoundError`."""
    manager = HuggingFaceResourceManager(cache_dir=tmp_path)
    with (
        patch(
            "perke.infrastructure.services.hf_resource_manager.hf_hub_download",
            side_effect=RuntimeError("offline"),
        ),
        pytest.raises(ResourceNotFoundError),
    ):
        manager.download_resources()
