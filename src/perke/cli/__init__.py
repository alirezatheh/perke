"""Backwards-compatible facade re-exporting the Typer CLI app."""

from perke.presentation.cli import app, main

__all__ = ["app", "main"]
