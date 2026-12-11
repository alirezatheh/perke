"""Sphinx configuration for perke documentation."""

import re
import sys
from pathlib import Path

root = Path(__file__).parent.parent
sys.path.insert(0, str(root / "src"))


project = "perke"
copyright = "2020-Present, Alireza Hosseini"
author = "Alireza Hosseini"

version_source = (root / "src" / "perke" / "version.py").read_text(encoding="utf-8")
version_match = re.search(
    r'__version__\s*=\s*["\'](?P<version>[^"\']+)["\']',
    version_source,
)
if version_match is None:
    raise RuntimeError("Could not determine perke version from src/perke/version.py.")

__version__ = version_match.group("version")
version = ".".join(__version__.split(".")[:2])
release = __version__


extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "myst_parser",
    "sphinx_copybutton",
]

autodoc_typehints = "both"
autodoc_typehints_description_target = "documented"

napoleon_use_ivar = True
napoleon_include_init_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_rtype = False

default_role = "py:obj"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


html_theme = "furo"
html_title = "perke Documentation"
