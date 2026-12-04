"""Sphinx configuration file."""

import os
from pathlib import Path

import jaxedith

# The executed pages import docs/example_system.py in their kernels.
_docs = str(Path(__file__).parent.resolve())
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [_docs, os.environ.get("PYTHONPATH")])
)

project = "jaxedith"
copyright = "2026, Corey Spohn"
author = "Corey Spohn"
version = jaxedith.__version__
release = jaxedith.__version__

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",
    "autoapi.extension",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinxcontrib.mermaid",
    "IPython.sphinxext.ipython_console_highlighting",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "skyscapes": ("https://skyscapes.readthedocs.io/en/latest/", None),
    "optixstuff": ("https://optixstuff.readthedocs.io/en/latest/", None),
    "coronagraphoto": ("https://coronagraphoto.readthedocs.io/en/latest/", None),
    "coronalyze": ("https://coronalyze.readthedocs.io/en/latest/", None),
    "yippy": ("https://yippy.readthedocs.io/en/latest/", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", ".build", "Thumbs.db", ".DS_Store"]

language = "en"

autoapi_dirs = ["../src"]
autodoc_typehints = "description"
# AutoAPI already indexes fields; Napoleon should render their descriptions only.
napoleon_use_ivar = True

myst_enable_extensions = ["amsmath", "dollarmath"]
myst_fence_as_directive = ["mermaid"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
master_doc = "index"
# html_logo = "_static/logo.png"
# html_favicon = "_static/favicon.ico"
html_title = "jaxedith"
html_sidebars = {"posts/*": ["sbt-sidebar-nav.html"]}

html_theme_options = {
    "repository_url": "https://www.github.com/CoreySpohn/jaxedith",
    "repository_branch": "main",
    "use_repository_button": True,
    "show_toc_level": 2,
}
html_context = {
    "default_mode": "dark",
}
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
}
nb_execution_mode = "off"
nb_execution_timeout = 300
