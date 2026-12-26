"""Configuration of Sphinx."""

import homotopylib

project = "homotopylib"
author = "Hugo Vale"
copyright = f"2026, {author}"  # noqa: A001
version = release = homotopylib.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "numpydoc",
]
# The design and the notes for SciPy are for developers, and are written in Markdown
source_suffix = {".rst": "restructuredtext"}
exclude_patterns = ["_build"]
html_static_path = ["_static"]

default_role = "py:obj"
autodoc_typehints = "none"
autodoc_preserve_defaults = True
numpydoc_show_class_members = False
extlinks = {"doi": ("https://doi.org/%s", "doi:%s")}
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

html_theme = "pydata_sphinx_theme"
html_title = "homotopylib"
html_baseurl = "https://hugomvale.github.io/homotopylib/"
html_theme_options = {
    "github_url": "https://github.com/HugoMVale/homotopylib",
    "show_toc_level": 2,
}
html_sidebars = {"**": ["sidebar-nav-bs"]}
