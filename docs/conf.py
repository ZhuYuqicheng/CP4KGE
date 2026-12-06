"""Sphinx configuration of the CP4KGE documentation.

Build the site with (-W: a warning, such as a broken link, fails the build):

    sphinx-build -W docs docs/_build/html
"""

import sys
from pathlib import Path

root = Path(__file__).parent.parent
sys.path.insert(0, str(root))  # the API reference reads the docstrings of cp4kge

import cp4kge  # noqa: E402

project = "CP4KGE"
author = "Yuqicheng Zhu"
copyright = "Yuqicheng Zhu"
release = cp4kge.__version__

extensions = ["myst_parser", "sphinx.ext.autodoc"]
exclude_patterns = ["_build"]

# pages are Markdown (MyST); $...$ is mathematics, "term" + ": definition" a definition list
myst_enable_extensions = ["dollarmath", "deflist"]
myst_heading_anchors = 3

# the API reference: docstrings as they are written, `name` is code
default_role = "code"
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# a grouping is shown by its name, not as the type it stands for
autodoc_type_aliases = {"Grouping": "cp4kge.Grouping"}

# a link to something that does not exist is a warning; PyTorch and the standard library
# are not linked
nitpicky = True
nitpick_ignore_regex = [("py:class", r"(torch|collections\.abc|os|pathlib)\..*|Tensor")]

html_theme = "furo"
html_title = "CP4KGE"
