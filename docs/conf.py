"""Sphinx configuration for the supereeg documentation."""
import os
import sys
from importlib.metadata import version as _version

import matplotlib

matplotlib.use('Agg')
sys.path.insert(0, os.path.abspath('..'))

project = 'supereeg'
author = 'Contextual Dynamics Laboratory'
copyright = '2017-2026, Contextual Dynamics Laboratory'
release = _version('supereeg')
version = '.'.join(release.split('.')[:2])

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'numpydoc',
    'sphinx_gallery.gen_gallery',
    'nbsphinx',
]

autosummary_generate = True
autodoc_default_options = {'members': True, 'inherited-members': False}
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
    'nibabel': ('https://nipy.org/nibabel/', None),
}

master_doc = 'index'
exclude_patterns = ['_build', '**.ipynb_checkpoints', 'Thumbs.db', '.DS_Store']
pygments_style = 'sphinx'

html_theme = 'furo'
html_static_path = ['_static']
html_title = f'supereeg {release}'

# Tutorials are executed on every build so that they cannot go stale.
nbsphinx_execute = 'always'
nbsphinx_allow_errors = False
nbsphinx_timeout = 600

sphinx_gallery_conf = {
    'examples_dirs': '../examples',
    'gallery_dirs': 'auto_examples',
    'filename_pattern': r'/plot_',
    'within_subsection_order': 'FileNameSortKey',
    'abort_on_example_error': True,
    'matplotlib_animations': True,
}
