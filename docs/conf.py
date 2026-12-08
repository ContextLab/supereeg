"""Sphinx configuration for the supereeg documentation."""
import os
import sys
from importlib.metadata import version as _version

import matplotlib

matplotlib.use('Agg')
sys.path.insert(0, os.path.abspath('..'))
sys.path.insert(0, os.path.abspath('.'))  # gallery_order.py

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
autodoc_default_options = {'members': True, 'inherited-members': True}
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
    'nibabel': ('https://nipy.org/nibabel/', None),
}

master_doc = 'index'
templates_path = ['_templates']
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
    'within_subsection_order': 'gallery_order.ExampleOrder',
    'abort_on_example_error': True,
    'matplotlib_animations': True,
}


def _defined_in_supereeg(obj):
    """Whether a class member is defined by supereeg (and not by a base class from another package)."""
    if isinstance(obj, property):
        obj = obj.fget
    obj = getattr(obj, '__func__', obj)
    module = getattr(obj, '__module__', None)
    if module is None:  # methods of built-in classes
        module = getattr(getattr(obj, '__objclass__', None), '__module__', None)
    return module is None or module.split('.')[0] == 'supereeg'


def _skip_foreign_members(app, what, name, obj, skip, options):
    # supereeg.Nifti and supereeg.Nifti2 extend nibabel images, and the exceptions extend
    # built-in ones: document supereeg's own methods, not the ones the base classes define.
    if what == 'class' and not _defined_in_supereeg(obj):
        return True
    return None


def setup(app):
    app.connect('autodoc-skip-member', _skip_foreign_members)
