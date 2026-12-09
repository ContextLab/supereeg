"""Sphinx configuration for the supereeg documentation."""
import os
import sys
import warnings
from importlib.metadata import version as _version

import matplotlib

matplotlib.use('Agg')

# The examples call the plot methods with their default show=True.  On the headless 'agg' backend that
# builds the documentation, nilearn then warns that no window can be opened: keep that out of the pages.
warnings.filterwarnings('ignore', message="You are using the 'agg' matplotlib backend")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath('..'))
sys.path.insert(0, os.path.abspath('.'))  # gallery_order.py, make_example_notebooks.py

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
# sphinx-gallery writes a notebook next to each example page: nbsphinx must not treat those as documents
exclude_patterns = ['_build', '**.ipynb_checkpoints', 'Thumbs.db', '.DS_Store', 'auto_examples/*.ipynb']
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
    # show printed output and HTML representations, not the repr of the last expression (a figure)
    'capture_repr': ('_repr_html_',),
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
    if what == 'class' and (name == 'ImageSlicer' or not _defined_in_supereeg(obj)):
        return True
    return None


def _colab_badge(app, docname, source):
    # Each example's notebook is committed (examples/notebooks, written by
    # docs/make_example_notebooks.py) so that Colab can open it: put a badge under the page title.
    prefix = sphinx_gallery_conf['gallery_dirs'] + '/'
    name = docname[len(prefix):]
    if not docname.startswith(prefix) or not os.path.exists(os.path.join(_HERE, '..', 'examples', 'notebooks', f'{name}.ipynb')):
        return
    from make_example_notebooks import colab_url

    badge = (f'.. image:: https://colab.research.google.com/assets/colab-badge.svg\n'
             f'   :target: {colab_url(name)}\n   :alt: Open In Colab\n\n')
    # the title is the first line of '=' after the sphinx-gallery label, then the title, then another
    lines = source[0].split('\n')
    label = lines.index(f'.. _sphx_glr_{prefix.replace("/", "_")}{name}.py:')
    over = next(i for i in range(label + 1, len(lines)) if set(lines[i].strip()) == {'='})
    lines.insert(over + 3, '\n' + badge)
    source[0] = '\n'.join(lines)


def setup(app):
    app.connect('autodoc-skip-member', _skip_foreign_members)
    app.connect('source-read', _colab_badge)
