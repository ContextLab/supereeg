"""
Placeholder for the removed CUDA blur kernel.

Blurring now runs as matrix products on a numpy or torch backend (see
``supereeg._backend`` and ``supereeg._model_helpers._blur_corrmat``).  This
module only keeps ``from .kernel import blur`` in ``supereeg/__init__.py``
importable; delete it together with that import.
"""

blur = None
