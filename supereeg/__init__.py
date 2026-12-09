"""supereeg: infer whole-brain activity from sparse intracranial recordings."""
from importlib.metadata import PackageNotFoundError, version as _version

from .brain import Brain
from .model import Model, UnstableModelError
from .nifti import Nifti, Nifti2
from .location import Location
from .predictor import Predictor
from .load import load, get_data_dir, DownloadError
from .save import save
from .simulate import (simulate_locations, simulate_model_bos, simulate_model_data,
                       simulate_bo, create_cov)
from .helpers import tal2mni, average_corrmats
from ._lazy import set_autoinstall, require

try:
    __version__ = _version('supereeg')
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = 'unknown'

__all__ = [
    'Brain', 'Model', 'Nifti', 'Nifti2', 'Location', 'Predictor',
    'UnstableModelError', 'DownloadError',
    'load', 'save', 'get_data_dir',
    'simulate_locations', 'simulate_model_bos', 'simulate_model_data', 'simulate_bo', 'create_cov',
    'tal2mni', 'average_corrmats',
    'set_autoinstall', 'require',
    '__version__',
]
