import gzip
import inspect
import os
import struct
import uuid
import warnings

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import requests

from .brain import Brain
from .model import Model
from .nifti import Nifti
from .location import Location
from ._data_helpers import _resample_nii, _session_groups
from ._model_helpers import _z2r
from .io import load_dict_from_hdf5, load_slice_from_hdf5, list_fields, _fspath, _index_array

BASE_URL = 'https://docs.google.com/uc?export=download'
DOWNLOAD_URL = 'https://drive.usercontent.google.com/download'
DATA_DIR_ENV = 'SUPEREEG_DATA_DIR'
homedir = os.path.expanduser('~')
datadir = os.path.join(homedir, 'supereeg_data')

# (connect, read) timeouts in seconds for downloads
DOWNLOAD_TIMEOUT = (15, 120)

datadict = {
    'example_data': ['1kijSKt-QLEZ1O3J5Pk-8aByn33bPCAFl', 'bo'],
    'example_model': ['1l4s7mE0KbPMmIcIA9JQzSZHCA8LWFq1I', 'mo'],
    'example_nifti': ['17VeBTruexTERwBjq1UvU6BbBRt0jkBzi', 'nii'],
    'example_filter': ['1eHcYg1idIK8y2LMLK_tqSxB7jI_l7OsL', 'bo'],
    'std': ['1P-WcEBVYnoMQAYhvSCf1BBMIDMe9VZIM', 'nii'],
    'gray': ['1a8wptBaMIFEl4j8TFhlTQVUAbyC0sN4p', 'nii'],
    'pyFR_k10r20_20mm': ['1l4s7mE0KbPMmIcIA9JQzSZHCA8LWFq1I', 'mo'],
    'pyFR_k10r20_6mm': ['1yH47fldoeuK0AQtOhMM-P2P0Dv_zH5G6', 'mo']
}

_RETURN_TYPES = ('bo', 'mo', 'nii', 'locs')
_HDF5_TYPES = ('bo', 'mo', 'locs')


class DownloadError(ValueError):
    """Raised when an example dataset cannot be downloaded or the download is not a valid file."""


def get_data_dir():
    """
    Directory in which downloaded example data are kept

    Returns
    -------
    path : str
        The value of the ``SUPEREEG_DATA_DIR`` environment variable if it is
        set, otherwise ``~/supereeg_data``
    """
    return os.environ.get(DATA_DIR_ENV) or datadir


def _example_path(name):
    """Path of the cached file of an example dataset."""
    return os.path.join(get_data_dir(), name + '.' + datadict[name][1])


def load(fname, vox_size=None, return_type=None, sample_inds=None,
         loc_inds=None, field=None):
    """
    Load nifti file, brain, model or location object, or example data.

    This function can load in example data, as well as nifti objects (.nii, .nii.gz), brain objects (.bo),
    model objects (.mo) and location objects (.locs) by detecting the extension and calling the appropriate
    load function.  Thus, be sure to include the file extension in the fname
    parameter.

    Example data are downloaded the first time they are requested and kept in
    the directory named by the ``SUPEREEG_DATA_DIR`` environment variable
    (default: ``~/supereeg_data``).

    Parameters
    ----------
    fname : str or os.PathLike

        The name of the example data or a filepath.


        Examples include :

            example_data - example brain object (n = 64)

            example_filter - load example patient data with kurtosis thresholded channels (n = 40)

            example_model - example model object with locations from gray masked brain downsampled to 20mm (n = 210)

            example_nifti - example 4D nifti file (500 volumes) on a 6mm grid, with 62 non-zero voxels


        Nifti templates :

            gray - load gray matter masked MNI 152 brain (voxels outside the gray matter are zero)

            std - load MNI 152 standard brain


        Models :

            pyFR_k10r20_20mm, pyFR_k10r20_6mm - models used for analyses from Owen LLW, Muntianu TA,
            Heusser AC, Daly PM, Scangos KW, Manning JR (2020) A Gaussian process model of human
            electrocorticographic data. Cerebral Cortex 30(10): 5333-5345, at locations 20mm and 6mm apart
            (pyFR_k10r20_20mm is the same model as example_model)


    vox_size : int, float or 3 values

        Voxel size (mm) for resampling a nifti image (also used when a nifti
        image is loaded as a Brain object, or a Brain or Model object as a
        nifti image)

    return_type : str

        Option for loading data

            'bo' - returns supereeg.Brain

            'mo' - returns supereeg.Model

            'nii' - returns supereeg.Nifti

            'locs' - returns supereeg.Location

    sample_inds : int, list or slice
        Indices of samples you'd like to load in. Only works for Brain object.

    loc_inds : int, list or slice
        Indices of locations you'd like to load in. Only works for Brain object.
        Only the requested samples and locations are read from disk.  At
        least one of ``sample_inds`` and ``loc_inds`` must be an integer if
        both are given.

    field : str
        The particular field of the data you want to load. This will work for
        Brain, Model and Location objects.

    Returns
    -------
    data : supereeg.Nifti, supereeg.Brain, supereeg.Model or supereeg.Location
        Data to be returned (or the value of ``field``)

    """
    if return_type is not None and return_type not in _RETURN_TYPES:
        raise ValueError("return_type must be one of 'bo', 'mo', 'nii', 'locs' or None, not " + repr(return_type))
    if field is not None and (sample_inds is not None or loc_inds is not None):
        raise ValueError("Using both field and slicing currently not supported.")

    if isinstance(fname, str) and fname in datadict:
        path = _fetch_example(fname)
        ftype = datadict[fname][1]
    else:
        path = _fspath(fname)
        ftype = _file_type(path)
        if not os.path.exists(path):
            raise FileNotFoundError('File not found: ' + path)

    if fname == 'gray' and field is None:
        # the gray matter template: everything outside the gray matter is zero,
        # so that its non-zero voxels are the gray matter locations
        from ._data_helpers import _gray
        return _convert(_gray(vox_size), return_type, None)

    data = _load_file(path, ftype, sample_inds, loc_inds, field)
    if field is None:
        return _convert(data, return_type, vox_size)
    else:
        return data


def _file_type(path):
    """
    Type of a supereeg file, from its extension

    Parameters
    ----------
    path : str
        A file path

    Returns
    -------
    ftype : 'bo', 'mo', 'locs' or 'nii'
        The type of the file

    Raises
    ------
    ValueError
        If the extension is not one of .bo, .mo, .locs, .nii and .nii.gz
    """
    lower = path.lower()
    for ext, ftype in (('.bo', 'bo'), ('.mo', 'mo'), ('.locs', 'locs'), ('.nii', 'nii'), ('.nii.gz', 'nii')):
        if lower.endswith(ext):
            return ftype
    raise ValueError("Filetype not recognized. Must be .bo, .mo, .locs, .nii or .nii.gz: " + path)


def _convert(data, return_type, vox_size):
    """ Converts between bo, mo, nifti and locations """
    if return_type is None:
        if vox_size is None:
            return data
        if isinstance(data, Nifti):
            return _resample_nii(data, target_res=vox_size)
        warnings.warn('Data is not a Nifti file, therefore vox_size was not computed '
                      ' Please specify nii as return_type if you would like a Nifti returned.')
        return data
    elif return_type == 'nii':
        if not isinstance(data, Nifti):
            if isinstance(data, Location):
                raise ValueError('Locations hold no data and cannot be converted to a Nifti image')
            if vox_size is not None:
                return Nifti(data, vox_size=vox_size)
            return Nifti(data)
        if vox_size is not None:
            return _resample_nii(data, target_res=vox_size)
        return data
    elif return_type == 'bo':
        if not isinstance(data, Brain):
            if isinstance(data, Nifti) and vox_size is not None:
                data = _resample_nii(data, target_res=vox_size)
            data = Brain(data)
        return data
    elif return_type == 'mo':
        if not isinstance(data, Model):
            data = Model(data)
        return data
    else:
        if not isinstance(data, Location):
            data = Location(data)
        return data


# ---------------------------------------------------------------------------
# example data: cache and download
# ---------------------------------------------------------------------------

def _is_nifti(path):
    """True if the file starts with a complete NIfTI-1 or NIfTI-2 header and is not truncated."""
    try:
        with open(path, 'rb') as f:
            compressed = f.read(2) == b'\x1f\x8b'
        opener = gzip.open if compressed else open
        with opener(path, 'rb') as f:
            head = f.read(352)
    except (OSError, EOFError):
        return False
    if len(head) < 348:
        return False
    sizeof_hdr = {struct.unpack('<i', head[:4])[0], struct.unpack('>i', head[:4])[0]}
    nifti1 = 348 in sizeof_hdr and head[344:348] in (b'n+1\x00', b'ni1\x00')
    nifti2 = 540 in sizeof_hdr and head[4:8] in (b'n+2\x00', b'ni2\x00')
    if not (nifti1 or nifti2):
        return False
    try:
        with opener(path, 'rb') as f:
            header = (nib.Nifti2Header if nifti2 else nib.Nifti1Header).from_fileobj(f)
        if not compressed and head[344:348] != b'ni1\x00' and head[4:8] != b'ni2\x00':
            # single-file image: the data follow the header in the same file
            needed = float(header['vox_offset']) + float(np.prod(header.get_data_shape())) * \
                header.get_data_dtype().itemsize
            return os.path.getsize(path) >= needed
    except (OSError, EOFError, ValueError, nib.spatialimages.HeaderDataError):
        return False
    return True


def _is_hdf5(path):
    """True if the file can be opened as an HDF5 file."""
    try:
        if not h5py.is_hdf5(path):
            return False
        with h5py.File(path, 'r') as f:
            len(f.keys())
    except OSError:
        return False
    return True


def _valid_file(path, ftype):
    """
    Check that a file is a readable file of the expected kind

    Parameters
    ----------
    path : str
        Path of the file

    ftype : 'bo', 'mo', 'locs' or 'nii'
        Expected type

    Returns
    -------
    valid : bool
        False for missing, truncated or corrupt files and for anything that
        is not HDF5 (bo, mo, locs) or NIfTI (nii), such as an HTML page
    """
    if not os.path.isfile(path):
        return False
    return _is_nifti(path) if ftype == 'nii' else _is_hdf5(path)


def _fetch_example(name):
    """
    Return the path of an example dataset, downloading it if necessary

    The file is downloaded only if it is missing from the data directory or
    cannot be read.

    Parameters
    ----------
    name : str
        A key of ``datadict``

    Returns
    -------
    path : str
        Path of the cached file
    """
    path = _example_path(name)
    if not _valid_file(path, datadict[name][1]):
        _download(name, path)
    return path


def _load_stream(fileid, timeout=DOWNLOAD_TIMEOUT):
    """
    Open a streaming download of a file from Google Drive

    Parameters
    ----------
    fileid : str
        Google Drive file id

    timeout : float or (float, float)
        Connection and read timeouts in seconds

    Returns
    -------
    response : requests.Response
        A streaming response (the caller must close it)
    """
    session = requests.Session()
    response = session.get(BASE_URL, params={'id': fileid}, stream=True, timeout=timeout)

    token = None
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            token = value
    if token:
        response.close()
        response = session.get(BASE_URL, params={'id': fileid, 'confirm': token}, stream=True, timeout=timeout)
    elif 'text/html' in response.headers.get('Content-Type', ''):
        # large files: Google answers with a "can't scan for viruses" page; confirm the download
        response.close()
        response = session.get(DOWNLOAD_URL, params={'id': fileid, 'confirm': 't', 'export': 'download'},
                               stream=True, timeout=timeout)
    return response


def _download(name, path, timeout=DOWNLOAD_TIMEOUT):
    """
    Download an example dataset into the data directory

    The download is streamed to a temporary file, checked, and only then
    moved into place.

    Parameters
    ----------
    name : str
        A key of ``datadict``

    path : str
        Where to put the file

    timeout : float or (float, float)
        Connection and read timeouts in seconds

    Raises
    ------
    DownloadError
        If the download fails or the downloaded file is not a valid HDF5 or
        NIfTI file (``DownloadError`` is a ``ValueError``)
    """
    fileid, ftype = datadict[name]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = os.path.join(os.path.dirname(path), '.{}.{}.{}.part'.format(os.path.basename(path), os.getpid(),
                                                                    uuid.uuid4().hex[:8]))
    try:
        try:
            response = _load_stream(fileid, timeout=timeout)
            try:
                response.raise_for_status()
                with open(tmp, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            finally:
                response.close()
        except requests.RequestException as e:
            raise DownloadError("Download failed for '{}': {}".format(name, e)) from e
        if not _valid_file(tmp, ftype):
            with open(tmp, 'rb') as f:
                start = f.read(200).lstrip().lower()
            what = 'an HTML page' if start.startswith((b'<!doctype', b'<html')) else 'not a valid file'
            raise DownloadError("Download failed for '{}': the server returned {} instead of a {} file. Try again "
                                "later, or put the file at {}".format(name, what, 'NIfTI' if ftype == 'nii' else
                                                                      'HDF5', path))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ---------------------------------------------------------------------------
# reading files
# ---------------------------------------------------------------------------

def _load_file(path, ftype, sample_inds=None, loc_inds=None, field=None):
    """
    Load a file of a known type (shared by example data and user files)

    Parameters
    ----------
    path : str
        Path of the file

    ftype : 'bo', 'mo', 'locs' or 'nii'
        Type of the file

    sample_inds, loc_inds : index or None
        Samples and locations of a Brain object to load

    field : str or None
        Single field to load

    Returns
    -------
    data : object
        A Brain, Model, Nifti or Location object, or the value of ``field``
    """
    if field is not None:
        if ftype not in _HDF5_TYPES:
            raise ValueError("Can only load field from Brain, Model or Location object.")
        return _load_field(path, field)
    if (sample_inds is not None or loc_inds is not None) and ftype != 'bo':
        raise ValueError('sample_inds and loc_inds can only be used with Brain objects (.bo files)')

    if ftype == 'bo':
        if sample_inds is not None or loc_inds is not None:
            return Brain(**_load_slice(path, sample_inds, loc_inds))
        return Brain._from_dict(load_dict_from_hdf5(path))
    elif ftype == 'mo':
        return _load_model(path)
    elif ftype == 'nii':
        return Nifti(path)
    else:
        return Location._from_dict(load_dict_from_hdf5(path))


def _load_from_path(fpath, sample_inds=None, loc_inds=None, field=None):
    """ Load a file from a local path """
    fpath = _fspath(fpath)
    return _load_file(fpath, _file_type(fpath), sample_inds, loc_inds, field)


def _load_from_cache(fname, ftype, sample_inds=None, loc_inds=None, field=None):
    """ Load a file from local data cache """
    return _load_file(os.path.join(get_data_dir(), fname + '.' + ftype), ftype, sample_inds, loc_inds, field)


def _load_model(path):
    """
    Load a Model object from a .mo file

    Models saved by supereeg < 0.2.0 hold sums of Fisher z-transformed
    correlations (a real-valued numerator) and their weights; they are
    converted to correlations.  Newer files hold the numerator in log-complex
    form and are passed to the Model constructor as they are.

    Parameters
    ----------
    path : str
        Path of the file

    Returns
    -------
    mo : supereeg.Model
        The Model object
    """
    fields = load_dict_from_hdf5(path)
    accepted = inspect.signature(Model.__init__).parameters
    numerator = fields.get('numerator')
    if numerator is not None and not np.iscomplexobj(numerator):
        with np.errstate(divide='ignore', invalid='ignore'):
            corrs = _z2r(np.divide(np.asarray(numerator, dtype=float), np.asarray(fields['denominator'], dtype=float)))
        kwargs = dict(data=corrs, locs=fields['locs'], n_subs=fields.get('n_subs'))
        for key in ('date_created', 'meta'):
            if fields.get(key) is not None and key in accepted:
                kwargs[key] = fields[key]
        return Model(**kwargs)
    return Model(**{k: v for k, v in fields.items() if k in accepted and k != 'self'})


def _load_field(fname, field):
    """ Loads a particular field of a file (locations always as a DataFrame with columns x, y, z) """
    value = load_dict_from_hdf5(fname, group='/' + field)
    if field == 'locs' and not isinstance(value, pd.DataFrame):
        value = pd.DataFrame(np.asarray(value, dtype=float).reshape(-1, 3), columns=['x', 'y', 'z'])
    return value


def _load_slice(fname, sample_inds=None, loc_inds=None):
    """
    Load a slice of a brain object

    Only the requested samples and locations of the data are read from disk.
    Indices refer to the samples and electrodes stored in the file.

    Parameters
    ----------
    fname : str
        Path to brain object

    sample_inds : int, list or slice
        Indices of samples you'd like to load in

    loc_inds : int, list or slice
        Indices of locations you'd like to load in

    Returns
    -------
    data : dict
        Dictionary of contents to pass to brain object

    """
    if sample_inds is not None and loc_inds is not None:
        if np.ndim(sample_inds) != 0 or isinstance(sample_inds, slice):
            if np.ndim(loc_inds) != 0 or isinstance(loc_inds, slice):
                raise IndexError("Slicing with 2 lists is currently not supported.")

    available = list_fields(fname)

    def get(name, default=None):
        return load_dict_from_hdf5(fname, group=name) if name in available else default

    data = np.atleast_2d(load_slice_from_hdf5(fname, 'data', (sample_inds, loc_inds)))
    locs = np.asarray(get('locs'), dtype=float).reshape(-1, 3)
    sessions = get('sessions')
    n_samples_file = None if sessions is None else len(sessions)
    n_locs_file = locs.shape[0]
    loc_pos = _index_array(loc_inds, n_locs_file)

    fields = dict(data=data, locs=locs[loc_pos], meta=get('meta'), date_created=get('date_created'))

    sample_rate = get('sample_rate')
    if sessions is not None:
        sessions = np.asarray(sessions)
        sample_pos = _index_array(sample_inds, n_samples_file)
        fields['sessions'] = sessions[sample_pos]
        if sample_rate is not None:
            rates = np.asarray(sample_rate, dtype=float).ravel().tolist()
            groups = [s for s, rows in _session_groups(sessions)]
            if len(rates) == 1:
                rates = rates * len(groups)
            if len(rates) == len(groups):
                rate_of = dict(zip(groups, rates))
                sample_rate = [rate_of[s] for s, rows in _session_groups(fields['sessions'])]
        events = get('events')
        if events is not None:
            fields['events'] = np.asarray(events)[sample_pos]
    fields['sample_rate'] = sample_rate

    kurtosis = get('kurtosis')
    if kurtosis is not None and np.size(kurtosis) == n_locs_file:
        fields['kurtosis'] = np.asarray(kurtosis, dtype=float).ravel()[loc_pos]
    label = get('label')
    if label is not None and len(label) == n_locs_file:
        fields['label'] = [label[i] for i in loc_pos]
    for name in ('kurtosis_threshold', 'minimum_voxel_size', 'maximum_voxel_size', 'affine', 'nifti_shape'):
        if name in available:
            fields[name] = get(name)
    if 'filter' in available:
        fields['filter'] = get('filter')
    return fields
