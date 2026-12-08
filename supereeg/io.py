"""
HDF5 input and output for supereeg objects.

Brain (``.bo``), Model (``.mo``) and Location (``.locs``) objects are stored as
HDF5 files holding one dictionary.  Three layouts are read:

* the current layout (root attribute ``supereeg_format = 2``), in which every
  value carries a ``_type`` attribute so that Python and numpy types, pandas
  objects, nested containers and string data come back exactly as saved;
* the layout written by supereeg's first h5py-based writer (December 2025);
* legacy files written with deepdish (for example the bundled example data),
  including the values deepdish kept as attributes of the root group.

Files are written to a temporary file in the destination directory and moved
into place only when complete, so a failed save never damages an existing file.
"""
import base64
import json
import os
import uuid

import h5py
import hdf5plugin
import numpy as np
import pandas as pd

FORMAT_VERSION = 2

# attributes that PyTables/deepdish attach to every node; never user data
_LEGACY_ATTRS = ('CLASS', 'TITLE', 'VERSION', 'PYTABLES_FORMAT_VERSION',
                 'DEEPDISH_IO_VERSION', 'FLAVOR')
_KEYS_NODE = '__keys__'
_ITEM_NODE = '__item_{}__'


class _NotJSON(TypeError):
    """Raised when a value has no JSON representation."""


def _fspath(fname):
    """
    Return a path given as ``str`` or ``os.PathLike`` as a ``str``

    Parameters
    ----------
    fname : str or os.PathLike
        A file path

    Returns
    ----------
    path : str
        The same path as a string
    """
    if isinstance(fname, bytes):
        raise TypeError('File paths must be str or os.PathLike, not bytes')
    try:
        return os.fspath(fname)
    except TypeError:
        raise TypeError('File paths must be str or os.PathLike, not ' + type(fname).__name__) from None


def _with_extension(fname, ext):
    """
    Append a file extension unless the path already ends with it (in any case)

    Parameters
    ----------
    fname : str or os.PathLike
        A file path

    ext : str
        Extension including the leading dot, for example ``'.bo'``

    Returns
    ----------
    path : str
        The path with the extension
    """
    fname = _fspath(fname)
    if not fname.lower().endswith(ext.lower()):
        fname += ext
    return fname


def _compression_kwargs(compression):
    """
    Translate a compression name into h5py ``create_dataset`` keyword arguments

    Parameters
    ----------
    compression : str or None
        ``'blosc'``, ``'gzip'`` (or its alias ``'zlib'``), ``'lzf'`` or None

    Returns
    ----------
    kwargs : dict
        Keyword arguments for ``h5py.Group.create_dataset``
    """
    if compression is None or compression is False:
        return {}
    if not isinstance(compression, str):
        raise ValueError('compression must be a string or None, not ' + repr(compression))
    name = compression.lower()
    if name == 'blosc':
        return dict(hdf5plugin.Blosc(cname='lz4', clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
    if name in ('gzip', 'zlib'):
        return {'compression': 'gzip'}
    if name == 'lzf':
        return {'compression': 'lzf'}
    raise ValueError("Unknown compression '{}': use 'blosc', 'gzip', 'lzf' or None".format(compression))


def save_dict_to_hdf5(fname, data, compression='gzip'):
    """
    Save a dictionary to an HDF5 file.

    The file is written under a temporary name in the destination directory
    and renamed when complete, so an existing file is replaced only by a
    complete new one.

    Parameters
    ----------
    fname : str or os.PathLike
        Path of the file to write

    data : dict
        Dictionary to save.  Values may be numpy arrays (numeric, boolean,
        complex, string or datetime), numpy scalars, pandas DataFrames and
        Series, Python scalars (bool, int, float, complex, str, bytes), None,
        and arbitrarily nested lists, tuples and dictionaries of these.

    compression : str or None
        ``'blosc'`` (LZ4 with byte shuffling, through hdf5plugin), ``'gzip'``,
        ``'lzf'`` or None for no compression (default: ``'gzip'``)
    """
    fname = _fspath(fname)
    if not isinstance(data, dict):
        raise TypeError('data must be a dictionary, not ' + type(data).__name__)
    ckw = _compression_kwargs(compression)

    tmp = '{}.{}.{}.tmp'.format(fname, os.getpid(), uuid.uuid4().hex[:8])
    try:
        with h5py.File(tmp, 'w') as f:
            f.attrs['supereeg_format'] = FORMAT_VERSION
            _save_dict_items(f, data, ckw)
        os.replace(tmp, fname)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_dict_from_hdf5(fname, group=None):
    """
    Load a dictionary, or one of its fields, from an HDF5 file.

    Reads files written by :func:`save_dict_to_hdf5` as well as legacy
    deepdish files.

    Parameters
    ----------
    fname : str or os.PathLike
        Path of the file to read

    group : str or None
        Name of a single field to load (a leading ``/`` is ignored).  If None
        (default) the whole dictionary is loaded.

    Returns
    ----------
    data : dict or object
        The dictionary, or the value of the requested field

    Raises
    ----------
    KeyError
        If ``group`` is not a field of the file
    """
    with h5py.File(_fspath(fname), 'r') as f:
        if group is None:
            return _load_root(f)
        name = group.strip('/')
        if name and name in f:
            return _load_item(f[name])
        if name in _root_attrs(f):
            return _load_attr(f.attrs[name])
        raise KeyError("Field '{}' not found in {} (available fields: {})".format(
            name, fname, ', '.join(sorted(set(f.keys()) | set(_root_attrs(f))))))


def list_fields(fname):
    """
    List the fields stored in a supereeg HDF5 file

    Parameters
    ----------
    fname : str or os.PathLike
        Path of the file to read

    Returns
    ----------
    fields : list of str
        Sorted field names
    """
    with h5py.File(_fspath(fname), 'r') as f:
        return sorted(set(f.keys()) | set(_root_attrs(f)))


def load_slice_from_hdf5(fname, group, slices):
    """
    Load part of an array from an HDF5 file, reading only what is requested.

    Parameters
    ----------
    fname : str or os.PathLike
        Path of the file to read

    group : str
        Name of the field holding the array

    slices : tuple
        One index per leading axis.  Each index may be None (everything), an
        integer, a slice, a range, or a sequence or array of integers or
        booleans.  Integer indices keep their axis (with length one).

    Returns
    ----------
    data : numpy.ndarray
        The selected part of the array, with the same number of dimensions as
        the stored array
    """
    if not isinstance(slices, tuple):
        slices = (slices,)
    with h5py.File(_fspath(fname), 'r') as f:
        node = f[group.strip('/')]
        if isinstance(node, h5py.Group):
            # arrays stored inside a group (DataFrames, complex arrays)
            for child in ('values', 'block0_values'):
                if child in node and isinstance(node[child], h5py.Dataset):
                    node = node[child]
                    break
            else:
                full = _load_item(node)
                full = full.values if isinstance(full, (pd.DataFrame, pd.Series)) else np.asarray(full)
                for axis, ind in enumerate(slices):
                    full = np.take(full, _index_array(ind, full.shape[axis]), axis=axis)
                return full
        if len(slices) > node.ndim:
            raise IndexError('Too many indices for a {}-dimensional array'.format(node.ndim))

        selection, post = [], []
        fancy_used = False
        for axis, ind in enumerate(slices):
            idx = _index_array(ind, node.shape[axis])
            sel, after = _plan_selection(idx, allow_fancy=not fancy_used)
            fancy_used = fancy_used or not isinstance(sel, slice)
            selection.append(sel)
            post.append(after)
        if any(isinstance(s, slice) and s.stop == s.start for s in selection) or \
                any(not isinstance(s, slice) and len(s) == 0 for s in selection):
            shape = [len(_index_array(ind, node.shape[a])) for a, ind in enumerate(slices)]
            return np.empty(tuple(shape) + node.shape[len(slices):], dtype=node.dtype)
        block = node[tuple(selection)]
        for axis, after in enumerate(post):
            if after is not None:
                block = np.take(block, after, axis=axis)
        return block


def _index_array(ind, n):
    """
    Convert any supported index into an array of non-negative positions

    Parameters
    ----------
    ind : None, int, slice, range, or sequence/array of int or bool
        The index

    n : int
        Length of the indexed axis

    Returns
    ----------
    positions : numpy.ndarray
        1D integer array of positions along the axis
    """
    if ind is None:
        return np.arange(n)
    if isinstance(ind, slice):
        return np.arange(n)[ind]
    arr = np.asarray(ind)
    if arr.dtype == bool:
        if arr.ndim != 1 or arr.shape[0] != n:
            raise IndexError('Boolean index has length {} but the axis has length {}'.format(arr.size, n))
        return np.flatnonzero(arr)
    if arr.size and arr.dtype.kind not in 'iu':
        raise IndexError('Indices must be integers, slices or boolean masks')
    arr = np.atleast_1d(arr).astype(np.int64).ravel()
    if arr.size and (arr.min() < -n or arr.max() >= n):
        raise IndexError('Index out of range for an axis of length {}'.format(n))
    return np.where(arr < 0, arr + n, arr)


def _plan_selection(idx, allow_fancy=True):
    """
    Split an array of positions into an h5py selection and a numpy re-indexing

    h5py reads slices and increasing index lists without duplicates, and at
    most one index list per read.  The returned selection covers the requested
    positions; indexing what it reads with ``after`` gives them in order.

    Parameters
    ----------
    idx : numpy.ndarray
        1D array of non-negative positions

    allow_fancy : bool
        If False a bounding slice is read instead of an index list

    Returns
    ----------
    selection : slice or numpy.ndarray
        Selection to hand to h5py

    after : numpy.ndarray or None
        Positions to take from the data that was read (None: all of it)
    """
    if len(idx) == 0:
        return slice(0, 0), None
    if len(idx) == 1:
        return slice(int(idx[0]), int(idx[0]) + 1), None
    steps = np.diff(idx)
    if np.all(steps == steps[0]) and steps[0] > 0:
        return slice(int(idx[0]), int(idx[-1]) + 1, int(steps[0])), None
    unique, inverse = np.unique(idx, return_inverse=True)
    span = int(unique[-1] - unique[0]) + 1
    if not allow_fancy or len(unique) > span // 2:
        return slice(int(unique[0]), int(unique[-1]) + 1), idx - unique[0]
    return unique, inverse


# ---------------------------------------------------------------------------
# JSON encoding of containers that HDF5 cannot hold natively
# ---------------------------------------------------------------------------

def _encode_json(obj):
    """
    Turn nested Python containers into a JSON-compatible structure

    Tuples, dictionaries with non-string keys, numpy scalars, complex numbers
    and bytes are wrapped in tagged dictionaries so that
    :func:`_decode_json` restores them exactly.

    Parameters
    ----------
    obj : object
        Value to encode

    Returns
    ----------
    encoded : object
        A structure of dict, list, str, int, float, bool and None

    Raises
    ----------
    _NotJSON
        If the value contains something other than scalars and containers
    """
    if obj is None or isinstance(obj, (bool, str)):
        return str(obj) if isinstance(obj, np.str_) else obj
    if isinstance(obj, np.generic):
        if isinstance(obj, np.bool_):
            return {'__np__': obj.dtype.str, 'v': bool(obj)}
        if isinstance(obj, (np.integer, np.floating)):
            return {'__np__': obj.dtype.str, 'v': obj.item()}
        if isinstance(obj, np.complexfloating):
            return {'__np__': obj.dtype.str, 'v': [float(obj.real), float(obj.imag)]}
        raise _NotJSON(type(obj).__name__)
    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, complex):
        return {'__complex__': [obj.real, obj.imag]}
    if isinstance(obj, bytes):
        return {'__bytes__': base64.b64encode(obj).decode('ascii')}
    if isinstance(obj, list):
        return [_encode_json(x) for x in obj]
    if isinstance(obj, tuple):
        return {'__tuple__': [_encode_json(x) for x in obj]}
    if isinstance(obj, dict):
        if all(type(k) is str and not k.startswith('__') for k in obj):
            return {k: _encode_json(v) for k, v in obj.items()}
        return {'__dict__': [[_encode_json(k), _encode_json(v)] for k, v in obj.items()]}
    raise _NotJSON(type(obj).__name__)


def _decode_json(obj):
    """
    Invert :func:`_encode_json`

    Parameters
    ----------
    obj : object
        Structure produced by ``json.loads`` on an encoded value

    Returns
    ----------
    value : object
        The original value
    """
    if isinstance(obj, list):
        return [_decode_json(x) for x in obj]
    if isinstance(obj, dict):
        if '__np__' in obj:
            dtype = np.dtype(obj['__np__'])
            if dtype.kind == 'c':
                return dtype.type(complex(*obj['v']))
            return dtype.type(obj['v'])
        if '__complex__' in obj:
            return complex(*obj['__complex__'])
        if '__bytes__' in obj:
            return base64.b64decode(obj['__bytes__'])
        if '__tuple__' in obj:
            return tuple(_decode_json(x) for x in obj['__tuple__'])
        if '__dict__' in obj:
            return {_hashable(_decode_json(k)): _decode_json(v) for k, v in obj['__dict__']}
        return {k: _decode_json(v) for k, v in obj.items()}
    return obj


def _hashable(key):
    """Return ``key`` unchanged (decoded dictionary keys are scalars or tuples)."""
    return key


def _write_string(grp, name, text, type_name):
    """Write ``text`` as a variable-length UTF-8 string dataset tagged with ``type_name``."""
    dset = grp.create_dataset(name, data=text, dtype=h5py.string_dtype())
    dset.attrs['_type'] = type_name
    return dset


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------

def _plain_key(key):
    """True if ``key`` can be used directly as the name of an HDF5 node."""
    return type(key) is str and key not in ('', '.', '..') and '/' not in key \
        and not key.startswith('__')


def _save_dict_items(grp, data, ckw):
    """
    Save the items of a dictionary as children of an HDF5 group

    Parameters
    ----------
    grp : h5py.Group
        Group to write into

    data : dict
        Dictionary to save

    ckw : dict
        Compression keyword arguments for array datasets
    """
    if all(_plain_key(k) for k in data):
        for key, item in data.items():
            _save_item(grp, key, item, ckw)
        return
    try:
        keys = json.dumps([_encode_json(k) for k in data])
    except _NotJSON as e:
        raise TypeError('Cannot save a dictionary key of type {}'.format(e)) from None
    _write_string(grp, _KEYS_NODE, keys, 'json')
    for i, item in enumerate(data.values()):
        _save_item(grp, _ITEM_NODE.format(i), item, ckw)


def _save_index(grp, name, index, ckw):
    """
    Save a pandas index (row labels or column labels)

    A RangeIndex is stored as its start, stop and step.
    """
    if isinstance(index, pd.RangeIndex):
        grp.attrs['_' + name + '_range'] = [index.start, index.stop, index.step]
        return
    labels = index.tolist()
    try:
        _write_string(grp, name, json.dumps(_encode_json(labels)), 'json')
    except _NotJSON:
        _save_array(grp, name, np.asarray(index), ckw)
    if index.name is not None:
        grp.attrs['_' + name + '_name'] = json.dumps(_encode_json(index.name))


def _save_array(grp, name, arr, ckw):
    """
    Save a numpy array

    Parameters
    ----------
    grp : h5py.Group
        Group to write into

    name : str
        Name of the new node

    arr : numpy.ndarray
        Array of numbers, booleans, complex numbers, strings, datetimes, or
        Python objects that can be written as JSON

    ckw : dict
        Compression keyword arguments
    """
    kind = arr.dtype.kind
    ckw = ckw if (arr.ndim > 0 and arr.size > 0) else {}
    if kind in 'biuf':
        dset = grp.create_dataset(name, data=arr, **ckw)
        dset.attrs['_type'] = 'ndarray'
    elif kind == 'c':
        sub = grp.create_group(name)
        sub.attrs['_type'] = 'complex_array'
        sub.attrs['_dtype'] = arr.dtype.str
        sub.create_dataset('real', data=arr.real, **ckw)
        sub.create_dataset('imag', data=arr.imag, **ckw)
    elif kind in 'US' or (kind == 'O' and all(isinstance(x, str) for x in arr.ravel())):
        if kind == 'S':
            dset = grp.create_dataset(name, data=arr)
            dset.attrs['_type'] = 'ndarray'
        else:
            dset = grp.create_dataset(name, data=arr.astype(object), dtype=h5py.string_dtype(), **ckw)
            dset.attrs['_type'] = 'str_array'
            dset.attrs['_dtype'] = arr.dtype.str
    elif kind in 'mM':
        dset = grp.create_dataset(name, data=arr.view(np.int64), **ckw)
        dset.attrs['_type'] = 'datetime_array'
        dset.attrs['_dtype'] = arr.dtype.str
    elif kind == 'O':
        try:
            text = json.dumps(_encode_json(arr.ravel().tolist()))
        except _NotJSON as e:
            raise TypeError("Cannot save object array '{}' holding values of type {}".format(name, e)) from None
        dset = _write_string(grp, name, text, 'object_array')
        dset.attrs['_shape'] = list(arr.shape)
    else:
        raise TypeError("Cannot save array '{}' with dtype {}".format(name, arr.dtype))


def _save_item(grp, name, item, ckw):
    """
    Save one value as a child of an HDF5 group

    Parameters
    ----------
    grp : h5py.Group
        Group to write into

    name : str
        Name of the new node

    item : object
        The value (see :func:`save_dict_to_hdf5` for the supported types)

    ckw : dict
        Compression keyword arguments for array datasets
    """
    if isinstance(item, dict):
        sub = grp.create_group(name)
        sub.attrs['_type'] = 'dict'
        _save_dict_items(sub, item, ckw)
    elif isinstance(item, pd.DataFrame):
        sub = grp.create_group(name)
        sub.attrs['_type'] = 'dataframe'
        sub.attrs['_version'] = FORMAT_VERSION
        dtypes = [str(d) for d in item.dtypes]
        sub.attrs['_dtypes'] = json.dumps(dtypes)
        if len(set(dtypes)) <= 1 and item.to_numpy().dtype.kind in 'biufc':
            _save_array(sub, 'values', item.to_numpy(), ckw)
        else:
            sub.attrs['_n_columns'] = item.shape[1]
            for i in range(item.shape[1]):
                _save_array(sub, 'column_{}'.format(i), np.asarray(item.iloc[:, i]), ckw)
        _save_index(sub, 'columns', item.columns, ckw)
        _save_index(sub, 'index', item.index, ckw)
    elif isinstance(item, pd.Series):
        sub = grp.create_group(name)
        sub.attrs['_type'] = 'series'
        sub.attrs['_version'] = FORMAT_VERSION
        sub.attrs['_dtype'] = str(item.dtype)
        sub.attrs['_name'] = json.dumps(_encode_json(item.name))
        _save_array(sub, 'values', np.asarray(item), ckw)
        _save_index(sub, 'index', item.index, ckw)
    elif isinstance(item, pd.Index):
        _save_array(grp, name, np.asarray(item), ckw)
    elif isinstance(item, np.ndarray):
        _save_array(grp, name, item, ckw)
    elif item is None:
        sub = grp.create_group(name)
        sub.attrs['_type'] = 'none'
    elif isinstance(item, str):
        _write_string(grp, name, str(item), 'string')
    elif isinstance(item, bool):
        grp.create_dataset(name, data=item).attrs['_type'] = 'bool'
    elif isinstance(item, int):
        if -2 ** 63 <= item < 2 ** 63:
            grp.create_dataset(name, data=np.int64(item)).attrs['_type'] = 'int'
        else:
            _write_string(grp, name, json.dumps(item), 'json')
    elif isinstance(item, float):
        grp.create_dataset(name, data=np.float64(item)).attrs['_type'] = 'float'
    elif isinstance(item, complex):
        grp.create_dataset(name, data=np.complex128(item)).attrs['_type'] = 'complex'
    elif isinstance(item, bytes):
        grp.create_dataset(name, data=np.void(item) if item else np.void(b'\x00')).attrs['_type'] = \
            'bytes' if item else 'empty_bytes'
    elif isinstance(item, np.generic):
        if item.dtype.kind not in 'biufc':
            raise TypeError("Cannot save numpy scalar '{}' of type {}".format(name, item.dtype))
        grp.create_dataset(name, data=item).attrs['_type'] = 'numpy_scalar'
    elif isinstance(item, (list, tuple)):
        try:
            text = json.dumps(_encode_json(item))
        except _NotJSON:
            sub = grp.create_group(name)
            sub.attrs['_type'] = 'sequence'
            sub.attrs['_kind'] = 'tuple' if isinstance(item, tuple) else 'list'
            sub.attrs['_length'] = len(item)
            for i, x in enumerate(item):
                _save_item(sub, str(i), x, ckw)
        else:
            _write_string(grp, name, text, 'json')
    else:
        raise TypeError("Cannot save '{}': unsupported type {}".format(name, type(item).__name__))


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _text(value):
    """Decode bytes (or numpy bytes) to str; other values are returned unchanged."""
    if isinstance(value, bytes):
        return value.decode('utf-8')
    if isinstance(value, np.str_):
        return str(value)
    return value


def _load_attr(value):
    """
    Convert an HDF5 attribute holding a legacy (deepdish) value to Python

    Parameters
    ----------
    value : object
        The attribute as returned by h5py

    Returns
    ----------
    value : object
        str for text, Python scalars for numpy scalars, arrays otherwise
    """
    if isinstance(value, h5py.Empty):
        return ''
    if isinstance(value, (bytes, np.str_)):
        return _text(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _root_attrs(f):
    """Names of the root attributes of a legacy file that hold user data."""
    if 'supereeg_format' in f.attrs:
        return []
    return [k for k in f.attrs.keys() if k not in _LEGACY_ATTRS]


def _data_attrs(node):
    """User data that deepdish stored as attributes of a group."""
    return {k: _load_attr(v) for k, v in node.attrs.items()
            if k not in _LEGACY_ATTRS and not k.startswith('_')}


def _load_root(f):
    """
    Load the dictionary stored at the root of a file

    Parameters
    ----------
    f : h5py.File
        An open file

    Returns
    ----------
    data : dict
        The stored dictionary, including legacy root attributes
    """
    result = {k: _load_attr(f.attrs[k]) for k in _root_attrs(f)}
    result.update(_load_dict_items(f))
    return result


def _load_dict_items(grp):
    """Load the children of a group as a dictionary."""
    if _KEYS_NODE in grp:
        keys = _decode_json(json.loads(grp[_KEYS_NODE].asstr()[()]))
        return {_hashable(k): _load_item(grp[_ITEM_NODE.format(i)]) for i, k in enumerate(keys)}
    return {key: _load_item(grp[key]) for key in grp.keys()}


def _load_index(grp, name, length):
    """Load row or column labels saved by :func:`_save_index` (or by earlier versions)."""
    rng = grp.attrs.get('_' + name + '_range', None)
    if rng is not None:
        index = pd.RangeIndex(int(rng[0]), int(rng[1]), int(rng[2]))
    elif name in grp:
        labels = _load_item(grp[name])
        if isinstance(labels, np.ndarray):
            labels = [_text(x) for x in labels.tolist()]
        index = pd.Index(labels)
    else:
        index = pd.RangeIndex(length)
    index_name = grp.attrs.get('_' + name + '_name', None)
    if index_name is not None:
        index.name = _decode_json(json.loads(_text(index_name)))
    return index


def _load_dataset(item):
    """
    Load an HDF5 dataset

    Parameters
    ----------
    item : h5py.Dataset
        The dataset

    Returns
    ----------
    value : object
        The stored value
    """
    item_type = _text(item.attrs.get('_type', None))
    if item_type in ('json', 'object_array', 'string'):
        text = _text(item.asstr()[()]) if h5py.check_string_dtype(item.dtype) else _text(item[()])
        if item_type == 'string':
            return str(text)
        value = _decode_json(json.loads(text))
        if item_type == 'object_array':
            arr = np.empty(len(value), dtype=object)
            arr[:] = value
            return arr.reshape([int(n) for n in item.attrs['_shape']])
        return value
    if item_type == 'str_array':
        arr = np.asarray(item.asstr()[()], dtype=object)
        dtype = np.dtype(_text(item.attrs.get('_dtype', '|O')))
        return arr if dtype.kind == 'O' else arr.astype(dtype)
    if item_type == 'datetime_array':
        return np.asarray(item[()]).view(np.dtype(_text(item.attrs['_dtype'])))
    if item_type == 'empty_bytes':
        return b''
    if item_type == 'bytes':
        return item[()].tobytes()

    data = item[()]
    if item_type == 'ndarray':
        return np.asarray(data)
    if item_type == 'numpy_scalar':
        return data
    if item_type == 'bool':
        return bool(data)
    if item_type == 'int':
        return int(data)
    if item_type == 'float':
        return float(data)
    if item_type == 'complex':
        return complex(data)
    if item_type == 'list':  # December 2025 layout: numeric list
        return np.asarray(data).tolist()

    # untagged: legacy deepdish, or scalars and arrays of the December 2025 layout
    if isinstance(data, bytes):
        return data.decode('utf-8')
    if isinstance(data, np.generic):
        return data.item()
    return data


def _load_deepdish_sequence(item, kind):
    """Load a list or tuple that deepdish stored as items ``i0``, ``i1``, ..."""
    result = []
    i = 0
    while True:
        key = 'i{}'.format(i)
        if key in item.attrs:
            result.append(_load_attr(item.attrs[key]))
        elif key in item:
            result.append(_load_item(item[key]))
        else:
            break
        i += 1
    return tuple(result) if kind == 'tuple' else result


def _load_group(item):
    """
    Load an HDF5 group

    Parameters
    ----------
    item : h5py.Group
        The group

    Returns
    ----------
    value : object
        The stored value (dict, list, tuple, DataFrame, Series, complex array or None)
    """
    item_type = _text(item.attrs.get('_type', None))

    if item_type == 'dict':
        return _load_dict_items(item)

    if item_type == 'none':
        return None

    if item_type == 'sequence':
        values = [_load_item(item[str(i)]) for i in range(int(item.attrs['_length']))]
        return tuple(values) if _text(item.attrs['_kind']) == 'tuple' else values

    if item_type == 'complex_array':
        real = item['real'][()]
        imag = item['imag'][()]
        # assign the parts separately: 1j * (-inf) would give nan - inf*j
        result = np.empty(np.shape(real), dtype=np.dtype(_text(item.attrs.get('_dtype', '<c16'))))
        result.real = real
        result.imag = imag
        return result

    if item_type == 'list':  # December 2025 layout: list of strings
        return [_text(d) for d in item['data'][()]]

    if item_type == 'dataframe':
        if '_version' in item.attrs:
            dtypes = json.loads(_text(item.attrs['_dtypes']))
            if 'values' in item:
                values = _load_item(item['values'])
                frame = pd.DataFrame(values, columns=_load_index(item, 'columns', values.shape[1]),
                                     index=_load_index(item, 'index', values.shape[0]))
            else:
                n_columns = int(item.attrs['_n_columns'])
                columns = [_load_item(item['column_{}'.format(i)]) for i in range(n_columns)]
                n_rows = len(columns[0]) if n_columns else 0
                index = _load_index(item, 'index', n_rows)
                frame = pd.DataFrame({i: pd.Series(c, index=index) for i, c in enumerate(columns)}, index=index)
                for i, dtype in enumerate(dtypes):
                    frame[i] = _astype(frame[i], dtype)
                frame.columns = _load_index(item, 'columns', n_columns)
            return frame
        values = item['values'][()]
        columns = [_text(c) for c in item['columns'][()]]
        return pd.DataFrame(values, columns=columns, index=item['index'][()])

    if item_type == 'series':
        if '_version' in item.attrs:
            values = _load_item(item['values'])
            series = pd.Series(values, index=_load_index(item, 'index', len(values)),
                               name=_decode_json(json.loads(_text(item.attrs['_name']))))
            return _astype(series, _text(item.attrs['_dtype']))
        values = item['values'][()]
        if values.dtype.kind in 'OS':
            values = np.array([_text(v) for v in values], dtype=object)
        return pd.Series(values, index=item['index'][()], name=_text(item.attrs.get('name', None)))

    # ---- legacy deepdish layouts ----
    title = item.attrs.get('TITLE', None)
    title = _text(title) if isinstance(title, (bytes, np.str_, str)) else ''
    if title.startswith('nonetype:'):
        return None
    if title.startswith('dict:'):
        result = _data_attrs(item)
        result.update({key: _load_item(item[key]) for key in item.keys()})
        return result
    if title.startswith('list:'):
        return _load_deepdish_sequence(item, 'list')
    if title.startswith('tuple:'):
        return _load_deepdish_sequence(item, 'tuple')

    pandas_type = _text(item.attrs.get('pandas_type', None))
    if pandas_type == 'series':
        name = _text(item.attrs.get('name', None))
        return pd.Series(item['values'][()], index=item['index'][()],
                         name=None if name in (None, 'N.') else name)
    if pandas_type == 'frame':
        if 'block0_values' in item:
            values = item['block0_values'][()]
            labels = item['axis0'][()] if 'axis0' in item else (
                item['block0_items'][()] if 'block0_items' in item else range(values.shape[1]))
            index = item['axis1'][()] if 'axis1' in item else range(values.shape[0])
            return pd.DataFrame(values, columns=[_text(c) for c in labels], index=index)
        if 'values' in item:
            values = item['values'][()]
            columns = _load_item(item['columns']) if 'columns' in item else range(values.shape[1])
            index = _load_item(item['index']) if 'index' in item else range(values.shape[0])
            return pd.DataFrame(values, columns=columns, index=index)

    result = _data_attrs(item)
    result.update({key: _load_item(item[key]) for key in item.keys()})
    return result


def _astype(obj, dtype):
    """Cast a pandas object back to its saved dtype when the dtype still exists."""
    if str(obj.dtype) == dtype:
        return obj
    try:
        return obj.astype(dtype)
    except (TypeError, ValueError):
        return obj


def _load_item(item):
    """
    Load one HDF5 node (dataset or group), in any of the supported layouts

    Parameters
    ----------
    item : h5py.Dataset or h5py.Group
        The node

    Returns
    ----------
    value : object
        The stored value
    """
    if isinstance(item, h5py.Dataset):
        return _load_dataset(item)
    if isinstance(item, h5py.Group):
        return _load_group(item)
    raise TypeError('Unsupported HDF5 node: ' + repr(item))
