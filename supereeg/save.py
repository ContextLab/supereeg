import nibabel as nib

from .brain import Brain
from .io import _fspath
from .location import Location
from .model import Model
from .nifti import Nifti

_EXTENSIONS = (('.nii.gz', 'nii'), ('.nii', 'nii'), ('.bo', 'bo'), ('.mo', 'mo'), ('.locs', 'locs'))


def save(obj, fname, template=None, compression='blosc'):
    """
    Save a Brain, Model, Nifti or Location object to a file.

    The format is chosen from the file extension, and the object is converted
    first if its type differs from the format:

        .bo - supereeg.Brain (a Model or Nifti object is converted with ``supereeg.Brain(obj)``)

        .mo - supereeg.Model (a Brain or Nifti object is converted with ``supereeg.Model(obj)``)

        .nii, .nii.gz - supereeg.Nifti (a Brain or Model object is converted with ``Brain.to_nii``)

        .locs - supereeg.Location (the locations of a Brain, Model or Nifti object)

    If ``fname`` has none of these extensions, the extension that matches the
    type of ``obj`` is appended.  Files saved here are read back with
    ``supereeg.load``.

    Parameters
    ----------
    obj : supereeg.Brain, supereeg.Model, supereeg.Nifti, Nifti1Image or supereeg.Location
        The object to save

    fname : str or os.PathLike
        Path of the file to write

    template : supereeg.Brain, supereeg.Nifti, supereeg.Model, supereeg.Location, array, path, or None
        For a .bo file: the data are first moved to the template's locations
        with ``Brain.remap(template)``.  For a .nii file made from a Brain or
        Model object: the Nifti template passed to ``Brain.to_nii`` (a Nifti
        image, a path, 'gray' or 'std').  Not used for .mo and .locs files.

    compression : str or None
        Compression of .bo, .mo and .locs files: 'blosc' (default), 'gzip', 'lzf' or None

    Returns
    ----------
    saved : supereeg.Brain, supereeg.Model, supereeg.Nifti or supereeg.Location
        The object that was written, after any conversion: what
        ``supereeg.load(fname)`` gives back

    """
    is_image = isinstance(obj, (nib.Nifti1Image, nib.Nifti2Image))
    if not (is_image or isinstance(obj, (Brain, Model, Location))):
        raise TypeError('Can only save Brain, Model, Nifti and Location objects, not ' + type(obj).__name__)

    path = _fspath(fname)
    ftype = None
    for ext, kind in _EXTENSIONS:
        if path.lower().endswith(ext):
            ftype = kind
            break
    if ftype is None:
        ftype ='bo' if isinstance(obj, Brain) else 'mo' if isinstance(obj, Model) else \
            'locs' if isinstance(obj, Location) else 'nii'
        path += '.' + ftype

    if template is not None and ftype in ('mo', 'locs'):
        raise ValueError('template is only used when saving .bo and .nii files')

    if ftype == 'bo':
        if isinstance(obj, Location):
            raise TypeError('A Location object holds no data and cannot be saved as a Brain object')
        saved = obj if isinstance(obj, Brain) else Brain(obj)
        if template is not None:
            saved = saved.remap(template)
        saved.save(path, compression=compression)
    elif ftype == 'mo':
        if isinstance(obj, Location):
            raise TypeError('A Location object holds no data and cannot be saved as a Model object')
        saved = obj if isinstance(obj, Model) else Model(obj)
        saved.save(path, compression=compression)
    elif ftype == 'locs':
        saved = obj if isinstance(obj, Location) else Location(obj)
        saved.save(path, compression=compression)
    else:
        if isinstance(obj, Location):
            raise TypeError('A Location object holds no data and cannot be saved as a Nifti image')
        if is_image and template is None:
            saved = obj if isinstance(obj, Nifti) else Nifti(obj)
        else:
            bo = Brain(obj, filter=None) if is_image else (obj if isinstance(obj, Brain) else Brain(obj))
            saved = bo.to_nii(template=template)
        saved.to_filename(path)
    return saved
