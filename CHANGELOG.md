# Changelog

## 0.3.0

### Behavior changes

Results from 0.3.0 can differ from 0.2.x.  The changes that matter most:

- **Blurring.**  When a model is blurred to new locations, the numerator and
  denominator are each summed over all pairs of source locations, with radial
  basis function weights.  Blurred models (and reconstructions that rely on
  them) differ from 0.2.x and no longer depend on the order of the locations.
- **Model locations are sorted and unique.**  A model's locations are stored
  in sorted order with duplicates removed, whatever order they were given in.
  The rows of a `mask` passed with `locs` follow the order of `locs`.
- **`n_subs` is counted.**  Each Brain or Nifti object counts as one subject,
  a Model counts its own `n_subs`, and a list counts the sum over its members.
  The `n_subs` argument is used only for a correlation matrix (or
  numerator/denominator) passed as data, and is ignored otherwise.
- **Subtraction.**  `mo1 - mo2` subtracts numerators and denominators, no
  longer changes either operand, and returns a new model whose `meta['stable']`
  is `False`.  Combining an unstable model with more data raises
  `supereeg.UnstableModelError` (a subclass of `AssertionError`).
- **Reconstruction uses a valid correlation matrix.**  A blurred model is in
  general not a valid (positive semidefinite) correlation matrix, and
  reconstructing from it directly lets the directions of its negative
  eigenvalues dominate the weights.  `Model.predict` and `Model.get_predictor`
  now reconstruct from the nearest valid correlation matrix (negative
  eigenvalues set to zero, unit diagonal) over the model's, the observed and
  the reconstructed locations: `method='strict'`, the default.  When the
  blurred matrix is already valid nothing changes.  `method='blur'`
  reconstructs from the blurred matrix as 0.2.x did.  On simulated patients
  (`tests/test_model_values.py::test_strict_reconstructs_simulated_patients_better_than_blur`),
  held-out electrodes were recovered with a mean correlation of about 0.9
  with `'strict'` and about 0.57 with `'blur'`.  `'strict'` costs an
  eigendecomposition per predictor (about 0.6 s for 2,000 locations and 7 s
  for 4,000 on a laptop).
- **`Model.predict` does not modify the model**, also with `force_update=True`
  (a copy is updated).
- **`rbf_width`.**  The model's `rbf_width` is used wherever the model is
  blurred (construction, `update`, `set_locs`, `predict`) and is saved with
  the model.
- **Nifti plots.**  The default `index` of `Nifti.plot_anat` and
  `Nifti.plot_glass_brain` is 0, the first volume (it was 1).
- **Gray matter template.**  `se.load('gray')` returns the template with
  everything outside the gray matter set to zero, so its non-zero voxels are
  the gray matter locations (382 locations at `vox_size=20`).
- **`Brain.to_nii` geometry.**  A Brain object made from a Nifti image is
  written back on the grid of that image by default (when neither `template`
  nor `vox_size` is given).  Electrodes that share a voxel are averaged, and a
  location outside the image raises a `ValueError`.
- **Resampling.**  `Brain.resample` uses a polyphase anti-aliasing filter
  (`scipy.signal.resample_poly`) within each session; spatial resampling of
  Nifti images uses nilearn.
- **Simulation.**  The simulate functions use a local random number generator
  and never touch numpy's global random state; `noise` is the standard
  deviation of independent noise added to each electrode; `cov='distance'` is
  an exponential kernel of the distance between electrodes.
- **File format.**  `.bo`, `.mo` and `.locs` files are HDF5 files written with
  h5py (deepdish is no longer used).  Files written by earlier versions,
  including the example data, can still be read.
- **GPU by default.**  Models use a GPU when one is available: the default
  `gpu=None` uses the best GPU (CUDA, then Apple MPS) if torch is installed
  and sees one, and numpy otherwise, without installing torch or warning.
  `gpu=False`, or the environment variable `SUPEREEG_GPU=0`, keeps
  everything on the CPU.  The MPS device computes in float32, so on Apple
  silicon results differ from the CPU's by about 1e-4 (Fisher z).
  `gpu=True` installs torch if needed, as before.
- **GPU backend.**  The GPU backend uses torch (CUDA or Apple MPS) instead of CuPy.
  Building a model sums the blurred correlation matrices of every subject
  with one set of matrix products, followed by one pass of logarithms over
  the locations x locations matrix (on the GPU when there is one), instead
  of one pass per subject.
- **`Model.update` blurs new subjects once.**  The new data's model is built
  at the union of locations rather than at its own electrodes and then
  blurred again, so updating a model with more subjects gives the same
  model as building it from all of them (before, entries could differ by
  more than 1 in Fisher z).
- **Python 3.10 or later** is required.

### New features

- `supereeg.save(obj, fname)`: save a Brain, Model, Nifti or Location object,
  choosing the format from the file extension and converting if needed.
- `Brain(..., events=)`: an event label for each sample, kept through
  indexing, resampling, saving and loading.
- `Brain.plot_network` and `Model.plot_network`: 3D renderings of locations,
  and of correlations among them, on a brain surface (through htfa).
- `Brain.set_locs` and `Brain.remap`: move a Brain object's data to new
  locations, by RBF-weighted blurring or by nearest neighbor.
- `Nifti.resample` (space and time), `Nifti.set_locs`, `Nifti.make_sliced_gif`,
  and `supereeg.Nifti2` (`Brain.to_nii2`).  `Nifti.get_slice` accepts integers
  (giving a 3D image), slices, ranges, lists and boolean arrays, and raises an
  `IndexError` for volumes that are out of range.
- `supereeg.Location`: a working class for sets of locations (indexing,
  `merge`, `is_subset`, `is_superset`, `get_mapper`, `plot_locs`, `.locs`
  files, Talairach input with `reference='tal'`).
- `supereeg.load(..., return_type='locs')`; `supereeg.get_data_dir()` and the
  `SUPEREEG_DATA_DIR` environment variable choose where example data are kept.
  Downloads are validated, and a failed download raises
  `supereeg.DownloadError`.
- `Model(..., mask=)` and `Model.set_mask`: force chosen pairs of locations
  to a correlation of 0.
- `Model(..., combine='fisher' | 'logeuclid' | 'riemann')` and
  `supereeg.average_corrmats`: Fisher z, log-Euclidean and affine-invariant
  Riemannian averages of correlation matrices.
- `Model(..., backend='auto' | 'numpy' | 'torch' | 'cuda' | 'mps')`.
- `Model.get_predictor` and `supereeg.Predictor`: the reconstruction weights
  for a fixed set of electrodes, which can be applied one sample at a time
  (real-time prediction).
- `Model.predict(..., recon_locs=, zscore_output=True, return_std=False)`:
  reconstruct at chosen locations, return the conditional mean without
  z-scoring it, and return posterior standard deviations.  `predict` also
  accepts Nifti and Model objects.  The standard deviations lie between 0
  and 1 (in units of the z-scored data); with `method='blur'` they are
  computed from the nearest valid correlation matrix whenever the blurred
  model would give a variance outside [0, 1].
- `Model.copy`, and `loc in model` / `loc in brain` / `loc in location`.
- Optional dependencies (extras `gpu`, `hypertools`, `brain3d`) are installed
  the first time a feature needs them; `supereeg.set_autoinstall(False)` or
  `SUPEREEG_AUTO_INSTALL=0` switches that off.  `supereeg.require` imports an
  optional dependency the same way.
- Plot methods of Brain, Nifti and Location objects, and `Model.plot_data`,
  take `show=` and return the figure, axes or nilearn display.
- Paths may be given as `os.PathLike` objects.
- `simulate_bo(..., sessions=<int>)` splits the samples into that many
  sessions.

### Fixes

- Nifti to Brain and Brain to Nifti conversion (use of the image affine, exact
  3D and 4D round trips, co-located electrodes, locations outside the volume).
- HDF5 round trips are exact (types, nested containers, strings, complex
  arrays) and files are written atomically.
- `make_gif` draws all frames with one color scale (each frame used to be
  scaled to its own largest value), and closes the figures it creates.
- `plot_locs` and `plot_data` work with current nilearn, matplotlib and
  seaborn.
- Loading with `sample_inds` / `loc_inds` reads only the requested part of
  the file.
- `supereeg.load(..., return_type='bo', vox_size=)` honors `vox_size`.
- Kurtosis of constant channels, sessions that are interleaved in time, and
  per-session sample rates are handled.
- Compatibility with current numpy, pandas, scipy, nibabel and nilearn.

### Removed

- `Brain.next()` and `Location.next()` (the objects are iterable with `for`).
- The CuPy/CUDA kernel (`supereeg/kernel.py`) and the deepdish dependency.
- Names that leaked into the `supereeg` namespace through
  `from .simulate import *` (`np`, `pd`, `scipy`, `datasets`, ...).  The
  public API is `supereeg.__all__`.
- The Dockerfile (`docker/`); install with pip instead.
- `setup.py`, `requirements.txt` and the Travis configuration (replaced by
  `pyproject.toml` and a GitHub Actions workflow).
- Eight analysis scripts in `examples/` that were not examples of the toolbox,
  and generated documentation output that had been committed.

### Documentation

- Examples and tutorials run under the current code and are executed when the
  documentation is built; the example gallery follows the order loading,
  brain objects, locations, models, prediction, nifti images, simulation.
- The API reference covers everything in `supereeg.__all__`.
- Every tutorial and gallery example has an "Open in Colab" badge.  The
  notebooks of the examples are in `examples/notebooks`, written from the
  example scripts by `docs/make_example_notebooks.py`.
