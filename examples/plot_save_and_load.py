# -*- coding: utf-8 -*-
"""
=============================
Saving and loading
=============================

This example saves a brain object with ``se.save``, which picks the file format
from the file extension (.bo, .mo, .nii, .nii.gz or .locs) and converts the
object first if its type differs from the format.  The files are then read back
with ``se.load``.

"""

# License: MIT

# import
import os
import tempfile

import numpy as np
import supereeg as se

# load example data
bo = se.load('example_data')

# write the files to a temporary folder
with tempfile.TemporaryDirectory() as tmpdir:

    # .bo: the brain object itself
    se.save(bo, os.path.join(tmpdir, 'example.bo'))

    # .locs: the brain object's locations
    se.save(bo, os.path.join(tmpdir, 'example.locs'))

    # .mo: the brain object is converted to a model first
    se.save(bo, os.path.join(tmpdir, 'example.mo'))

    # .nii: the brain object is converted to a nifti image first (here, its first 10 samples)
    se.save(bo[:10], os.path.join(tmpdir, 'example.nii'), template='gray')

    print(sorted(os.listdir(tmpdir)))

    # load each file back
    bo_loaded = se.load(os.path.join(tmpdir, 'example.bo'))
    lo_loaded = se.load(os.path.join(tmpdir, 'example.locs'))
    mo_loaded = se.load(os.path.join(tmpdir, 'example.mo'))
    nii_loaded = se.load(os.path.join(tmpdir, 'example.nii'))

    # for brain objects you can load only some samples or locations
    bo_first = se.load(os.path.join(tmpdir, 'example.bo'), sample_inds=range(100))

    # or a single field
    sample_rate = se.load(os.path.join(tmpdir, 'example.bo'), field='sample_rate')

# the loaded brain object holds the same data and locations
assert np.allclose(bo_loaded.get_data(), bo.get_data())
assert np.allclose(bo_loaded.get_locs(), bo.get_locs())

bo_loaded.info()
lo_loaded.info()
mo_loaded.info()
print(nii_loaded.shape)
print(bo_first.get_data().shape)
print(sample_rate)

# plot the loaded model
mo_loaded.plot_data(xticklabels=False, yticklabels=False)
