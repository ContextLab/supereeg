# -*- coding: utf-8 -*-
"""
=============================
Convert and save nifti file
=============================

This example converts a brain object into a nifti and saves it.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

# import
import os
import tempfile

import supereeg as se


# load example data to convert to nifti
bo = se.load('example_data')

# convert to nifti two ways:

# if no template is passed the default uses the gray matter masked brain, downsampled to the brain object's
# voxel size (the smallest spacing between its locations, limited to between 3 and 20 mm)
# 1: convert with to_nii() method
nii_bo1 = bo.to_nii(template='gray', vox_size=20)

nii_bo1.plot_glass_brain()

# 2: pass to initialize nifti
nii_bo2 = se.Nifti(bo, template='gray', vox_size=20)

nii_bo2.plot_glass_brain()

# save nifti (here to a temporary folder) and load it back
with tempfile.TemporaryDirectory() as tmpdir:
    nii_bo1.save(os.path.join(tmpdir, 'example.nii'))
    nii_loaded = se.load(os.path.join(tmpdir, 'example.nii'))
    print(nii_loaded.shape)
