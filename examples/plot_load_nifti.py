# -*- coding: utf-8 -*-
"""
=============================
Load and plot nifti file
=============================

This example loads a nifti file and plots it.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

# import
import supereeg as se

# load example nifti
# a 4D image (500 volumes) on a 6mm grid
nii = se.load('example_nifti')
print(nii.shape)

# plot nifti (the first volume by default)
nii.plot_anat()

# the templates can be loaded the same way:
# gray matter masked MNI152 brain downsampled to 20mm
gray = se.load('gray', vox_size=20)
print(gray.shape)

# its non-zero voxels are the gray matter locations
print(gray.get_locs().shape)

gray.plot_anat()
