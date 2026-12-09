# -*- coding: utf-8 -*-
"""
===============================
Index and resample nifti object
===============================

In this example, we load a brain object as a nifti object, index 5 timepoints, and resample the image
in space and in time.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

# load
import supereeg as se

#  initialize a nifti object with a brain object or model object; a 6 mm grid keeps the image small
#  (at the default resolution the 5,000 samples of the example data take about 10 GB)
bo_nii = se.load('example_data', return_type='nii', vox_size=6)
print(bo_nii.shape)

# or you can slice first 5 time points
bo_nii_slice = bo_nii.get_slice(index=[0,1,2,3,4])
print(bo_nii_slice.shape)

# an integer index gives a single (3D) volume
bo_nii_first = bo_nii.get_slice(0)
print(bo_nii_first.shape)

# resample to a new voxel size (in mm)
bo_nii_10mm = bo_nii_slice.resample(vox_size=10)
print([float(z) for z in bo_nii_10mm.header.get_zooms()[:3]], bo_nii_10mm.shape)

# resample in time: the example data were recorded at 256 Hz
bo_nii_64hz = bo_nii.get_slice(range(256)).resample(sample_rate=64, original_sample_rate=256)
print(bo_nii_64hz.shape)

# plot the first volume before and after spatial resampling
bo_nii_first.plot_glass_brain()
bo_nii_10mm.plot_glass_brain()
