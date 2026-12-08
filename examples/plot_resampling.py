# -*- coding: utf-8 -*-
"""
=============================
Resampling
=============================

This example shows you how to resample your data

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

# import
import supereeg as se

# load example data
bo = se.load('example_data')

# info contains sample rate
bo.info()

# default resample returns the brain object
bo.resample()

# show new info - nothing changed if resample_rate isn't specified
bo.info()

# plot the first 2 seconds of the first electrode
bo.plot_data(electrode=0, time_min=0, time_max=2, title='256 Hz')

# resample to specified sample rate
bo.resample(64)

# show new info
bo.info()

# plot the first 2 seconds of the first electrode again
bo.plot_data(electrode=0, time_min=0, time_max=2, title='64 Hz')

# can also change sample rate when converting to nifti image
nii = bo.to_nii(template='gray', vox_size=20, sample_rate=32)
print(nii.shape)
