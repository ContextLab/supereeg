# -*- coding: utf-8 -*-
"""
=============================
Loading data
=============================

Here, we load an example dataset and then print out some information about it.
Example datasets are downloaded the first time they are requested and kept in
the folder returned by ``se.get_data_dir()``.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

# import
import supereeg as se

# example data are downloaded once and kept in this folder (``~/supereeg_data``
# unless the SUPEREEG_DATA_DIR environment variable names another folder)
print(se.get_data_dir())

# load example data
bo = se.load('example_data')

# check out the brain object (bo)
bo.info()

# look data, stored as pandas dataframe
print(bo.data.head())

# you can also load a single field of the file
locs = se.load('example_data', field='locs')
print(locs[:5])

# or load the file as another type: 'bo', 'mo', 'nii' or 'locs'
lo = se.load('example_data', return_type='locs')
lo.info()

# then can visualize locations
bo.plot_locs()

# visualize the data with plot_data
# the default time window is the first 10 seconds, but you can specify your own timewindow
bo.plot_data(time_min=0, time_max=5)
