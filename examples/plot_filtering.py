# -*- coding: utf-8 -*-
"""
=============================
Filtering electrodes
=============================

This example filters electrodes based on kurtosis thresholding (default=10).

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

# import
import supereeg as se

# load example data
bo = se.load('example_filter')

# plot filtered data as default
bo.plot_data()

# plot filtered locations as default (removed locations in aqua)
bo.plot_locs()

# 40 electrodes, 37 of which pass the filter
bo.info()
print(bo.get_locs().shape)

# or you can set filter to None if you want to plot original data
bo.filter = None

# plot unfiltered data
bo.plot_data()

# plot unfiltered locations
bo.plot_locs()

# all 40 locations
print(bo.get_locs().shape)

# apply_filter removes the electrodes that do not pass the filter;
# with inplace=False it returns a filtered copy
bo.filter = 'kurtosis'
bo_f = bo.apply_filter(inplace=False)

# 37 electrodes
bo_f.info()
