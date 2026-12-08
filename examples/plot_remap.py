# -*- coding: utf-8 -*-
"""
=============================
Move data to new locations
=============================

This example moves a brain object's data to a new set of locations with
``set_locs`` and ``remap``.  The data can either be blurred out to the new
locations (each new location gets a radial basis function weighted average of
the electrodes' data), or each electrode can be moved to its nearest new
location.

"""

# License: MIT

# import
import supereeg as se

# load example data
bo = se.load('example_data')

# plot original locations
bo.plot_locs()

# the new locations: the locations of the example model
model = se.load('example_model')
new_locs = model.get_locs()

# blur the data out to the new locations (default)
bo_blur = bo.set_locs(new_locs)

# every new location holds data; blurred locations are labeled 'reconstructed'
bo_blur.info()
bo_blur.plot_locs()

# or move each electrode to its nearest new location
# electrodes further than match_threshold from every new location are dropped
# and electrodes that move to the same location are averaged
bo_nn = bo.set_locs(new_locs, nearest_neighbors=True)
bo_nn.info()
bo_nn.plot_locs()

# keep the original electrodes as well
bo_all = bo.set_locs(new_locs, include_original_locations=True)
bo_all.info()

# remap takes the locations from another object (or a file)
bo_remap = bo.remap(model)
assert bo_remap.get_locs().equals(bo_blur.get_locs())

# the original brain object is unchanged unless inplace=True
bo.info()
