# -*- coding: utf-8 -*-
"""
=============================
Location objects
=============================

A location object holds a set of unique locations in MNI space, kept in sorted
order.  This example creates location objects, combines and compares them,
saves and loads them, and uses one to move a brain object's data to new
locations.

"""

# License: MIT

# import
import os
import tempfile

import supereeg as se

# load example data
bo = se.load('example_data')

# create a location object from the brain object's locations
lo = se.Location(bo)
lo.info()

# a location object can also be created from an array or DataFrame of
# coordinates, from a model or nifti object, or from a file
model_lo = se.Location('example_model')
model_lo.info()

# the number of locations
print(len(lo))

# index with an integer to get one location
print(lo[0])

# index with a slice or list to get a new location object
first_ten = lo[:10]
first_ten.info()

# check whether a location is in the object
print(lo[0] in first_ten)
print([0, 0, 0] in first_ten)

# compare sets of locations
print(first_ten.is_subset(lo))
print(lo.is_superset(first_ten))
print(lo.is_subset(model_lo))

# merge returns the union of two sets of locations
both = lo.merge(model_lo)
both.info()

# save and load (.locs files)
with tempfile.TemporaryDirectory() as tmpdir:
    lo.save(os.path.join(tmpdir, 'example.locs'))
    lo_loaded = se.load(os.path.join(tmpdir, 'example.locs'))
print(lo_loaded.is_subset(lo) and lo_loaded.is_superset(lo))

# get_mapper returns a function that moves other objects to these locations
mapper = model_lo.get_mapper()
bo_mapped = mapper(bo)
bo_mapped.info()

# plot the locations
lo.plot_locs()
model_lo.plot_locs()
