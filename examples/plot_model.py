# -*- coding: utf-8 -*-
"""
=============================
Load and plot a model
=============================

Here we load the example model, and then plot it along with the locations.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

import supereeg as se
import numpy as np

# load example model
model = se.load('example_model')

# check out the model object
model.info()

# the model as a correlation matrix (locations x locations)
corrmat = model.get_model()
print(corrmat.shape)

# you can also load single fields of a saved model
locs = se.load('example_model', field='locs')
n_subs = se.load('example_model', field='n_subs')

# create a new model from a correlation matrix, its locations and the number of subjects
new_model = se.Model(data=corrmat, locs=locs, n_subs=n_subs)

# these should be the same
assert np.allclose(new_model.get_model(), model.get_model())

# plot it
model.plot_data(xticklabels=False, yticklabels=False)

# plot locations
model.plot_locs()
