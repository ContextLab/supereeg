# -*- coding: utf-8 -*-
"""
=============================
Explore labels
=============================

In this example, we load in a single subject example, load a model, and predict activity at all
model locations. We then plot locations, which are colored labels 'observed' and 'reconstructed'.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

import numpy as np
import supereeg as se

# load example data
bo = se.load('example_data')

# plot original locations
bo.plot_locs()

# load example model
model = se.load('example_model')

# the default (nearest_neighbor=False) keeps the electrodes at their own locations and reconstructs at all
# model locations
reconstructed_bo = model.predict(bo, nearest_neighbor=False)

# each location is labeled 'observed' or 'reconstructed'
labels, counts = np.unique(reconstructed_bo.label, return_counts=True)
print(dict(zip(labels, counts)))

# plot the all reconstructed locations (observed in blue, reconstructed in red)
reconstructed_bo.plot_locs()

# with nearest_neighbor=True each electrode is first moved to the nearest model location
nn_bo = model.predict(bo, nearest_neighbor=True)
labels, counts = np.unique(nn_bo.label, return_counts=True)
print(dict(zip(labels, counts)))
nn_bo.plot_locs()
