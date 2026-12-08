# -*- coding: utf-8 -*-
"""
==================================
Model options: RBF width and masks
==================================

When a model is built from data at other locations, the data are blurred out to
the model's locations with a radial basis function (RBF).  This example shows
how the width of the RBF changes a model, and how to mask a model so that
chosen pairs of locations have a correlation of 0.

"""

# License: MIT

import matplotlib.pyplot as plt
import numpy as np
import supereeg as se

# load example data
bo = se.load('example_data')

# the locations for the model: the locations of the example model
locs = se.load('example_model', field='locs')

# the weight between two locations d mm apart is exp(-d**2 / rbf_width),
# so a wider RBF spreads each electrode's data over more of the brain
f, axes = plt.subplots(1, 3)
f.set_size_inches(15, 4.5)
for ax, rbf_width in zip(axes, [5, 20, 80]):
    model = se.Model(bo, locs=locs, rbf_width=rbf_width)
    model.plot_data(ax=ax, show=False, xticklabels=False, yticklabels=False, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_title('rbf_width = ' + str(rbf_width))
plt.tight_layout()
plt.show()

# the width is kept with the model
model.info()

# a mask is a locations x locations boolean matrix; where it is False the
# model's correlation is 0.  Here we keep only pairs of locations in the same
# hemisphere (rows of the mask follow the model's sorted locations).
model = se.Model(bo, locs=locs)
x = model.get_locs()['x'].values
mask = (x[:, np.newaxis] * x[np.newaxis, :]) >= 0

# plot the model without and with the mask
f, (ax1, ax2) = plt.subplots(1, 2)
f.set_size_inches(11, 4.5)
unmasked = model.get_model()
model.plot_data(ax=ax1, show=False, xticklabels=False, yticklabels=False, vmin=-1, vmax=1, cmap='RdBu_r')
ax1.set_title('No mask')

# a mask can be given when the model is created (mask=) or set afterwards
model.set_mask(mask)
assert np.all(model.get_model()[~mask] == 0)
model.plot_data(ax=ax2, show=False, xticklabels=False, yticklabels=False, vmin=-1, vmax=1, cmap='RdBu_r')
ax2.set_title('Same-hemisphere mask')
plt.tight_layout()
plt.show()

# the data under the mask are kept, so the mask can be removed again
model.set_mask(None)
assert np.allclose(model.get_model(), unmasked)
