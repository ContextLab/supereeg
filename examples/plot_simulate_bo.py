# -*- coding: utf-8 -*-
"""
=============================
Simulating a brain object
=============================

In this example, we demonstrate the simulate_bo function.
First, we'll simulate 100 locations. Then we'll simulate 1
brain object specifying a noise parameter and the correlational structure
of the data (a random positive semi-definite matrix). We'll then subsample 90 locations from the
original brain object, and use a model made from the original brain object
to predict activity at the remaining 10 locations.

"""

# Code source: Lucy Owen & Andrew Heusser
# License: MIT

import supereeg as se
import numpy as np

# simulate 100 locations
locs = se.simulate_locations(n_elecs=100)

# simulate brain object
bo = se.simulate_bo(n_samples=1000, sample_rate=100, cov='random', locs=locs, noise =.1)

# sample 90 locations, and get indices
sub_locs = locs.sample(90, replace=False).sort_values(['x', 'y', 'z']).index.values.tolist()

# index brain object to get sample patient
bo_sample = bo[: ,sub_locs]

# plot sample patient locations
bo_sample.plot_locs()

# plot sample patient data
bo_sample.plot_data()

# make model from brain object
r_model = se.Model(data=bo, locs=locs)

# predict
bo_s = r_model.predict(bo_sample, nearest_neighbor=False)

# find indices for reconstructed locations
recon_labels = np.where(np.array(bo_s.label) != 'observed')

# find correlations between predicted and actual data at each location
actual = bo.get_zscore_data()
predicted = bo_s.get_zscore_data()
corrs = np.mean(actual * predicted, axis=0)

# index reconstructed correlations
print(corrs[recon_labels].mean())

# plot the predicted data
bo_s.plot_data()

