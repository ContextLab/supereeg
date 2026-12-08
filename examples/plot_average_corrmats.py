# -*- coding: utf-8 -*-
"""
=============================
Average correlation matrices
=============================

``se.average_corrmats`` averages correlation matrices that share the same
locations in one of three ways: by averaging the Fisher z-transformed entries
('fisher', which is how supereeg models combine subjects by default), or by
treating each matrix as a symmetric positive definite matrix and taking the
log-Euclidean ('logeuclid') or affine-invariant Riemannian ('riemann') mean.
The same choices are available when building a model with ``combine=``.

"""

# License: MIT

import matplotlib.pyplot as plt
import numpy as np
import supereeg as se

# simulate 10 locations
locs = se.simulate_locations(n_elecs=10, set_random_seed=True)

# the correlation matrix used to simulate the data
R = se.create_cov(cov='toeplitz', n_elecs=len(locs))

# simulate 5 subjects at the same locations
bos = [se.simulate_bo(n_samples=200, sample_rate=100, locs=locs, cov=R, random_seed=seed) for seed in range(5)]

# each subject's correlation matrix
corrmats = [np.corrcoef(bo.get_data().values.T) for bo in bos]

# average them three ways
methods = ['fisher', 'logeuclid', 'riemann']
averages = [se.average_corrmats(corrmats, method=method) for method in methods]

# each average is a correlation matrix
for method, average in zip(methods, averages):
    print(method, 'largest difference from the fisher average:', np.abs(average - averages[0]).max())

# weights are optional (one per matrix), e.g. to weight subjects by their amount of data
weighted = se.average_corrmats(corrmats, method='riemann', weights=[1, 1, 1, 1, 4])

# the same averages can be used to build a model: all members of data must then
# have identical locations
model = se.Model(bos, combine='riemann')
assert np.allclose(model.get_model(), averages[2])
model.info()

# plot one subject, the three averages and the true correlation matrix
f, axes = plt.subplots(1, 5)
f.set_size_inches(20, 3.8)
titles = ['One subject'] + methods + ['True correlations']
for ax, mat, title in zip(axes, [corrmats[0]] + averages + [R], titles):
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
f.colorbar(im, ax=list(axes), label='correlation')
plt.show()
